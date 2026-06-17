"""Leak-free calibration of the event-sim engine's dynamic parameters.

Two kinds of parameters, two data sources, both held strictly out-of-sample
relative to the backtest fold being scored:

Dispersion phi, the overdispersion knob used by E1+:
    Estimated from results.csv team-match goal counts with date <= cutoff, so it
    is learned on the same training window the DC base rates use; nothing from the
    held-out tournament leaks in. Two estimators that must roughly agree:
      (a) method of moments: var/mean = 1 + lambda/phi  =>  phi = lambda / (v/m - 1)
      (b) NegBinomial MLE on the marginal goal counts, the value actually used.
    Wolfram-verified that mixing Poisson(lambda*eta) over eta ~ Gamma(phi, 1/phi)
    yields a NegBinomial with var/mean = 1 + lambda/phi, so phi here is exactly the
    frailty shape the simulator draws from.

State multipliers g(d), the game-state knob used by E2 only as an ablation rung:
    Estimated from StatsBomb event data. StatsBomb covers only WC2018 and WC2022,
    so the cross-tournament leak guard is mandatory: to score the wc2018 fold we
    calibrate g(d) on WC2022 SB data only, and vice-versa. g(d) is the xG-rate
    while in diff-bucket d over the xG-rate while level, per the design. Note: on
    this data the headline leaders-suppress sign is reversed, leaders score faster
    per minute, largely a match-time confound, so the harness, not this module,
    decides whether E2 helps.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.optimize import minimize_scalar
from scipy.special import gammaln

from octopaul.ingest import results as results_mod
from octopaul.ingest import statsbomb as sb

# Goal-difference buckets, in fixed order. Index 2 is level, the g==1 anchor.
DIFF_BUCKETS = ("trail2", "trail1", "level", "lead1", "lead2")
LEVEL_BUCKET = 2
TRAIN_START = dt.date(2015, 1, 1)
_REGULATION_MIN = 90.0


def diff_bucket(d: int) -> int:
    """Map a home-perspective goal difference to a bucket index in DIFF_BUCKETS."""
    if d <= -2:
        return 0
    if d == -1:
        return 1
    if d == 0:
        return 2
    if d == 1:
        return 3
    return 4


# --------------------------------------------------------------------------- #
# Dispersion phi
# --------------------------------------------------------------------------- #
def _team_match_goals(through: dt.date, results: pl.DataFrame | None = None) -> np.ndarray:
    """Stacked home+away goal counts for played matches in [TRAIN_START, through]."""
    df = results_mod.played(results).filter(
        (pl.col("date") >= TRAIN_START) & (pl.col("date") <= through)
    )
    if df.height == 0:
        raise ValueError("no played matches in dispersion-calibration window")
    return np.concatenate(
        [df["home_score"].to_numpy(), df["away_score"].to_numpy()]
    ).astype(np.float64)


def _negbin_nll(phi: float, goals: np.ndarray, mean: float) -> float:
    """NLL of NegBinomial with shape phi and the given marginal mean, lambda fixed
    to the sample mean. Parameterized so var/mean = 1 + mean/phi, matching the
    Gamma(phi, 1/phi) frailty. p = phi / (phi + mean)."""
    if phi <= 0:
        return np.inf
    p = phi / (phi + mean)
    k = goals
    ll = (
        gammaln(k + phi)
        - gammaln(phi)
        - gammaln(k + 1.0)
        + phi * np.log(p)
        + k * np.log1p(-p)
    )
    return float(-ll.sum())


@dataclass(frozen=True)
class DispersionFit:
    phi: float          # MLE shape, the value the simulator uses
    phi_moment: float   # method-of-moments sanity bound
    mean: float
    var_over_mean: float
    n_team_matches: int


def fit_dispersion(
    through: str | dt.date, results: pl.DataFrame | None = None
) -> DispersionFit:
    """Fit the global frailty shape phi on results.csv goals up to `through`."""
    if isinstance(through, str):
        through = dt.date.fromisoformat(through)
    goals = _team_match_goals(through, results)
    mean = float(goals.mean())
    var = float(goals.var(ddof=1))
    vom = var / mean

    # Moment estimate, sanity bound: var/mean = 1 + mean/phi.
    phi_moment = float(mean / (vom - 1.0)) if vom > 1.0 else float("inf")

    # MLE over phi, bounded; large upper bound is the Poisson limit.
    res = minimize_scalar(
        _negbin_nll,
        args=(goals, mean),
        bounds=(1e-3, 1e4),
        method="bounded",
        options={"xatol": 1e-4},
    )
    phi = float(res.x)
    return DispersionFit(
        phi=phi,
        phi_moment=phi_moment,
        mean=mean,
        var_over_mean=vom,
        n_team_matches=len(goals),
    )


# --------------------------------------------------------------------------- #
# State multipliers g(d) from StatsBomb
# --------------------------------------------------------------------------- #
def _match_goal_events(events: list[dict], home: str, away: str) -> list[tuple[float, str]]:
    """(absolute_minute, scoring_team) for every goal, including own goals."""
    out: list[tuple[float, str]] = []
    for e in events:
        t = e["type"]["name"]
        amin = e.get("minute", 0) + e.get("second", 0) / 60.0
        if t == "Shot" and e["shot"].get("outcome", {}).get("name") == "Goal":
            out.append((amin, e["team"]["name"]))
        elif t == "Own Goal Against":
            scoring = away if e["team"]["name"] == home else home
            out.append((amin, scoring))
    out.sort()
    return out


def _scoreline_segments(
    goal_events: list[tuple[float, str]], home: str, end_min: float
) -> list[tuple[float, float, int]]:
    """(start, end, home_goal_diff) segments over [0, end_min]."""
    segs: list[tuple[float, float, int]] = []
    cur, hd = 0.0, 0
    for gm, team in goal_events:
        segs.append((cur, gm, hd))
        hd += 1 if team == home else -1
        cur = gm
    segs.append((cur, end_min, hd))
    return segs


@dataclass(frozen=True)
class StateFit:
    g: tuple[float, ...]          # multipliers in DIFF_BUCKETS order, g[level]=1
    xg_by_bucket: tuple[float, ...]
    minutes_by_bucket: tuple[float, ...]
    n_matches: int
    seasons: tuple[str, ...]


def fit_state_multipliers(seasons: tuple[str, ...]) -> StateFit:
    """Calibrate g(d) = rate(bucket)/rate(level) from StatsBomb events.

    `seasons` selects which StatsBomb seasons feed the fit. The caller passes the
    opposite tournament from the fold being scored, the cross-tournament leak
    guard. Rate is xG per team-minute spent in that scoreline bucket.
    """
    matches = sb.load_matches(seasons=seasons)
    xg = np.zeros(len(DIFF_BUCKETS))
    minutes = np.zeros(len(DIFF_BUCKETS))

    for row in matches.iter_rows(named=True):
        mid = int(row["match_id"])
        home, away = row["home"], row["away"]
        events = sb.events(mid)
        goal_events = _match_goal_events(events, home, away)
        end_min = max(
            [_REGULATION_MIN]
            + [e.get("minute", 0) + e.get("second", 0) / 60.0 for e in events]
        )
        segs = _scoreline_segments(goal_events, home, end_min)

        # Minutes-in-state, both teams; away sees the negated diff.
        for s, e_, hd in segs:
            dur = max(0.0, e_ - s)
            minutes[diff_bucket(hd)] += dur
            minutes[diff_bucket(-hd)] += dur

        # xG-in-state, attributed from the shooting team's perspective.
        cum = sorted(goal_events)
        for e in events:
            if e["type"]["name"] != "Shot":
                continue
            xg_val = e["shot"].get("statsbomb_xg")
            if xg_val is None:
                continue
            amin = e.get("minute", 0) + e.get("second", 0) / 60.0
            hd = sum(1 if t == home else -1 for gm, t in cum if gm <= amin)
            d = hd if e["team"]["name"] == home else -hd
            xg[diff_bucket(d)] += xg_val

    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.where(minutes > 0, xg / minutes, 0.0)
    level_rate = rate[LEVEL_BUCKET]
    if level_rate <= 0:
        raise ValueError("level-state rate is non-positive; cannot normalize g(d)")
    g = rate / level_rate
    g[LEVEL_BUCKET] = 1.0  # exact anchor
    return StateFit(
        g=tuple(float(x) for x in g),
        xg_by_bucket=tuple(float(x) for x in xg),
        minutes_by_bucket=tuple(float(x) for x in minutes),
        n_matches=matches.height,
        seasons=seasons,
    )

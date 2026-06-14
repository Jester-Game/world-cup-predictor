"""Attack/defence Poisson ratings fit on EITHER real goals OR expected goals (xG).

This module exists for one experiment: does fitting team strength on xG predict
match outcomes better, out of sample, than fitting on goals? It is deliberately
*not* the production Dixon-Coles model in ``octopaul.models.dixon_coles`` -- that
one is welded to ``results.csv`` (2015+ window, a 15-appearance team filter, and a
time-decay tuned for a multi-year international schedule). None of that fits a
128-match, two-tournament StatsBomb sample, and it cannot ingest a non-goal target.

So this is a small, self-contained, *goals-only* reduction of Dixon-Coles
(``rho = 0`` -> two conditionally independent Poissons, no low-score tau
correction). The ONLY difference between the goals model and the xG model is the
per-match target fed to :func:`fit`: integer goals vs. continuous summed xG. The
optimiser, parameterisation, and outcome head are byte-for-byte identical, which
is what makes the comparison fair.

xG DATA PROVENANCE -- READ THIS. StatsBomb open-data only covers WC 2018 and WC
2022 (128 matches, 40 distinct teams). That is the *entire* universe of matches we
have any xG for; this experiment cannot and does not touch the 2026 predictions.
The sample is tiny by xG standards (club studies use thousands of matches), so the
companion ablation script reports effect size + paired s.e. + n and is explicit
about whether the sample can detect a difference at all.

Model (home team i, away team j, h = 1 unless neutral)::

    lambda_home = exp(mu + att_i - def_j + home_adv * h)
    lambda_away = exp(mu + att_j - def_i)

Continuous targets (xG) are scored with the Poisson *density* generalised to
non-integer counts: log f = t * log(lambda) - lambda - lgamma(t + 1). The
lgamma(t+1) term does not depend on the parameters, so it drops out of the
gradient and cannot affect the fitted ratings -- it only shifts the reported nll.
For integer goals this is exactly the usual Poisson nll, so the goals path is an
unmodified Poisson MLE.

Identifiability matches dixon_coles: the last team's att (resp. def) is minus the
sum of the rest, so mean(att) = mean(def) = 0. Sign convention also matches: def
enters lambda with a MINUS sign, higher def = better defence.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import gammaln

from octopaul.ingest import statsbomb as sb

# Minimal lambda floor so log(lambda) and the score matrix stay finite.
_LAM_FLOOR = 1e-6


# --------------------------------------------------------------------------- #
# Data: per-team match goals and per-team match xG, side by side.
# --------------------------------------------------------------------------- #


def match_xg(match_id: int) -> dict[str, float]:
    """Sum ``shot.statsbomb_xg`` over Shot events, per team, for one match.

    Returns a ``{team_name: total_xg}`` dict. A team that took no shots maps to
    0.0. This is the *only* xG signal we extract from StatsBomb.
    """
    totals: dict[str, float] = defaultdict(float)
    for e in sb.events(match_id):
        if e.get("type", {}).get("name") != "Shot":
            continue
        team = e["team"]["name"]
        totals[team] += float(e["shot"]["statsbomb_xg"])
    return dict(totals)


def build_match_table(seasons: tuple[str, ...] = sb.MODERN_SEASONS) -> pl.DataFrame:
    """One row per StatsBomb match with goals AND aggregated xG for both sides.

    Columns: match_id, season, date, stage, home_team, away_team, neutral,
    home_goals, away_goals, home_xg, away_xg, outcome_idx.

    ``neutral`` is True for every match: World Cup games are played at neutral
    venues except for the host, but StatsBomb's home/away labels are nominal
    (toss-based) for neutral fixtures, so treating all as neutral keeps the goals
    and xG models on the same footing and avoids spuriously crediting a host
    advantage that the fitter would otherwise absorb. ``outcome_idx`` is the
    REAL-goal outcome (0 home / 1 draw / 2 away); a knockout decided on penalties
    is a 120'-score draw in StatsBomb data, which is exactly the project's
    shootout-counts-as-draw rule.
    """
    matches = sb.load_matches(seasons)
    rows: list[dict] = []
    for m in matches.iter_rows(named=True):
        xg = match_xg(int(m["match_id"]))
        home, away = m["home"], m["away"]
        hg, ag = int(m["home_score"]), int(m["away_score"])
        outcome = 0 if hg > ag else (2 if hg < ag else 1)
        rows.append(
            {
                "match_id": int(m["match_id"]),
                "season": m["season"],
                "date": m["date"],
                "stage": m["stage"],
                "home_team": home,
                "away_team": away,
                "neutral": True,
                "home_goals": hg,
                "away_goals": ag,
                "home_xg": float(xg.get(home, 0.0)),
                "away_xg": float(xg.get(away, 0.0)),
                "outcome_idx": outcome,
            }
        )
    return pl.DataFrame(rows).sort("date", "match_id", maintain_order=True)


# --------------------------------------------------------------------------- #
# Model.
# --------------------------------------------------------------------------- #


@dataclass
class PoissonRatings:
    """Fitted attack/defence Poisson model, scored exactly like DCModel (rho=0)."""

    teams: list[str]
    att: np.ndarray
    deff: np.ndarray
    home_adv: float
    mu: float
    target: str  # "goals" or "xg" -- provenance of the fitted ratings
    n_train: int
    nll: float = math.nan
    n_iter: int = 0
    _index: dict[str, int] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.att = np.asarray(self.att, dtype=np.float64)
        self.deff = np.asarray(self.deff, dtype=np.float64)
        self._index = {t: k for k, t in enumerate(self.teams)}

    def _idx(self, team: str) -> int:
        try:
            return self._index[team]
        except KeyError:
            raise KeyError(
                f"team {team!r} not in fitted Poisson model ({len(self.teams)} teams)"
            ) from None

    def rates(self, home: str, away: str, neutral: bool) -> tuple[float, float]:
        i, j = self._idx(home), self._idx(away)
        h = 0.0 if neutral else 1.0
        lam_h = math.exp(self.mu + self.att[i] - self.deff[j] + self.home_adv * h)
        lam_a = math.exp(self.mu + self.att[j] - self.deff[i])
        return lam_h, lam_a

    def score_matrix(
        self, home: str, away: str, neutral: bool, max_goals: int = 10
    ) -> np.ndarray:
        """Independent-Poisson scoreline matrix (no Dixon-Coles tau)."""
        lam_h, lam_a = self.rates(home, away, neutral)
        lam_h = max(_LAM_FLOOR, lam_h)
        lam_a = max(_LAM_FLOOR, lam_a)
        goals = np.arange(max_goals + 1)
        log_fact = np.cumsum(np.log(np.maximum(goals, 1)))
        p_h = np.exp(goals * math.log(lam_h) - lam_h - log_fact)
        p_a = np.exp(goals * math.log(lam_a) - lam_a - log_fact)
        m = np.outer(p_h, p_a)
        return m / m.sum()

    def outcome_probs(
        self, home: str, away: str, neutral: bool
    ) -> tuple[float, float, float]:
        m = self.score_matrix(home, away, neutral)
        p_home = float(np.tril(m, -1).sum())
        p_draw = float(np.trace(m))
        p_away = float(np.triu(m, 1).sum())
        return p_home, p_draw, p_away


def _prepare(
    matches: pl.DataFrame, target: str
) -> dict:
    """Build fit arrays from a match table for the chosen target ('goals'|'xg')."""
    if target not in ("goals", "xg"):
        raise ValueError(f"target must be 'goals' or 'xg', got {target!r}")
    home_col, away_col = f"home_{target}", f"away_{target}"
    if home_col not in matches.columns or away_col not in matches.columns:
        raise ValueError(f"match table is missing {home_col!r}/{away_col!r}")

    teams = sorted(
        set(matches["home_team"].to_list()) | set(matches["away_team"].to_list())
    )
    index = {t: k for k, t in enumerate(teams)}
    return {
        "teams": teams,
        "hi": np.array([index[t] for t in matches["home_team"]], dtype=np.intp),
        "ai": np.array([index[t] for t in matches["away_team"]], dtype=np.intp),
        "x": matches[home_col].to_numpy().astype(np.float64),
        "y": matches[away_col].to_numpy().astype(np.float64),
        "h": (~matches["neutral"]).cast(pl.Float64).to_numpy(),
    }


def _unpack(theta: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray, float, float]:
    att_free = theta[: n - 1]
    def_free = theta[n - 1 : 2 * n - 2]
    att = np.append(att_free, -att_free.sum())
    deff = np.append(def_free, -def_free.sum())
    home_adv, mu = theta[-2], theta[-1]
    return att, deff, home_adv, mu


def _nll_and_grad(theta, n, hi, ai, x, y, h, lgx, lgy):
    """Poisson nll (with lgamma const for continuous targets) and its gradient.

    The lgamma(t+1) constants ``lgx``/``lgy`` do not depend on theta, so they are
    omitted from the gradient; they are added back into the returned nll only so
    the reported value is a true Poisson nll for continuous (xG) targets.
    """
    att, deff, home_adv, mu = _unpack(theta, n)
    lam_h = np.exp(mu + att[hi] - deff[ai] + home_adv * h)
    lam_a = np.exp(mu + att[ai] - deff[hi])

    ll = x * np.log(lam_h) - lam_h - lgx + y * np.log(lam_a) - lam_a - lgy
    nll = -ll.sum()

    # d(-ll)/d(lambda_h) routed through att/def/home/mu.
    gh = x - lam_h  # d ll / d eta_h  (eta_h = log lambda_h)
    ga = y - lam_a
    g_att = np.bincount(hi, gh, n) + np.bincount(ai, ga, n)
    g_def = -np.bincount(ai, gh, n) - np.bincount(hi, ga, n)
    grad = np.concatenate(
        [
            g_att[:-1] - g_att[-1],
            g_def[:-1] - g_def[-1],
            [(gh * h).sum(), (gh + ga).sum()],
        ]
    )
    return nll, -grad


def fit(matches: pl.DataFrame, target: str = "goals") -> PoissonRatings:
    """Fit attack/defence Poisson ratings on ``target`` ('goals' or 'xg').

    ``matches`` is a frame with home_team/away_team/neutral and home_<target>/
    away_<target> columns (see :func:`build_match_table`). Every team appearing in
    the frame gets a rating; there is no minimum-appearance filter (the sample is
    already tiny). Identical code path for goals and xG -- only the target column
    differs.
    """
    data = _prepare(matches, target)
    teams = data["teams"]
    n = len(teams)
    if n < 2:
        raise ValueError("need at least two teams to fit")
    x, y = data["x"], data["y"]
    h = data["h"]
    lgx, lgy = gammaln(x + 1.0), gammaln(y + 1.0)
    args = (n, data["hi"], data["ai"], x, y, h, lgx, lgy)

    theta0 = np.zeros(2 * n)
    # home_adv is identifiable only if some match is non-neutral; with an all-
    # neutral WC sample the gradient w.r.t. it is exactly zero, so pin it to 0
    # (and to its bounds) to keep the reported nll/iter honest.
    has_home = bool(h.any())
    theta0[-2] = 0.2 if has_home else 0.0
    theta0[-1] = math.log(max(float(np.mean(np.concatenate([x, y]))), 0.1))  # mu
    home_bounds = (-2.0, 2.0) if has_home else (0.0, 0.0)
    bounds = [(None, None)] * (2 * n - 2) + [home_bounds, (-3.0, 3.0)]

    res = minimize(
        _nll_and_grad,
        theta0,
        args=args,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 5000, "maxfun": 20000},
    )
    if not res.success:
        raise RuntimeError(f"Poisson fit did not converge: {res.message}")

    att, deff, home_adv, mu = _unpack(res.x, n)
    return PoissonRatings(
        teams=teams,
        att=att,
        deff=deff,
        home_adv=float(home_adv),
        mu=float(mu),
        target=target,
        n_train=matches.height,
        nll=float(res.fun),
        n_iter=int(res.nit),
    )

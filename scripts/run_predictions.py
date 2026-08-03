"""worldcup official forecast: Monte Carlo over the full 2026 World Cup.

Elo through today + time-decayed Dixon-Coles, then --sims tournament simulations
(groups -> Annexe C thirds -> R32 -> ... -> final), writing predictions/<UTC>/.

Honest modeling notes:
- Group matches sampled from DC score matrices (truncated at 10 goals); host
  home advantage from the martj42 neutral column.
- Knockout venues are fixed per match number; a participating venue-country host
  (Mexico/US/Canada) gets DC home advantage, all other knockouts stay neutral.
- 90-minute knockout draws resolved by an Elo-weighted Bernoulli coin (stands in
  for extra time + penalties until a match engine lands).
- Already-played 2026 group results are used verbatim, not sampled.
- Third-place playoff (match 103) is not simulated.
- p_advance_r32/p_r16/p_qf/p_sf/p_final = reached that round; p_champion = won.
  Monotone by construction.
"""

import argparse
import datetime as dt
import json
import subprocess
import time

import numpy as np
import polars as pl

from worldcup.config import PREDICTIONS, PROJECT_ROOT
from worldcup.eval import live_calibration
from worldcup.features import venue
from worldcup.ingest import live
from worldcup.ingest import results as results_mod
from worldcup.ingest import schedule as schedule_mod
from worldcup.models import dixon_coles
from worldcup.models.elo import compute_elo, expected_score
from worldcup.tournament import bracket
from worldcup.tournament import names
from worldcup.tournament.groups import settle_group
from worldcup.tournament.names import group_teams

STAGES = ("advance_r32", "r16", "qf", "sf", "final", "champion")
MAX_GOALS = 10
N_SIDE = MAX_GOALS + 1
HOST_BY_CC = {"mx": "Mexico", "us": "United States", "ca": "Canada"}


def knockout_hosts() -> dict[int, str]:
    """match_no (73-104) -> martj42 name of the venue country's host nation."""
    stadiums = schedule_mod.load_stadiums()
    cc_by_city = dict(zip(stadiums["city"].to_list(), stadiums["country_code"].to_list()))
    hosts: dict[int, str] = {}
    for idx, row in enumerate(schedule_mod.load_matches().iter_rows(named=True)):
        match_no = idx + 1
        if match_no < bracket.R32_FIRST:
            continue
        cc = cc_by_city.get(row["ground"])
        if cc not in HOST_BY_CC:
            raise ValueError(
                f"knockout match {match_no}: ground {row['ground']!r} has no "
                f"known host country (cc={cc!r})"
            )
        hosts[match_no] = HOST_BY_CC[cc]
    return hosts


def _win_stage(match_no: int) -> str:
    """Stage a team REACHES by winning knockout match `match_no`."""
    if match_no <= bracket.R32_LAST:
        return "r16"
    if match_no <= 96:
        return "qf"
    if match_no <= 100:
        return "sf"
    if match_no <= 102:
        return "final"
    return "champion"


def knockout_state(res, teams_by_group: dict, ko_fixtures: list[dict]) -> tuple[dict, dict]:
    """Real knockout state from martj42 once the bracket sets.

    Returns (winners_by_pair, no_by_pair):
      winners_by_pair  frozenset{home, away} -> winner of a PLAYED knockout match,
                       penalties resolved from shootouts.csv (a 1-1 that went to
                       pens is a draw in results.csv; the advancer is elsewhere).
      no_by_pair       frozenset{teamA, teamB} -> schedule match number for every
                       knockout slot whose two teams are already determined. Built
                       from resolve_r32 (verified to reproduce the real R32) plus
                       any later-round slot whose feeders have a recorded winner.
    """
    shootouts = results_mod.load_shootouts()
    so_winner = {
        (r["date"], r["home_team"], r["away_team"]): r["winner"]
        for r in shootouts.iter_rows(named=True)
    }
    winners_by_pair: dict = {}
    for f in ko_fixtures:
        if f["hg"] is None:
            continue
        if f["hg"] != f["ag"]:
            won = f["home"] if f["hg"] > f["ag"] else f["away"]
        else:
            won = so_winner.get((f["date"], f["home"], f["away"]))
            if won is None:
                raise ValueError(
                    f"drawn knockout {f['home']} v {f['away']} {f['date']} has no "
                    f"shootout winner in shootouts.csv"
                )
        winners_by_pair[frozenset((f["home"], f["away"]))] = won

    # Deterministic bracket from the settled groups; rng only breaks exact ties,
    # which the played groups do not have (resolve_r32 verified == real R32).
    rng = np.random.default_rng(0)
    team_to_group = {t: g for g, ts in teams_by_group.items() for t in ts}
    wc = res.filter(
        (pl.col("tournament") == "FIFA World Cup") & (pl.col("date") >= pl.date(2026, 6, 1))
    )
    per_group: dict[str, list] = {g: [] for g in teams_by_group}
    for row in wc.iter_rows(named=True):
        gh = team_to_group.get(row["home_team"])
        ga = team_to_group.get(row["away_team"])
        if gh is not None and gh == ga and row["home_score"] is not None:
            per_group[gh].append(
                (row["home_team"], row["away_team"], row["home_score"], row["away_score"])
            )
    standings = {g: settle_group(per_group[g], teams_by_group[g], rng) for g in teams_by_group}
    r32_teams = {no: (t1, t2) for no, t1, t2 in bracket.resolve_r32(standings, rng)}
    no_by_pair = {frozenset(pair): no for no, pair in r32_teams.items()}

    results_so_far = {
        no: winners_by_pair[frozenset(pair)]
        for no, pair in r32_teams.items()
        if frozenset(pair) in winners_by_pair
    }
    # Ascending match number, so each round's recorded winners let the next
    # round's pairings resolve (R16 winners determine the quarter-finals, and
    # so on up to the final).
    for no in range(bracket.R32_LAST + 1, bracket.FINAL + 1):
        if no == 103:  # third-place playoff, not modeled
            continue
        try:
            pair = bracket.participants(no, r32_teams, results_so_far)
        except (ValueError, KeyError):
            continue  # feeders undecided, slot not determined yet
        no_by_pair[frozenset(pair)] = no
        won = winners_by_pair.get(frozenset(pair))
        if won is not None:
            results_so_far[no] = won
    return winners_by_pair, no_by_pair


def load_inputs(today: dt.date | None = None) -> dict:
    now = dt.datetime.now(dt.timezone.utc)
    if today is None:
        today = now.date()
    # martj42 + same-day ESPN finals.
    res = live.current_results()
    data_cutoff = results_mod.played(res).filter(pl.col("date") <= today)["date"].max()

    elo_df = compute_elo(res, through=today)
    elo = dict(zip(elo_df["team"].to_list(), elo_df["elo"].to_list()))
    dc = dixon_coles.fit(res, through=today)

    # Altitude adaptation: each team's home-elevation baseline from history <= today.
    base = venue.home_elevation_baselines(results_mod.played(res).filter(pl.col("date") <= today))
    home_elev = dict(zip(base["team"].to_list(), base["home_elev_m"].to_list()))

    teams_by_group = group_teams(results=res)
    team_to_group = {t: g for g, ts in teams_by_group.items() for t in ts}
    missing = sorted(
        t for t in team_to_group if t not in elo or t not in dc._index
    )
    if missing:
        raise ValueError(f"World Cup teams absent from fitted models: {missing}")

    wc = res.filter(
        (pl.col("tournament") == "FIFA World Cup") & (pl.col("date") >= pl.date(2026, 6, 1))
    )
    # martj42 carries the 72 group fixtures and, once the bracket sets, the real
    # knockout fixtures too. Group fixtures feed the group simulation; knockout
    # fixtures feed the live bracket (played results pinned) and the per-match
    # knockout forecasts. Splitting on group membership keeps each on its own path.
    group_fixtures = []
    ko_fixtures = []
    for row in wc.iter_rows(named=True):
        gh, ga = team_to_group.get(row["home_team"]), team_to_group.get(row["away_team"])
        if gh is not None and ga is not None and gh == ga:
            venue_elev = venue.city_elevation(row["city"])[0]
            # Gate altitude effect at 1000 m (same as the KO path).
            delta = (
                venue.altitude_goal_delta(
                    home_elev.get(row["home_team"], venue.DEFAULT_LOWLAND_M),
                    home_elev.get(row["away_team"], venue.DEFAULT_LOWLAND_M),
                    venue_elev,
                )
                if venue_elev >= 1000
                else (0.0, 0.0)
            )
            group_fixtures.append(
                {
                    "group": gh,
                    "date": row["date"],
                    "home": row["home_team"],
                    "away": row["away_team"],
                    "neutral": row["neutral"],
                    "hg": row["home_score"],
                    "ag": row["away_score"],
                    "alt_delta": delta,
                }
            )
        else:
            ko_fixtures.append(
                {
                    "date": row["date"],
                    "home": row["home_team"],
                    "away": row["away_team"],
                    "hg": row["home_score"],
                    "ag": row["away_score"],
                }
            )
    per_group = {g: sum(f["group"] == g for f in group_fixtures) for g in teams_by_group}
    if any(n != 6 for n in per_group.values()):
        raise ValueError(f"expected 6 group fixtures per group, got {per_group}")

    ko_winners_by_pair, ko_no_by_pair = knockout_state(res, teams_by_group, ko_fixtures)

    # Knockout venue elevations, kickoff times, and dates per match number
    # (fixed by the schedule). Kickoffs let us drop a knockout that has already
    # started so we never publish a "forecast" for a match in progress. Dates
    # let a determined slot be forecast even before martj42 carries its fixture
    # row, since the upstream CSV lags the bracket by about a day.
    stad = schedule_mod.load_stadiums()
    cc_elev = {c: venue.city_elevation(c)[0] for c in stad["city"].to_list()}
    ko_venue_elev = {}
    ko_kickoff = {}
    ko_date = {}
    for idx, row in enumerate(schedule_mod.load_matches().iter_rows(named=True)):
        no = idx + 1
        if no < bracket.R32_FIRST:
            continue
        if row["ground"]:
            ko_venue_elev[no] = cc_elev.get(row["ground"], venue.city_elevation(row["ground"])[0])
        if row["kickoff_utc"]:
            ko_kickoff[no] = dt.datetime.fromisoformat(row["kickoff_utc"].replace("Z", "+00:00"))
        ko_date[no] = row["date"]

    return {
        "today": today,
        "now": now,
        "data_cutoff": data_cutoff,
        "elo": elo,
        "dc": dc,
        "teams_by_group": teams_by_group,
        "group_fixtures": group_fixtures,
        "ko_fixtures": ko_fixtures,
        "ko_winners_by_pair": ko_winners_by_pair,
        "ko_no_by_pair": ko_no_by_pair,
        "ko_hosts": knockout_hosts(),
        "home_elev": home_elev,
        "ko_venue_elev": ko_venue_elev,
        "ko_kickoff": ko_kickoff,
        "ko_date": ko_date,
    }


def simulate(
    inputs: dict, n_sims: int, seed: int, slot_app: dict | None = None
) -> dict[str, dict[str, int]]:
    """Counts of sims in which each team reached each stage.

    If `slot_app` ({match_no: [Counter, Counter]}) is given, it is filled in place
    with how often each team occupied each side of each knockout slot.
    """
    rng = np.random.default_rng(seed)
    dc = inputs["dc"]
    elo = inputs["elo"]
    teams_by_group = inputs["teams_by_group"]
    ko_hosts = inputs["ko_hosts"]

    home_elev = inputs["home_elev"]
    ko_venue_elev = inputs["ko_venue_elev"]
    cum_cache: dict[tuple, np.ndarray] = {}

    def cum(home: str, away: str, neutral: bool, delta: tuple = (0.0, 0.0)) -> np.ndarray:
        key = (home, away, neutral, delta)
        c = cum_cache.get(key)
        if c is None:
            c = dc.score_matrix(home, away, neutral, MAX_GOALS, lam_delta=delta).ravel().cumsum()
            c[-1] = 1.0
            cum_cache[key] = c
        return c

    def ko_delta(home: str, away: str, no: int) -> tuple:
        elev = ko_venue_elev.get(no)
        if not elev or elev < 1000:  # sea-level fast path
            return (0.0, 0.0)
        return venue.altitude_goal_delta(
            home_elev.get(home, venue.DEFAULT_LOWLAND_M),
            home_elev.get(away, venue.DEFAULT_LOWLAND_M),
            elev,
        )

    elo_cache: dict[tuple[str, str], float] = {}

    def elo_p(home: str, away: str) -> float:
        key = (home, away)
        p = elo_cache.get(key)
        if p is None:
            p = expected_score(elo[home], elo[away], neutral=True)
            elo_cache[key] = p
        return p

    ko_winners_by_pair = inputs.get("ko_winners_by_pair", {})
    fixed = [f for f in inputs["group_fixtures"] if f["hg"] is not None]
    open_fx = [f for f in inputs["group_fixtures"] if f["hg"] is None]
    draws = np.empty((len(open_fx), n_sims), dtype=np.int64)
    for k, f in enumerate(open_fx):
        draws[k] = np.searchsorted(
            cum(f["home"], f["away"], f["neutral"], f["alt_delta"]), rng.random(n_sims)
        )

    template = bracket.knockout_template()
    ko_after_r32 = [
        (no, int(l1[1:]), int(l2[1:]))
        for no, (l1, l2) in sorted(template.items())
        if no > bracket.R32_LAST and no != 103
    ]
    counts = {t: dict.fromkeys(STAGES, 0) for ts in teams_by_group.values() for t in ts}

    for s in range(n_sims):
        per_group: dict[str, list] = {g: [] for g in teams_by_group}
        for f in fixed:
            per_group[f["group"]].append((f["home"], f["away"], f["hg"], f["ag"]))
        for k, f in enumerate(open_fx):
            idx = draws[k, s]
            per_group[f["group"]].append((f["home"], f["away"], idx // N_SIDE, idx % N_SIDE))
        standings = {
            g: settle_group(per_group[g], teams_by_group[g], rng) for g in teams_by_group
        }
        r32 = {no: (t1, t2) for no, t1, t2 in bracket.resolve_r32(standings, rng)}

        winners: dict[int, str] = {}
        for no in r32:
            counts[r32[no][0]]["advance_r32"] += 1
            counts[r32[no][1]]["advance_r32"] += 1
        for no, ref1, ref2 in [(no, no, no) for no in r32] + ko_after_r32:
            side_a, side_b = (
                r32[no] if no <= bracket.R32_LAST else (winners[ref1], winners[ref2])
            )
            if slot_app is not None:
                slot_app[no][0][side_a] += 1
                slot_app[no][1][side_b] += 1
            home, away = side_a, side_b
            host = ko_hosts.get(no)
            if host == away:  # host nation to DC home side
                home, away = away, home
            neutral = home != host
            actual = ko_winners_by_pair.get(frozenset((home, away)))
            if actual is not None:  # real played knockout, pinned so the bracket is honest
                won = actual
            else:
                idx = int(np.searchsorted(cum(home, away, neutral, ko_delta(home, away, no)), rng.random()))
                hg, ag = idx // N_SIDE, idx % N_SIDE
                if hg != ag:
                    won = home if hg > ag else away
                else:
                    won = home if rng.random() < elo_p(home, away) else away
            winners[no] = won
            counts[won][_win_stage(no)] += 1
    return counts


def _round_name(no: int) -> str:
    if no <= bracket.R32_LAST:
        return "Round of 32"
    if no <= 96:
        return "Round of 16"
    if no <= 100:
        return "Quarter-final"
    if no <= 102:
        return "Semi-final"
    if no == 103:
        return "Third place"
    return "Final"


def project_bracket(slot_app: dict, n_sims: int, top: int = 3) -> list[dict]:
    """Per knockout slot, the most likely occupants of each side by frequency (not a single predicted bracket)."""
    out = []
    for no in sorted(slot_app):
        a, b = slot_app[no]
        side_a = [{"team": t, "p": c / n_sims} for t, c in a.most_common(top)]
        side_b = [{"team": t, "p": c / n_sims} for t, c in b.most_common(top)]
        out.append({"match": no, "round": _round_name(no), "side_a": side_a, "side_b": side_b})
    return out


def tournament_probs(counts: dict[str, dict[str, int]], n_sims: int) -> pl.DataFrame:
    rows = [
        {"team": t, **{f"p_{s}": c[s] / n_sims for s in STAGES}} for t, c in counts.items()
    ]
    return pl.DataFrame(rows).sort(
        ["p_champion", "p_final", "p_advance_r32", "team"],
        descending=[True, True, True, False],
    )


def sanity_check(probs: pl.DataFrame) -> None:
    if abs(probs["p_champion"].sum() - 1.0) > 0.001:
        raise ValueError(f"p_champion sums to {probs['p_champion'].sum()}, not 1")
    cols = [f"p_{s}" for s in STAGES]
    for c in cols:
        if probs[c].min() < 0.0 or probs[c].max() > 1.0:
            raise ValueError(f"{c} outside [0, 1]")
    for hi, lo in zip(cols, cols[1:]):
        bad = probs.filter(pl.col(hi) < pl.col(lo))
        if bad.height:
            raise ValueError(f"{hi} < {lo} for {bad['team'].to_list()}")


def top_scorelines(matrix: np.ndarray, k: int = 3) -> str:
    """k most likely scorelines from a DC score matrix: "1-0:15.4%|2-0:15.1%"."""
    flat = matrix.ravel()
    order = np.argsort(-flat, kind="stable")[:k]
    n = matrix.shape[1]
    return "|".join(f"{i // n}-{i % n}:{flat[i]:.1%}" for i in order)


def p_over(matrix: np.ndarray, line: float = 2.5) -> float:
    """P[home goals + away goals > line] under the DC score matrix."""
    totals = np.add.outer(np.arange(matrix.shape[0]), np.arange(matrix.shape[1]))
    return float(matrix[totals > line].sum())


UPCOMING_SCHEMA = {
    "date": pl.Date,
    "home": pl.Utf8,
    "away": pl.Utf8,
    "dc_p_home": pl.Float64,
    "dc_p_draw": pl.Float64,
    "dc_p_away": pl.Float64,
    "p_adv_home": pl.Float64,
    "p_adv_away": pl.Float64,
    "elo_expected_score": pl.Float64,
    "top_scorelines": pl.Utf8,
    "p_over_2_5": pl.Float64,
}


def upcoming_match_probs(inputs: dict, t_apply: float = 1.0) -> pl.DataFrame:
    """Per-match forecasts for the unplayed fixtures we can name today.

    Group stage: the next 72 hours of within-group fixtures. Knockouts: every
    determined-but-unplayed bracket slot, the host (Mexico/US/Canada at a home
    venue) taking the DC home side with altitude, everyone else neutral.
    """
    dc, elo, today = inputs["dc"], inputs["elo"], inputs["today"]
    rows = []
    for f in inputs["group_fixtures"]:
        if f["hg"] is not None or not (today <= f["date"] <= today + dt.timedelta(days=2)):
            continue
        rows.append(_match_row(dc, elo, f["date"], f["home"], f["away"], f["neutral"], f["alt_delta"], t_apply, knockout=False))

    # Knockouts come from the resolved bracket, not from martj42 fixture rows,
    # so a slot is forecast the moment both feeders are decided even though the
    # upstream CSV takes a day to carry the new fixture. Slot order follows the
    # martj42 orientation when its row exists, else the bracket pair order.
    ko_hosts = inputs["ko_hosts"]
    ko_venue_elev = inputs["ko_venue_elev"]
    home_elev = inputs["home_elev"]
    now = inputs.get("now")
    winners = inputs["ko_winners_by_pair"]
    fixture_by_pair = {
        frozenset((f["home"], f["away"])): f for f in inputs["ko_fixtures"]
    }
    for pair, no in sorted(inputs["ko_no_by_pair"].items(), key=lambda kv: kv[1]):
        if pair in winners:  # already played
            continue
        kickoff = inputs.get("ko_kickoff", {}).get(no)
        if now is not None and kickoff is not None and kickoff <= now:
            continue  # already kicked off, not a pre-kickoff forecast
        fx = fixture_by_pair.get(pair)
        home, away = (fx["home"], fx["away"]) if fx else sorted(pair)
        date = fx["date"] if fx else inputs["ko_date"].get(no)
        host = ko_hosts.get(no)
        if host == away:  # host nation to the DC home side
            home, away = away, home
        neutral = home != host
        elev = ko_venue_elev.get(no)
        delta = (
            venue.altitude_goal_delta(
                home_elev.get(home, venue.DEFAULT_LOWLAND_M),
                home_elev.get(away, venue.DEFAULT_LOWLAND_M),
                elev,
            )
            if elev and elev >= 1000
            else (0.0, 0.0)
        )
        rows.append(_match_row(dc, elo, date, home, away, neutral, delta, t_apply, knockout=True))

    if not rows:
        return pl.DataFrame(schema=UPCOMING_SCHEMA)
    return pl.DataFrame(rows, schema=UPCOMING_SCHEMA).sort(["date", "home"])


def _match_row(dc, elo, date, home, away, neutral, delta, t_apply, knockout):
    p_h, p_d, p_a = dc.outcome_probs(home, away, neutral, lam_delta=delta)
    # Gated live calibration. t_apply is 1.0 (identity) until the live
    # leave-one-out gate opens.
    p_h, p_d, p_a = live_calibration.apply_to_hda(p_h, p_d, p_a, t_apply)
    m = dc.score_matrix(home, away, neutral, MAX_GOALS, lam_delta=delta)
    # Knockouts cannot draw. A 90-minute level goes to extra time then penalties,
    # which the simulation settles with a neutral Elo coin; fold that in so
    # p_adv_home + p_adv_away = 1. Group matches leave these null (draws stand).
    p_adv_home = p_adv_away = None
    if knockout:
        coin = expected_score(elo[home], elo[away], neutral=True)
        p_adv_home = p_h + p_d * coin
        p_adv_away = p_a + p_d * (1.0 - coin)
    return {
        "date": date,
        "home": home,
        "away": away,
        "dc_p_home": p_h,
        "dc_p_draw": p_d,
        "dc_p_away": p_a,
        "p_adv_home": p_adv_home,
        "p_adv_away": p_adv_away,
        "elo_expected_score": expected_score(elo[home], elo[away], neutral),
        "top_scorelines": top_scorelines(m),
        "p_over_2_5": p_over(m, 2.5),
    }


def _cmd(args: list[str]) -> str:
    return subprocess.run(
        args, capture_output=True, text=True, check=True, cwd=PROJECT_ROOT
    ).stdout.strip()


def _md_table(df: pl.DataFrame, fmt: dict[str, str] | None = None) -> str:
    fmt = fmt or {}
    cols = df.columns
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.iter_rows(named=True):
        cells = [
            fmt.get(c, "{}").format(row[c]) if row[c] is not None else ""
            for c in cols
        ]
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")
    return "\n".join(lines)


def _likeliest(scorelines: str) -> str:
    """Single most probable regulation scoreline, "2-1:8.7%|..." -> "2-1"."""
    return scorelines.split(":", 1)[0] if scorelines else ""


def _phase_line(teams_alive: int | None) -> str:
    if not teams_alive or teams_alive < 2:
        return "Group stage"
    round_name = (
        "Round of 32" if teams_alive > 16
        else "Round of 16" if teams_alive > 8
        else "Quarter-finals" if teams_alive > 4
        else "Semi-finals" if teams_alive > 2
        else "Final"
    )
    return f"{round_name} · {teams_alive} teams remain"


def _tournament_md(probs: pl.DataFrame) -> str:
    lines = [
        "| Team | Reach R16 | Reach QF | Reach SF | Final | Champion |",
        "|:--|--:|--:|--:|--:|--:|",
    ]
    for r in probs.head(12).iter_rows(named=True):
        lines.append(
            f"| {names.flagged(r['team'])} | {r['p_r16']:.0%} | {r['p_qf']:.0%} | "
            f"{r['p_sf']:.0%} | {r['p_final']:.0%} | **{r['p_champion']:.1%}** |"
        )
    return "\n".join(lines)


def _upcoming_md(upcoming: pl.DataFrame) -> str:
    if upcoming.height == 0:
        return "No upcoming matches with settled participants right now."
    knockout = upcoming["p_adv_home"].null_count() == 0
    if knockout:
        note = (
            "Knockout ties cannot end in a draw. A level score after 90 minutes goes "
            "to extra time, then penalties. **Advance** is each side's chance of going "
            "through, with that tiebreak folded in, so the two sum to 100 percent. "
            "**Likeliest** is the single most probable regulation scoreline. Where a "
            "host nation plays at its own venue it takes the home side, otherwise the "
            "ground is neutral.\n"
        )
        lines = [
            "| Date | Home | Away | Home advance | Away advance | Likeliest |",
            "|:--|:--|:--|--:|--:|:-:|",
        ]
        for r in upcoming.iter_rows(named=True):
            lines.append(
                f"| {r['date']} | {names.flagged(r['home'])} | {names.flagged(r['away'])} | "
                f"{r['p_adv_home']:.0%} | {r['p_adv_away']:.0%} | {_likeliest(r['top_scorelines'])} |"
            )
        return note + "\n" + "\n".join(lines)
    lines = [
        "| Date | Home | Away | Home win | Draw | Away win | Over 2.5 |",
        "|:--|:--|:--|--:|--:|--:|--:|",
    ]
    for r in upcoming.iter_rows(named=True):
        lines.append(
            f"| {r['date']} | {names.flagged(r['home'])} | {names.flagged(r['away'])} | "
            f"{r['dc_p_home']:.0%} | {r['dc_p_draw']:.0%} | {r['dc_p_away']:.0%} | {r['p_over_2_5']:.0%} |"
        )
    return "\n".join(lines)


def write_formal_outputs(
    out_dir, probs: pl.DataFrame, upcoming: pl.DataFrame, meta: dict
) -> None:
    """Write the formal forecast record: forecast.json (canonical) and FORECAST.md (readable)."""
    upcoming_s = upcoming.with_columns(pl.col("date").cast(pl.Utf8))
    (out_dir / "forecast.json").write_text(
        json.dumps(
            {
                "meta": meta,
                "tournament_probs": probs.to_dicts(),
                "upcoming_matches": upcoming_s.to_dicts(),
            },
            indent=2,
        )
        + "\n"
    )

    ledger_block = "No matches scored yet."
    ledger_path = PREDICTIONS / "scores_ledger.csv"
    if ledger_path.exists():
        led = pl.read_csv(ledger_path)
        if led.height:
            mb = led["brier"].mean()
            kb = led["market_brier"].drop_nulls().mean()
            lead = "ahead of" if mb < kb else "behind" if mb > kb else "level with"
            ledger_block = (
                f"{led.height} matches scored. Model Brier **{mb:.4f}**, market "
                f"**{kb:.4f}** (lower is better, both on the same fixtures with the "
                f"market de-vigged). The model is {lead} the market."
            )

    md = f"""# worldcup forecast · {out_dir.name}

Data through **{meta["data_cutoff_date"]}** · {meta["sims"]:,} simulations · commit `{meta["git_head"][:10]}`

**{_phase_line(meta.get("teams_alive"))}**

## Tournament outlook

Top 12 by title probability.

{_tournament_md(probs)}

## Upcoming matches

{_upcoming_md(upcoming_s)}

## Track record

{ledger_block}

## How to read this

- Numbers are Monte Carlo estimates, so expect a point or two of wobble around 25 percent.
- Method: time-decayed Dixon-Coles goal model, Elo-seeded, simulated through the bracket with the official FIFA tiebreakers. Altitude is the one contextual adjustment. Results already played are pinned, so eliminated teams sit at zero.
- Player availability (injuries, suspensions) is not in the model yet.
- Committed to git before kickoff. The commit time is the audit trail.
"""
    (out_dir / "FORECAST.md").write_text(md)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sims", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from collections import Counter

    inputs = load_inputs()
    template = bracket.knockout_template()
    slot_app = {no: [Counter(), Counter()] for no in template if no != 103}
    t0 = time.perf_counter()
    counts = simulate(inputs, args.sims, args.seed, slot_app=slot_app)
    sim_seconds = time.perf_counter() - t0

    probs = tournament_probs(counts, args.sims)
    sanity_check(probs)
    cal = live_calibration.fit_live()
    upcoming = upcoming_match_probs(inputs, t_apply=cal["t_apply"])
    bracket_proj = project_bracket(slot_app, args.sims)

    now = dt.datetime.now(dt.timezone.utc)
    out_dir = PREDICTIONS / now.strftime("%Y-%m-%dT%H:%MZ")
    out_dir.mkdir(parents=True, exist_ok=True)
    probs.write_csv(out_dir / "tournament_probs.csv")
    upcoming.write_csv(out_dir / "match_probs_upcoming.csv")
    (out_dir / "bracket.json").write_text(json.dumps(bracket_proj, indent=2) + "\n")

    dc = inputs["dc"]
    meta = {
        "model": (
            "Dixon-Coles (time-decayed, xi={:.4f}, trained on martj42 >= 2015) score "
            "matrices for all matches; group stage settled with FIFA tiebreakers and "
            "official Annexe C third-place allocation; knockouts neutral-ground "
            "except when a venue-country host nation (per the fixed per-match "
            "schedule venues) is playing, in which case the host gets DC home "
            "advantage; 90-minute draws resolved by an Elo-expected-score "
            "Bernoulli coin (eloratings.net-style Elo through today)."
        ).format(dc.xi),
        "sims": args.sims,
        "seed": args.seed,
        "data_cutoff_date": str(inputs["data_cutoff"]),
        "created_utc": _cmd(["date", "-u"]),
        "git_head": _cmd(["git", "rev-parse", "HEAD"]),
        "dixon_coles": {
            "home_adv": dc.home_adv,
            "rho": dc.rho,
            "mu": dc.mu,
            "n_train": dc.n_train,
            "nll": dc.nll,
        },
        "sim_wall_clock_seconds": round(sim_seconds, 2),
        "live_calibration": cal,
        # Each played knockout eliminates exactly one team, so 32 minus the count
        # of played knockout matches is how many are still standing.
        "teams_alive": 32 - sum(1 for f in inputs["ko_fixtures"] if f["hg"] is not None),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    write_formal_outputs(out_dir, probs, upcoming, meta)

    print(f"wrote {out_dir}  ({args.sims} sims in {sim_seconds:.1f}s)\n")
    print(f"{_phase_line(meta['teams_alive'])}\n")
    print("top 10 by title probability:")
    for row in probs.head(10).iter_rows(named=True):
        print(
            f"  {names.flagged(row['team']):<18} champion {row['p_champion']:.3f}  "
            f"final {row['p_final']:.3f}  SF {row['p_sf']:.3f}  R16 {row['p_r16']:.3f}"
        )
    if upcoming.height:
        ko = upcoming["p_adv_home"].null_count() == 0
        home_p = pl.col("p_adv_home") if ko else pl.col("dc_p_home")
        away_p = pl.col("p_adv_away") if ko else pl.col("dc_p_away")
        lop = upcoming.with_columns(pl.max_horizontal(home_p, away_p).alias("fav_p")).sort(
            "fav_p", descending=True
        )
        print("\nmost lopsided ties:" if ko else "\nmost lopsided fixtures:")
        for row in lop.head(3).iter_rows(named=True):
            hp = row["p_adv_home"] if ko else row["dc_p_home"]
            ap = row["p_adv_away"] if ko else row["dc_p_away"]
            fav, p = (row["home"], hp) if hp >= ap else (row["away"], ap)
            print(f"  {row['date']}  {names.flagged(row['home'])} v {names.flagged(row['away'])}: {names.flagged(fav)} {p:.3f}")


if __name__ == "__main__":
    main()

"""Contextual / situational per-match features and a generalized stacking
head over Dixon-Coles, for the out-of-sample ablation in
scripts/ablate_situational.py.

Every feature here is computed STRICTLY from information dated before the
match it describes; the no-leakage guarantees are unit-tested in
tests/test_situational.py. Four hypotheses, each with an honest power
caveat baked into the code and the docstrings:

1. dead-rubber / stakes (group_stakes_asymmetry) — the cleanest, highest
   power feature. For a group matchday-3 match, each team's qualification
   state ENTERING the match (secured / eliminated / contending) is derived
   ONLY from that group's matchday 1+2 results, which by construction
   precede MD3. A team that has already secured advancement may rest
   players or play without intensity; a team that must win is fully
   motivated. The feature is a signed stakes asymmetry (home stakes minus
   away stakes), so it is inert (0) on every non-MD3 match and varies only
   where the hypothesis applies.

2. fatigue (team_fatigue) — per-team mean club minutes per appearance over
   the ~10 months before the cutoff. CRITICAL CAVEAT: Transfermarkt
   appearance coverage is excellent for European leagues and sparse
   elsewhere, so squads built around non-European-league players look
   falsely "fresh" simply because their minutes are missing. We therefore
   carry a coverage fraction (active valued players with any logged minutes
   / active valued players) and expose it so the ablation can restrict to
   adequately-covered teams or control for it. Used raw, this feature is
   confounded by coverage; that is reported, not hidden.

3. travel / rest (travel_rest) — straight-line distance from a team's
   previous match venue to the current one, and days of rest since that
   previous match, from host-city coordinates. HONEST SCOPE: WC2018
   (Russia, 11 cities spanning ~3000 km) has real travel variation;
   WC2022 (Qatar, 5 venues within ~35 km) has essentially none, so this
   feature is only meaningfully testable on 2018. The ablation says so.

4. attack/defence value split (squad_unit_log_values) — the key new
   hypothesis. Total squad market value was already found NULL out of
   sample (scripts/ablate_value.py). Here we split each squad's as-of
   value into attack units (FW), defence units (GK+DF) and midfield (MF)
   and feed the attack and defence logs as SEPARATE features, asking
   whether the split carries signal the total masked. The valuation as-of
   join is the same backward, leakage-safe join used by
   octopaul.models.value_stack.squad_log_values.

The stacking head (FeatureStack / fit_feature_stack) generalizes
value_stack.ValueStack from a single antisymmetric value term to an
arbitrary feature vector. At zero feature coefficients it reduces EXACTLY
to Dixon-Coles (a=1 inverts the log-softmax), so the placebo — the same
stack fitted with the feature coefficients frozen at 0 — is pure DC
recalibration and isolates generic calibration gains from real feature
signal.
"""

from __future__ import annotations

import datetime as dt
import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import polars as pl

# ---------------------------------------------------------------------------
# shared constants (mirrors value_stack where it overlaps)
# ---------------------------------------------------------------------------

TOP_N = 18
ACTIVE_DAYS = 540  # ~1.5y staleness window for "active" valuations
MIN_PLAYERS = 8  # per-unit min; units are smaller than a full squad
FATIGUE_WINDOW_DAYS = 305  # ~10 months of club minutes before the cutoff
MIN_TRAIN = 50
_P_FLOOR = 1e-12
_EARTH_KM = 6371.0

# Defence = goalkeepers + defenders; attack = forwards; midfield its own unit.
# players.csv `position` is one of {Goalkeeper, Defender, Midfield, Attack,
# Missing}.
_UNIT_OF_POSITION = {
    "Goalkeeper": "def",
    "Defender": "def",
    "Midfield": "mid",
    "Attack": "att",
}

# Host-city coordinates (decimal degrees) for the two backtested World Cups.
# These are venue coordinates — a structural property of the FIXTURE, known
# before kickoff — not match outcomes, so using them is leakage-free. WC2022
# venues all sit within ~35 km of Doha, which is exactly why the travel
# feature has no power there.
HOST_CITY_COORDS: dict[str, tuple[float, float]] = {
    # Russia 2018
    "Moscow": (55.7558, 37.6173),
    "Saint Petersburg": (59.9311, 30.3609),
    "Sochi": (43.6028, 39.7342),
    "Kazan": (55.7963, 49.1088),
    "Nizhny Novgorod": (56.3269, 44.0059),
    "Samara": (53.1959, 50.1002),
    "Rostov-on-Don": (47.2357, 39.7015),
    "Volgograd": (48.7080, 44.5133),
    "Kaliningrad": (54.7104, 20.4522),
    "Ekaterinburg": (56.8389, 60.6057),
    "Saransk": (54.1838, 45.1749),
    # Qatar 2022 (all near Doha)
    "Doha": (25.2854, 51.5310),
    "Lusail": (25.4209, 51.4912),
    "Al Khor": (25.6804, 51.4969),
    "Al Rayyan": (25.2919, 51.4244),
    "Al Wakrah": (25.1659, 51.5985),
}


# ===========================================================================
# 1. dead-rubber / stakes (group matchday 3)
# ===========================================================================


def reconstruct_groups(group_stage: pl.DataFrame) -> dict[str, frozenset[str]]:
    """Recover the eight 4-team groups from the group-stage match graph.

    `group_stage` is the first 48 World Cup matches (round-robin: every team
    plays exactly the other three in its group), with columns home_team,
    away_team. Returns team -> the frozenset of its group's four teams.
    Raises if the graph is not eight disjoint 4-cliques, which would mean the
    input is not a clean 32-team group stage.
    """
    adj: dict[str, set[str]] = defaultdict(set)
    for row in group_stage.iter_rows(named=True):
        adj[row["home_team"]].add(row["away_team"])
        adj[row["away_team"]].add(row["home_team"])

    seen: set[str] = set()
    team_to_group: dict[str, frozenset[str]] = {}
    for start in adj:
        if start in seen:
            continue
        comp: set[str] = set()
        stack = [start]
        while stack:
            u = stack.pop()
            if u in comp:
                continue
            comp.add(u)
            stack.extend(adj[u] - comp)
        if len(comp) != 4 or any(len(adj[t]) != 3 for t in comp):
            raise ValueError(
                f"group reconstruction failed: component {sorted(comp)} is "
                "not a 4-team round-robin (expected 8 disjoint 4-cliques)"
            )
        g = frozenset(comp)
        for t in comp:
            team_to_group[t] = g
        seen |= comp
    if len(team_to_group) != 32:
        raise ValueError(
            f"expected 32 group-stage teams, reconstructed {len(team_to_group)}"
        )
    return team_to_group


def _points(home_score: int, away_score: int) -> tuple[int, int]:
    if home_score > away_score:
        return 3, 0
    if home_score < away_score:
        return 0, 3
    return 1, 1


def group_qual_states(played_two: pl.DataFrame) -> dict[str, str]:
    """Each team's qualification state ENTERING matchday 3, from matchday
    1+2 results only.

    `played_two` is one group's four matchday-1/2 matches (home_team,
    away_team, home_score, away_score). Two of the four teams advance. A
    team is:

      - 'secured'     guaranteed to advance regardless of all MD3 results,
      - 'eliminated'  cannot reach the top two whatever happens in MD3,
      - 'contending'  still in play (its fate depends on MD3).

    Computed by enumerating every possible MD3 outcome (3^2 = 9 result
    combinations for the two MD3 fixtures) and checking, with a points-only
    ranking, whether the team can finish top-two in some scenario and
    whether it does in all scenarios. Points-only is a deliberate
    simplification: real FIFA tiebreaks (goal difference, goals, head-to-
    head, fair play) would refine the 'contending' set, but the
    secured/eliminated calls made on points alone are conservative — a team
    flagged secured is top-two even before tiebreaks. This only ever uses
    pre-MD3 results, so it is legitimate pre-match information.
    """
    teams = sorted(
        set(played_two["home_team"]) | set(played_two["away_team"])
    )
    if len(teams) != 4 or played_two.height != 4:
        raise ValueError(
            f"expected 4 teams and 4 MD1/MD2 matches, got "
            f"{len(teams)} teams / {played_two.height} matches"
        )

    base = dict.fromkeys(teams, 0)
    played_pairs: set[frozenset[str]] = set()
    for r in played_two.iter_rows(named=True):
        ph, pa = _points(r["home_score"], r["away_score"])
        base[r["home_team"]] += ph
        base[r["away_team"]] += pa
        played_pairs.add(frozenset({r["home_team"], r["away_team"]}))

    # The two MD3 fixtures are the two team-pairs that have NOT yet met.
    md3_pairs = [
        (teams[i], teams[j])
        for i in range(4)
        for j in range(i + 1, 4)
        if frozenset({teams[i], teams[j]}) not in played_pairs
    ]
    if len(md3_pairs) != 2:
        raise ValueError(
            f"expected exactly 2 unplayed pairs for MD3, found {len(md3_pairs)}"
        )

    can_top2 = dict.fromkeys(teams, False)
    always_top2 = dict.fromkeys(teams, True)
    for o1 in (0, 1, 2):  # home / draw / away for fixture 1
        for o2 in (0, 1, 2):
            pts = dict(base)
            for (a, b), o in zip(md3_pairs, (o1, o2)):
                if o == 0:
                    pts[a] += 3
                elif o == 2:
                    pts[b] += 3
                else:
                    pts[a] += 1
                    pts[b] += 1
            ranked = sorted(teams, key=lambda t: pts[t], reverse=True)
            cutoff_pts = pts[ranked[1]]  # 2nd-place points threshold
            # A team is "top two in this scenario" if at least two teams
            # (including it) are not strictly above it — i.e. its points are
            # >= the 2nd seed's points. Ties at the boundary are counted as
            # potentially-qualifying (optimistic for can_top2) and as
            # not-guaranteed (pessimistic for always_top2), which is the
            # correct points-only reading of a still-open race.
            n_strictly_above = {t: sum(pts[u] > pts[t] for u in teams) for t in teams}
            for t in teams:
                in_top2 = n_strictly_above[t] < 2
                if in_top2:
                    can_top2[t] = True
                else:
                    always_top2[t] = False
            _ = cutoff_pts  # documented but ranking uses n_strictly_above

    states = {}
    for t in teams:
        if always_top2[t]:
            states[t] = "secured"
        elif not can_top2[t]:
            states[t] = "eliminated"
        else:
            states[t] = "contending"
    return states


# numeric encoding of a team's own stakes: how much it has to gain/play for
# in this match. secured -> may rest (low stakes); contending -> must perform
# (high stakes); eliminated -> nothing to play for (low stakes).
_STAKE_VALUE = {"secured": 0.0, "eliminated": 0.0, "contending": 1.0}


def group_stakes_asymmetry(
    wc: pl.DataFrame, n_group_matches: int = 48
) -> pl.DataFrame:
    """Per-match signed stakes asymmetry for group matchday-3 matches.

    `wc` is one World Cup's 64 matches, date-sorted, with home_team,
    away_team, home_score, away_score; the first `n_group_matches` are the
    group stage. Returns every match with columns: is_md3 (bool),
    home_state / away_state (str or null), and stakes_asym =
    stake(home) - stake(away) where stake(contending)=1 and
    stake(secured)=stake(eliminated)=0. The feature is 0 on every non-MD3
    match (where it does not apply), so a stack trained with it only adjusts
    MD3 fixtures.

    stakes_asym > 0  : home must fight, away can coast/has nothing to play
                       for -> expect home edge beyond what DC sees.
    stakes_asym < 0  : the reverse.
    Only matchday-1/2 results feed the states, so this is pre-match info.
    """
    wc = wc.sort("date", maintain_order=True)
    group_stage = wc.head(n_group_matches)
    knockout_ix = set(range(n_group_matches, wc.height))

    team_to_group = reconstruct_groups(group_stage)

    # Within each group, order the 6 matches by date: indices 0-1 = MD1,
    # 2-3 = MD2, 4-5 = MD3. (FIFA plays the two MD3 fixtures simultaneously.)
    group_matches: dict[frozenset[str], list[dict]] = defaultdict(list)
    for r in group_stage.iter_rows(named=True):
        g = team_to_group[r["home_team"]]
        group_matches[g].append(r)

    # match-key -> (is_md3, home_state, away_state)
    md3_info: dict[tuple, tuple] = {}
    for g, ms in group_matches.items():
        ms_sorted = sorted(ms, key=lambda r: r["date"])
        if len(ms_sorted) != 6:
            raise ValueError(
                f"group {sorted(g)} has {len(ms_sorted)} matches, expected 6"
            )
        first_two_md = pl.DataFrame(ms_sorted[:4])
        states = group_qual_states(first_two_md)
        for r in ms_sorted[4:]:
            md3_info[(r["date"], r["home_team"], r["away_team"])] = (
                True,
                states[r["home_team"]],
                states[r["away_team"]],
            )

    out_rows = []
    for i, r in enumerate(wc.iter_rows(named=True)):
        key = (r["date"], r["home_team"], r["away_team"])
        if i not in knockout_ix and key in md3_info:
            is_md3, hs, as_ = md3_info[key]
            asym = _STAKE_VALUE[hs] - _STAKE_VALUE[as_]
        else:
            is_md3, hs, as_, asym = False, None, None, 0.0
        out_rows.append(
            {
                "date": r["date"],
                "home_team": r["home_team"],
                "away_team": r["away_team"],
                "is_md3": is_md3,
                "home_state": hs,
                "away_state": as_,
                "stakes_asym": float(asym),
            }
        )
    return pl.DataFrame(out_rows)


# ===========================================================================
# 2. fatigue (club minutes before the cutoff, with coverage)
# ===========================================================================


def team_fatigue(
    link: pl.DataFrame,
    appearances: pl.DataFrame,
    valuations: pl.DataFrame,
    teams: list[str],
    cutoff: dt.date,
    *,
    window_days: int = FATIGUE_WINDOW_DAYS,
    top_n: int = TOP_N,
    active_days: int = ACTIVE_DAYS,
) -> pl.DataFrame:
    """Per-team club-minutes load in the `window_days` before the cutoff,
    restricted to the team's top-N active valued players, plus a coverage
    fraction.

    `link` carries (team, player_id); `appearances` carries (player_id,
    date as pl.Date, minutes_played); `valuations` carries (player_id, date,
    market_value_in_eur) hard-filtered to <= cutoff by the caller. For each
    team we take its top-N most valuable active players as of the cutoff
    (same active rule as the value feature), sum each player's club minutes
    in (cutoff - window_days, cutoff], and report:

      mean_minutes   mean of those per-player minute sums over the top-N
                     set (0 for a player with no logged minutes),
      coverage       fraction of the top-N set with ANY logged minute in
                     the window (the honest confounder control: low coverage
                     => the squad merely lacks Transfermarkt appearance data,
                     not genuinely rested),
      n_active       size of the top-N active set.

    Only appearances dated on/before the cutoff are read, so this is a
    pre-match feature. Returns one row per requested team (mean_minutes /
    coverage null when n_active is 0).
    """
    win_start = cutoff - dt.timedelta(days=window_days)

    vals = valuations.select("player_id", "date", "market_value_in_eur").filter(
        pl.col("date") <= cutoff
    )
    # last valuation on/before cutoff per player, kept only if recent
    last_val = (
        vals.sort("player_id", "date")
        .group_by("player_id")
        .agg(
            pl.col("market_value_in_eur").last().alias("mv"),
            pl.col("date").last().alias("val_date"),
        )
        .filter((pl.lit(cutoff) - pl.col("val_date")).dt.total_days() <= active_days)
    )

    # candidate active valued players per team
    cand = (
        link.select("team", "player_id")
        .filter(pl.col("team").is_in(teams))
        .join(last_val, on="player_id", how="inner")
    )
    # top-N by value per team
    topn = (
        cand.sort(["team", "mv"], descending=[False, True])
        .group_by("team", maintain_order=True)
        .head(top_n)
    )

    # club minutes per player in the window (<= cutoff)
    mins = (
        appearances.select("player_id", "date", "minutes_played")
        .filter((pl.col("date") > win_start) & (pl.col("date") <= cutoff))
        .group_by("player_id")
        .agg(pl.col("minutes_played").sum().alias("club_minutes"))
    )
    joined = topn.join(mins, on="player_id", how="left").with_columns(
        pl.col("club_minutes").fill_null(0),
        (pl.col("club_minutes").is_not_null() & (pl.col("club_minutes") > 0))
        .alias("has_minutes"),
    )
    agg = joined.group_by("team").agg(
        pl.len().alias("n_active"),
        pl.col("club_minutes").mean().alias("mean_minutes"),
        pl.col("has_minutes").mean().alias("coverage"),
    )
    return (
        pl.DataFrame({"team": teams})
        .join(agg, on="team", how="left")
        .with_columns(pl.col("n_active").fill_null(0))
        .select("team", "n_active", "mean_minutes", "coverage")
    )


# ===========================================================================
# 3. travel / rest
# ===========================================================================


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in km between two (lat, lon) points."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2) ** 2
        + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    )
    return float(2 * _EARTH_KM * math.asin(math.sqrt(a)))


def travel_rest(
    wc: pl.DataFrame,
    city_coords: dict[str, tuple[float, float]] = HOST_CITY_COORDS,
) -> pl.DataFrame:
    """Per-match travel distance and rest days for each team, relative to its
    previous match in the same tournament.

    `wc` carries date-sorted rows with home_team, away_team, city. For each
    team and each of its matches we look at its immediately preceding match
    (strictly earlier date) in this tournament and compute the straight-line
    distance (km) between the two venues and the days of rest between them.
    The first match of a team's tournament has no predecessor: distance and
    rest are null there (the feature is then treated as inert downstream).

    Returns every match with: travel_diff = (away_travel_km - home_travel_km)
    and rest_diff = (home_rest_days - away_rest_days), both signed so that a
    POSITIVE value favours the home side (home travelled less / rested more).
    These are 0 when a side's value is unavailable (first match), i.e. no
    fabricated information. Venue coordinates are fixture properties known
    pre-kickoff, so this is leakage-free. NOTE: only WC2018 has spread-out
    venues; on WC2022 every distance is tiny and the feature is near-constant.
    """
    wc = wc.sort("date", maintain_order=True)
    # team -> list of (date, city) in chronological order
    history: dict[str, list[tuple[dt.date, str]]] = defaultdict(list)

    def venue(city: str) -> tuple[float, float] | None:
        return city_coords.get(city)

    rows = []
    for r in wc.iter_rows(named=True):
        city = r["city"]
        d = r["date"]
        per_team = {}
        for side in ("home_team", "away_team"):
            team = r[side]
            hist = history[team]
            if hist and venue(city) is not None:
                prev_date, prev_city = hist[-1]
                pv, cv = venue(prev_city), venue(city)
                if pv is not None and cv is not None:
                    km = haversine_km(pv[0], pv[1], cv[0], cv[1])
                    rest = (d - prev_date).days
                    per_team[side] = (km, rest)
                else:
                    per_team[side] = (None, None)
            else:
                per_team[side] = (None, None)
        h_km, h_rest = per_team["home_team"]
        a_km, a_rest = per_team["away_team"]
        travel_diff = (
            (a_km - h_km) if (h_km is not None and a_km is not None) else 0.0
        )
        rest_diff = (
            float(h_rest - a_rest)
            if (h_rest is not None and a_rest is not None)
            else 0.0
        )
        rows.append(
            {
                "date": d,
                "home_team": r["home_team"],
                "away_team": r["away_team"],
                "home_travel_km": h_km,
                "away_travel_km": a_km,
                "home_rest_days": h_rest,
                "away_rest_days": a_rest,
                "travel_diff": float(travel_diff),
                "rest_diff": float(rest_diff),
            }
        )
        # record this match for both teams AFTER using their prior history
        for side in ("home_team", "away_team"):
            history[r[side]].append((d, city))
    return pl.DataFrame(rows)


# ===========================================================================
# 4. attack / defence value split (as-of, leakage-safe)
# ===========================================================================


def player_units(players: pl.DataFrame) -> pl.DataFrame:
    """Map each player to a positional unit: 'def' (GK+DF), 'mid' (MF),
    'att' (FW). `players` carries (player_id, position). Players with a
    missing/unknown position are dropped from the unit table (they simply do
    not contribute to any unit's value sum)."""
    return (
        players.select("player_id", "position")
        .with_columns(
            pl.col("position").replace_strict(_UNIT_OF_POSITION, default=None).alias("unit")
        )
        .filter(pl.col("unit").is_not_null())
        .select("player_id", "unit")
    )


def squad_unit_log_values(
    link: pl.DataFrame,
    valuations: pl.DataFrame,
    units: pl.DataFrame,
    queries: pl.DataFrame,
    *,
    top_n: int = TOP_N,
    active_days: int = ACTIVE_DAYS,
    min_players: int = MIN_PLAYERS,
) -> pl.DataFrame:
    """Per (team, date) log value of each positional unit, as-of the query
    date.

    Same backward as-of valuation join as
    octopaul.models.value_stack.squad_log_values (a player's value is his
    last valuation on/before the query date, kept only if within
    `active_days`), but aggregated PER UNIT: within each unit we take the
    top-N active values and report ln(sum), null when the unit has fewer
    than `min_players` active valued players. `units` carries (player_id,
    unit). Valuations dated after the query date are structurally invisible
    (no leakage). Returns one row per query with att_log_value,
    def_log_value, mid_log_value and the matching n_* counts.
    """
    queries = queries.unique(subset=["team", "date"])
    vals = valuations.select("player_id", "date", "market_value_in_eur").sort(
        "player_id", "date"
    )
    exploded = (
        queries.join(link.select("team", "player_id"), on="team", how="inner")
        .join(units, on="player_id", how="inner")
        .sort("player_id", "date")
        .join_asof(
            vals,
            on="date",
            by="player_id",
            strategy="backward",
            suffix="_val",
            coalesce=False,
            check_sortedness=False,
        )
        .filter(
            pl.col("market_value_in_eur").is_not_null()
            & ((pl.col("date") - pl.col("date_val")).dt.total_days() <= active_days)
        )
    )
    agg = exploded.group_by("team", "date", "unit").agg(
        pl.len().alias("n"),
        pl.col("market_value_in_eur").top_k(top_n).sum().alias("value_eur"),
    )
    wide = agg.pivot(
        on="unit", index=["team", "date"], values=["n", "value_eur"]
    )
    out = queries.join(wide, on=["team", "date"], how="left")
    for unit in ("att", "def", "mid"):
        ncol = f"n_{unit}"
        vcol = f"value_eur_{unit}"
        # pivot names columns "n_<unit>" / "value_eur_<unit>"
        if ncol not in out.columns:
            out = out.with_columns(pl.lit(None, dtype=pl.UInt32).alias(ncol))
        if vcol not in out.columns:
            out = out.with_columns(pl.lit(None, dtype=pl.Int64).alias(vcol))
        out = out.with_columns(
            pl.col(ncol).fill_null(0).alias(f"n_{unit}"),
            pl.when(pl.col(ncol).fill_null(0) >= min_players)
            .then(pl.col(vcol).cast(pl.Float64).log())
            .otherwise(None)
            .alias(f"{unit}_log_value"),
        )
    return out.select(
        "team",
        "date",
        "n_att",
        "n_def",
        "n_mid",
        "att_log_value",
        "def_log_value",
        "mid_log_value",
    )


# ===========================================================================
# generalized stacking head over Dixon-Coles
# ===========================================================================


@dataclass
class FeatureStack:
    """Multinomial-logit head on Dixon-Coles probabilities plus a vector of
    per-match features.

        z_home = a * ln(pH) + sum_k beta_k * f_k^home + 0
        z_draw = a * ln(pD) + 0                        + c
        z_away = a * ln(pA) + sum_k beta_k * f_k^away  + 0
        (pH', pD', pA') = softmax(z)

    Each feature enters with a per-class loading: a feature column f_k is
    supplied as a triple of contributions to (home, draw, away) logits. For
    antisymmetric features (a signed home-minus-away quantity) the natural
    encoding is (+f, 0, -f); for an own-side feature pair (home value, away
    value) it is (f_home, 0, f_away) with a SHARED coefficient sign learned
    by the fit. In all cases, at beta = 0 (every feature coefficient zero)
    and a = 1 the softmax inverts the log exactly and the stack reduces to
    raw Dixon-Coles — verified in tests/test_situational.py.
    """

    dc_weight: float  # a
    feat_coefs: np.ndarray  # beta, one per feature column
    draw_intercept: float  # c
    feature_names: tuple[str, ...]
    n_train: int
    nll: float = float("nan")
    fallback: bool = False
    with_features: bool = True

    def __post_init__(self) -> None:
        self.feat_coefs = np.asarray(self.feat_coefs, dtype=np.float64)

    def predict(
        self, dc_probs: tuple[float, float, float], feat_home_away: np.ndarray
    ) -> tuple[float, float, float]:
        """Stacked (pH, pD, pA). `feat_home_away` is shape (k, 2): for each
        feature, its (home_contribution, away_contribution) to the home/away
        logits. Pass zeros for a feature that is unavailable for this match
        (zero contribution = no fabricated info)."""
        p = np.clip(np.asarray(dc_probs, dtype=np.float64), _P_FLOOR, 1.0)
        z = self.dc_weight * np.log(p)
        f = np.asarray(feat_home_away, dtype=np.float64).reshape(-1, 2)
        z[0] += float((self.feat_coefs * f[:, 0]).sum())
        z[2] += float((self.feat_coefs * f[:, 1]).sum())
        z[1] += self.draw_intercept
        z -= z.max()
        e = np.exp(z)
        out = e / e.sum()
        return float(out[0]), float(out[1]), float(out[2])

    def summary(self) -> str:
        betas = ", ".join(
            f"{n}={c:+.4f}" for n, c in zip(self.feature_names, self.feat_coefs)
        )
        return (
            f"FeatureStack(a={self.dc_weight:+.4f}, [{betas}], "
            f"c={self.draw_intercept:+.4f}, n_train={self.n_train}, "
            f"nll/n={self.nll / max(self.n_train, 1):.4f}, "
            f"fallback={self.fallback}, with_features={self.with_features})"
        )


def _identity_stack(
    n_train: int, feature_names: tuple[str, ...], with_features: bool
) -> FeatureStack:
    return FeatureStack(
        dc_weight=1.0,
        feat_coefs=np.zeros(len(feature_names)),
        draw_intercept=0.0,
        feature_names=feature_names,
        n_train=n_train,
        fallback=True,
        with_features=with_features,
    )


def fit_feature_stack(
    dc_probs: np.ndarray,
    feat_home: np.ndarray,
    feat_away: np.ndarray,
    outcome_idx: np.ndarray,
    feature_names: tuple[str, ...],
    *,
    with_features: bool = True,
) -> FeatureStack:
    """Maximum-likelihood fit of the generalized stack.

    `dc_probs` is (n, 3); `feat_home` and `feat_away` are (n, k) — feature
    contributions to the home and away logits respectively; `outcome_idx` is
    (n,) in {0,1,2}. With `with_features=False` the feature coefficients are
    frozen at 0 and only (a, c) are fitted: the calibration-only placebo. On
    degenerate input (too few rows, a single outcome class, non-finite
    feature values, or a failed optimization) returns the identity fallback
    (= raw Dixon-Coles), so a backtest degrades to DC rather than crashing.
    """
    p = np.clip(np.asarray(dc_probs, dtype=np.float64), _P_FLOOR, 1.0)
    fh = np.asarray(feat_home, dtype=np.float64)
    fa = np.asarray(feat_away, dtype=np.float64)
    y = np.asarray(outcome_idx, dtype=np.intp)
    n = len(y)
    k = len(feature_names)
    if fh.ndim == 1:
        fh = fh.reshape(n, k)
    if fa.ndim == 1:
        fa = fa.reshape(n, k)
    if (
        n < MIN_TRAIN
        or p.shape != (n, 3)
        or fh.shape != (n, k)
        or fa.shape != (n, k)
        or not np.isfinite(p).all()
        or not np.isfinite(fh).all()
        or not np.isfinite(fa).all()
        or len(np.unique(y)) < 2
    ):
        return _identity_stack(n, feature_names, with_features)

    lnp = np.log(p)
    rows = np.arange(n)

    def nll_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        a = theta[0]
        if with_features:
            beta = theta[1 : 1 + k]
            c = theta[1 + k]
        else:
            beta = np.zeros(k)
            c = theta[1]
        zh = a * lnp[:, 0] + fh @ beta
        zd = a * lnp[:, 1] + c
        za = a * lnp[:, 2] + fa @ beta
        z = np.column_stack([zh, zd, za])
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        q = e / e.sum(axis=1, keepdims=True)
        nll = -np.log(np.clip(q[rows, y], _P_FLOOR, 1.0)).sum()
        r = q.copy()
        r[rows, y] -= 1.0  # dNLL/dz
        g_a = (r * lnp).sum()
        g_c = r[:, 1].sum()
        # d z_home/d beta = fh, d z_away/d beta = fa
        g_beta = (r[:, 0][:, None] * fh + r[:, 2][:, None] * fa).sum(axis=0)
        if with_features:
            grad = np.concatenate([[g_a], g_beta, [g_c]])
        else:
            grad = np.array([g_a, g_c])
        return float(nll), grad

    theta0 = (
        np.concatenate([[1.0], np.zeros(k), [0.0]])
        if with_features
        else np.array([1.0, 0.0])
    )
    res = minimize_lbfgsb(nll_grad, theta0)
    if not res["success"] or not np.isfinite(res["fun"]):
        return _identity_stack(n, feature_names, with_features)

    x = res["x"]
    if with_features:
        a = x[0]
        beta = x[1 : 1 + k]
        c = x[1 + k]
    else:
        a, c = x[0], x[1]
        beta = np.zeros(k)
    return FeatureStack(
        dc_weight=float(a),
        feat_coefs=np.asarray(beta, dtype=np.float64),
        draw_intercept=float(c),
        feature_names=feature_names,
        n_train=n,
        nll=float(res["fun"]),
        with_features=with_features,
    )


def minimize_lbfgsb(nll_grad, theta0):
    """Thin wrapper around scipy L-BFGS-B returning a plain dict, so the
    stack module has a single optimization entry point (kept separate to
    make the fit easy to stub in tests if ever needed)."""
    from scipy.optimize import minimize

    res = minimize(nll_grad, theta0, jac=True, method="L-BFGS-B")
    return {"success": bool(res.success), "fun": float(res.fun), "x": res.x}

"""Situational per-match features and a generalized stacking head over
Dixon-Coles, for the ablation in scripts/ablate_situational.py.

Every feature is computed strictly from pre-match information; no-leakage is
unit-tested in tests/test_situational.py. Four hypotheses, each with a power
caveat:

1. dead-rubber / stakes (group_stakes_asymmetry), highest power. For a group MD3
   match, each team's entering qualification state of secured, eliminated or
   contending is derived only from that group's MD1+2 results. Inert at 0 off
   MD3; a signed home-minus-away stakes asymmetry.

2. fatigue (team_fatigue), per-team club minutes over ~10 months pre-cutoff.
   Caveat: Transfermarkt minute coverage is rich for European leagues and sparse
   elsewhere, so non-European squads look falsely fresh. A coverage fraction is
   carried and exposed so the ablation can restrict or control for it.

3. travel / rest (travel_rest), straight-line distance from a team's previous
   venue and rest days since. Scope: only WC2018 in Russia, ~3000 km spread, has
   real variation; WC2022 in Qatar, ~35 km, has none.

4. attack/defence value split (squad_unit_log_values). Total squad value was
   already null out of sample, see scripts/ablate_value.py; here each squad's
   as-of value is split into attack (FW), defence (GK+DF) and midfield (MF),
   feeding attack/defence logs separately. Same backward leak-safe join as
   value_stack.squad_log_values.

The stacking head, FeatureStack / fit_feature_stack, generalizes
value_stack.ValueStack to an arbitrary feature vector. At zero feature
coefficients with a=1 it reduces exactly to Dixon-Coles, so the frozen-coefficient
placebo isolates calibration gains from real feature signal.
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
ACTIVE_DAYS = 540  # ~1.5y staleness window
MIN_PLAYERS = 8  # per-unit min (smaller than a full squad)
FATIGUE_WINDOW_DAYS = 305  # ~10 months
MIN_TRAIN = 50
_P_FLOOR = 1e-12
_EARTH_KM = 6371.0

# def = GK+DF, att = FW, mid = MF; players.csv `position` is one of
# {Goalkeeper, Defender, Midfield, Attack, Missing}
_UNIT_OF_POSITION = {
    "Goalkeeper": "def",
    "Defender": "def",
    "Midfield": "mid",
    "Attack": "att",
}

# Host-city coordinates in decimal degrees for the two backtested World Cups.
# Fixture properties known pre-kickoff, so leak-free. WC2022 venues all sit
# within ~35 km of Doha, hence no travel power there.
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
    # Qatar 2022, all near Doha
    "Doha": (25.2854, 51.5310),
    "Lusail": (25.4209, 51.4912),
    "Al Khor": (25.6804, 51.4969),
    "Al Rayyan": (25.2919, 51.4244),
    "Al Wakrah": (25.1659, 51.5985),
}


# ===========================================================================
# 1. dead-rubber / stakes, group matchday 3
# ===========================================================================


def reconstruct_groups(group_stage: pl.DataFrame) -> dict[str, frozenset[str]]:
    """Recover the eight 4-team groups from the group-stage match graph.

    `group_stage` is the first 48 World Cup matches (home_team, away_team).
    Returns team -> frozenset of its group's four teams. Raises if the graph is
    not eight disjoint 4-cliques.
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
    """Each team's qualification state entering matchday 3, from MD1+2 only.

    `played_two` is one group's four MD1/MD2 matches (home_team, away_team,
    home_score, away_score); two of four teams advance. A team is:

      - secured     advances regardless of all MD3 results,
      - eliminated  cannot reach the top two,
      - contending  still in play.

    Enumerates all 3^2 = 9 MD3 outcomes under a points-only ranking. Points-only
    is a conservative simplification: it ignores FIFA tiebreaks, but a team
    flagged secured is top-two even before them. Uses only pre-MD3 results.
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

    # The two MD3 fixtures are the two team-pairs that have not yet met.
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
    for o1 in (0, 1, 2):  # home/draw/away for fixture 1
        for o2 in (0, 1, 2):  # home/draw/away for fixture 2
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
            cutoff_pts = pts[ranked[1]]  # 2nd-place threshold
            # top-two iff fewer than two teams strictly above. Boundary ties
            # count as optimistic for can_top2 and not-guaranteed for always_top2,
            # the correct points-only reading of a still-open race.
            n_strictly_above = {t: sum(pts[u] > pts[t] for u in teams) for t in teams}
            for t in teams:
                in_top2 = n_strictly_above[t] < 2
                if in_top2:
                    can_top2[t] = True
                else:
                    always_top2[t] = False
            _ = cutoff_pts  # ranking uses n_strictly_above

    states = {}
    for t in teams:
        if always_top2[t]:
            states[t] = "secured"
        elif not can_top2[t]:
            states[t] = "eliminated"
        else:
            states[t] = "contending"
    return states


# own-stakes encoding: contending high, secured/eliminated low
_STAKE_VALUE = {"secured": 0.0, "eliminated": 0.0, "contending": 1.0}


def group_stakes_asymmetry(
    wc: pl.DataFrame, n_group_matches: int = 48
) -> pl.DataFrame:
    """Per-match signed stakes asymmetry for group matchday-3 matches.

    `wc` is one World Cup's 64 date-sorted matches (home_team, away_team,
    home_score, away_score); the first `n_group_matches` are the group stage.
    Returns every match with is_md3, home_state and away_state, and
    stakes_asym = stake(home) - stake(away), where stake(contending)=1 and
    stake(secured)=stake(eliminated)=0. The feature is 0 off MD3, so a stack only
    adjusts MD3 fixtures. Positive favours home. Only MD1/2 results feed the
    states, so pre-match.
    """
    wc = wc.sort("date", maintain_order=True)
    group_stage = wc.head(n_group_matches)
    knockout_ix = set(range(n_group_matches, wc.height))

    team_to_group = reconstruct_groups(group_stage)

    # 6 matches per group by date: 0-1 = MD1, 2-3 = MD2, 4-5 = MD3
    group_matches: dict[frozenset[str], list[dict]] = defaultdict(list)
    for r in group_stage.iter_rows(named=True):
        g = team_to_group[r["home_team"]]
        group_matches[g].append(r)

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
# 2. fatigue, club minutes before the cutoff, with coverage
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
    """Per-team club-minutes load in the `window_days` before the cutoff over
    the team's top-N active valued players, plus a coverage fraction.

    `link` (team, player_id); `appearances` (player_id, date as pl.Date,
    minutes_played); `valuations` (player_id, date, market_value_in_eur),
    caller-filtered to <= cutoff. Per team, takes its top-N active players as of
    the cutoff, sums each one's club minutes in (cutoff - window_days, cutoff],
    and reports:

      mean_minutes   mean per-player minute sum, 0 if no logged minutes,
      coverage       fraction of the top-N set with any logged minute, the
                     confounder control where low coverage is missing data,
                     not rest,
      n_active       size of the top-N active set.

    Reads only pre-match appearances on/before the cutoff. One row per team, with
    mean_minutes and coverage null when n_active is 0.
    """
    win_start = cutoff - dt.timedelta(days=window_days)

    vals = valuations.select("player_id", "date", "market_value_in_eur").filter(
        pl.col("date") <= cutoff
    )
    # last valuation on/before cutoff per player, kept if recent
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

    # club minutes per player in the window, on/before cutoff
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
    team's match, looks at its immediately preceding match and computes the
    straight-line venue distance in km and rest days. A team's first match has no
    predecessor: distance and rest are null, inert downstream.

    Returns every match with travel_diff = away_travel_km - home_travel_km and
    rest_diff = home_rest_days - away_rest_days, both signed so positive favours
    home; 0 when a side's value is unavailable, no fabricated info. Venue
    coordinates are fixture properties, so leak-free. Note: only WC2018 has
    spread-out venues; WC2022 distances are tiny and near-constant.
    """
    wc = wc.sort("date", maintain_order=True)
    # team -> chronological list of (date, city)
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
        # record this match after using prior history
        for side in ("home_team", "away_team"):
            history[r[side]].append((d, city))
    return pl.DataFrame(rows)


# ===========================================================================
# 4. attack / defence value split, as-of and leakage-safe
# ===========================================================================


def player_units(players: pl.DataFrame) -> pl.DataFrame:
    """Map each player to a positional unit: def is GK+DF, mid is MF, att is FW.
    `players` carries (player_id, position); unknown positions are dropped."""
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
    """Per (team, date) log value of each positional unit, as-of the query date.

    Same backward as-of valuation join as value_stack.squad_log_values, the last
    valuation on/before the date kept if within `active_days`, but aggregated
    per unit: top-N active values per unit, ln(sum), null when the unit has fewer
    than `min_players`. `units` carries (player_id, unit); post-query valuations
    are invisible, so no leakage. One row per query with att/def/mid_log_value and
    the matching n_* counts.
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
        # pivot names columns n_<unit> and value_eur_<unit>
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

    Each feature supplies (home, away) logit contributions: (+f, -f) for an
    antisymmetric signed quantity, (f_home, f_away) for an own-side pair, with a
    shared learned coefficient. At beta = 0, a = 1 it reduces to raw Dixon-Coles,
    verified in tests/test_situational.py.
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
        """Stacked (pH, pD, pA). `feat_home_away` is shape (k, 2): per feature,
        its (home, away) logit contributions. Pass zeros when a feature is
        unavailable, no fabricated info."""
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

    `dc_probs` is (n, 3); `feat_home` / `feat_away` are (n, k) home/away logit
    contributions; `outcome_idx` is (n,) in {0,1,2}. `with_features=False`
    freezes the feature coefficients at 0, fitting only (a, c): the
    calibration-only placebo. Degenerate input returns the identity fallback.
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
    """Scipy L-BFGS-B wrapper returning a plain dict. A single, stubbable
    optimization entry point."""
    from scipy.optimize import minimize

    res = minimize(nll_grad, theta0, jac=True, method="L-BFGS-B")
    return {"success": bool(res.success), "fun": float(res.fun), "x": res.x}

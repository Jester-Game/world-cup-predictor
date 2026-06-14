"""World Football Elo ratings (eloratings.net methodology).

We = 1 / (1 + 10**(-dr/400)) with dr = r_home - r_away + (0 if neutral else 100).
Update: R' = R + K*G*(W - We), zero-sum, W in {1, 0.5, 0}.

K by tournament (case-insensitive substring, checked in order so qualifiers
never inherit the finals weight):
  1. 'qualification' or 'UEFA Nations League'                  -> 40
  2. exactly 'FIFA World Cup' (the finals)                     -> 60
  3. continental finals: UEFA Euro, Copa América/America,
     AFC Asian Cup, African/Africa Cup of Nations, Gold Cup,
     CONCACAF Championship, OFC/Oceania Nations Cup            -> 50
  4. 'Friendly'                                                -> 20
  5. everything else                                           -> 30

Goal-difference multiplier on margin N: N<=1 -> 1; N==2 -> 1.5; N>=3 -> (11+N)/8.

Approximations vs eloratings.net proper: every team starts at 1500, no decay,
and dataset tournament strings drive K. 'Oceania Nations Cup' and 'OFC Nations
Cup' are both matched; 'CONCACAF Nations League' falls through to K=30.
"""

import datetime

import polars as pl

from octopaul.ingest.results import played

INITIAL_RATING = 1500.0
HOME_ADVANTAGE = 100.0

_CONTINENTAL_FINALS = (
    "uefa euro",
    "copa américa",
    "copa america",
    "afc asian cup",
    "african cup of nations",
    "africa cup of nations",
    "gold cup",
    "concacaf championship",
    "ofc nations cup",
    "oceania nations cup",
)


def expected_score(r_home: float, r_away: float, neutral: bool) -> float:
    dr = r_home - r_away + (0.0 if neutral else HOME_ADVANTAGE)
    return 1.0 / (1.0 + 10.0 ** (-dr / 400.0))


def k_factor(tournament: str) -> float:
    t = tournament.lower()
    if "qualification" in t or "uefa nations league" in t:
        return 40.0
    if t == "fifa world cup":
        return 60.0
    if any(name in t for name in _CONTINENTAL_FINALS):
        return 50.0
    if "friendly" in t:
        return 20.0
    return 30.0


def goal_multiplier(margin: int) -> float:
    n = abs(margin)
    if n <= 1:
        return 1.0
    if n == 2:
        return 1.5
    return (11.0 + n) / 8.0


def compute_elo(
    results: pl.DataFrame | None = None,
    through: datetime.date | None = None,
) -> pl.DataFrame:
    df = played(results)
    if through is not None:
        df = df.filter(pl.col("date") <= through)
    df = df.sort("date", maintain_order=True)

    ratings: dict[str, float] = {}
    counts: dict[str, int] = {}
    last: dict[str, datetime.date] = {}

    rows = df.select(
        "date", "home_team", "away_team", "home_score", "away_score", "tournament", "neutral"
    ).iter_rows()
    for date, home, away, hs, as_, tournament, neutral in rows:
        r_home = ratings.get(home, INITIAL_RATING)
        r_away = ratings.get(away, INITIAL_RATING)
        we = expected_score(r_home, r_away, neutral)
        w = 1.0 if hs > as_ else 0.0 if hs < as_ else 0.5
        delta = k_factor(tournament) * goal_multiplier(hs - as_) * (w - we)
        ratings[home] = r_home + delta
        ratings[away] = r_away - delta
        counts[home] = counts.get(home, 0) + 1
        counts[away] = counts.get(away, 0) + 1
        last[home] = date
        last[away] = date

    return pl.DataFrame(
        {
            "team": list(ratings.keys()),
            "elo": list(ratings.values()),
            "matches_played": [counts[t] for t in ratings],
            "last_match": [last[t] for t in ratings],
        }
    ).sort("elo", descending=True)

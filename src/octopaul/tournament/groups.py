"""Group-stage settlement with FIFA World Cup 26 tiebreakers (Article 13).

Teams equal on points are separated, in order, by: (1) head-to-head points, GD,
GF over the matches between the tied teams, re-applied to still-tied subsets;
(2) overall GD, GF, conduct score; (3) FIFA World Ranking editions.

Approximation, stated honestly: conduct score (2f) and FIFA ranking (3) are NOT
modeled; teams still tied after that go to a random draw via the supplied rng.
"""

from itertools import groupby
from typing import Callable, NamedTuple

import numpy as np

Result = tuple[str, str, int, int]


class TeamRecord(NamedTuple):
    team: str
    played: int
    won: int
    drawn: int
    lost: int
    gf: int
    ga: int
    gd: int
    points: int


def rank_key(record: TeamRecord) -> tuple[int, int, int]:
    return (record.points, record.gd, record.gf)


def group_table(results: list[Result], teams: list[str]) -> dict[str, TeamRecord]:
    """Stats per team (zero rows for teams without results); unknown teams and
    negative scores raise."""
    stats = {t: [0, 0, 0, 0, 0, 0, 0] for t in teams}
    for team1, team2, goals1, goals2 in results:
        if team1 not in stats or team2 not in stats:
            raise ValueError(f"result {team1} vs {team2} references team not in {teams}")
        if team1 == team2:
            raise ValueError(f"{team1} cannot play itself")
        if goals1 < 0 or goals2 < 0:
            raise ValueError(f"negative score in {team1} {goals1}-{goals2} {team2}")
        for team, gf, ga in ((team1, goals1, goals2), (team2, goals2, goals1)):
            s = stats[team]
            s[0] += 1
            s[4] += gf
            s[5] += ga
            if gf > ga:
                s[1] += 1
                s[6] += 3
            elif gf == ga:
                s[2] += 1
                s[6] += 1
            else:
                s[3] += 1
    return {
        t: TeamRecord(t, s[0], s[1], s[2], s[3], s[4], s[5], s[4] - s[5], s[6])
        for t, s in stats.items()
    }


def _tied_buckets(
    records: list[TeamRecord], key: Callable[[TeamRecord], tuple] = rank_key
) -> list[list[TeamRecord]]:
    ordered = sorted(records, key=key, reverse=True)
    return [list(grp) for _, grp in groupby(ordered, key=key)]


def _shuffled(items: list, rng: np.random.Generator) -> list:
    return [items[i] for i in rng.permutation(len(items))]


def _order_on_points_tie(
    tied: list[str],
    results: list[Result],
    table: dict[str, TeamRecord],
    rng: np.random.Generator,
) -> list[str]:
    """Order teams level on points per Article 13 steps 1-2: head-to-head
    points/GD/GF among `tied`, re-applied to still-tied subsets, then overall
    GD, GF, then rng (see module docstring)."""
    members = set(tied)
    h2h = group_table(
        [m for m in results if m[0] in members and m[1] in members], sorted(members)
    )
    buckets = _tied_buckets([h2h[t] for t in tied])
    if len(buckets) == 1:
        ordered: list[str] = []
        for sub in _tied_buckets([table[t] for t in tied], key=lambda r: (r.gd, r.gf)):
            if len(sub) > 1:
                sub = _shuffled(sub, rng)
            ordered.extend(r.team for r in sub)
        return ordered
    ordered = []
    for bucket in buckets:
        names = [r.team for r in bucket]
        ordered.extend(
            names if len(names) == 1 else _order_on_points_tie(names, results, table, rng)
        )
    return ordered


def settle_group(
    results: list[Result], teams: list[str], rng: np.random.Generator
) -> list[TeamRecord]:
    """Full ranking of `teams`, best first; records carry overall (not
    head-to-head) stats. Partial result sets are allowed."""
    if len(set(teams)) != len(teams):
        raise ValueError(f"duplicate team in {teams}")
    table = group_table(results, teams)
    ranked: list[TeamRecord] = []
    for bucket in _tied_buckets(list(table.values()), key=lambda r: (r.points,)):
        if len(bucket) == 1:
            ranked.extend(bucket)
            continue
        order = _order_on_points_tie([r.team for r in bucket], results, table, rng)
        ranked.extend(table[t] for t in order)
    return ranked

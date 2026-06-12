"""Team-name bridge: external namespaces -> martj42 results namespace.

The openfootball schedule agrees with martj42 on 46 of the 48 qualified
teams; the explicit overrides below cover the rest (verified against the
actual 2026 fixture rows embedded in results.csv), plus the FIFA-official
spellings that odds feeds and ESPN use. Resolution is strict: wc_team_map()
requires every schedule team to map to a name that actually appears in
martj42 AND in the martj42 2026 World Cup fixtures, and raises listing the
offenders otherwise — no fuzzy matching, no silent passthrough of unknown
names.
"""

import polars as pl

from octopaul.ingest import results as results_mod
from octopaul.ingest import schedule as schedule_mod

_EXPLICIT = {
    # openfootball schedule namespace -> martj42
    "Bosnia & Herzegovina": "Bosnia and Herzegovina",
    "Bosnia-Herzegovina": "Bosnia and Herzegovina",  # ESPN's hyphenated form
    "USA": "United States",
    # FIFA-official / odds-feed spellings -> martj42. The Odds API h2h+outright
    # snapshots of 2026-06-11 resolve fully with the two entries above (they
    # use "South Korea", "Turkey", "Ivory Coast", "DR Congo", "Curaçao"
    # verbatim); these cover the official FIFA variants other feeds are known
    # to use. Explicit only — no fuzzy matching.
    "Türkiye": "Turkey",
    "Korea Republic": "South Korea",
    "Czechia": "Czech Republic",
    "Côte d'Ivoire": "Ivory Coast",
    "IR Iran": "Iran",
    "Cabo Verde": "Cape Verde",
    "Congo DR": "DR Congo",
}


def to_martj42(name: str) -> str:
    """Best-effort single-name translation (no existence check)."""
    return _EXPLICIT.get(name, name)


def wc_team_map(
    schedule_teams: pl.DataFrame | None = None,
    results: pl.DataFrame | None = None,
) -> dict[str, str]:
    """schedule team name -> martj42 team name for all 48 World Cup teams.

    Validates that every mapped name exists in the martj42 team namespace and
    that the mapped set is exactly the 48 teams in the martj42 2026 fixtures.
    Raises ValueError naming every unresolved team.
    """
    teams = schedule_teams if schedule_teams is not None else schedule_mod.load_teams()
    res = results if results is not None else results_mod.load_results()

    known = set(res["home_team"].to_list()) | set(res["away_team"].to_list())
    mapping = {t: to_martj42(t) for t in teams["team"].to_list()}

    unresolved = sorted(t for t, m in mapping.items() if m not in known)
    if unresolved:
        raise ValueError(
            f"{len(unresolved)} schedule team(s) not resolvable to martj42 names: "
            f"{unresolved}; add explicit overrides to octopaul.tournament.names"
        )

    fx = results_mod.wc2026_fixtures(res)
    fixture_teams = set(fx["home_team"].to_list()) | set(fx["away_team"].to_list())
    if fixture_teams and set(mapping.values()) != fixture_teams:
        missing = sorted(fixture_teams - set(mapping.values()))
        extra = sorted(set(mapping.values()) - fixture_teams)
        raise ValueError(
            f"mapped teams do not match martj42 2026 fixture teams "
            f"(missing {missing}, extra {extra})"
        )
    return mapping


def group_teams(
    schedule_teams: pl.DataFrame | None = None,
    results: pl.DataFrame | None = None,
) -> dict[str, list[str]]:
    """group letter 'A'..'L' -> the group's 4 teams in martj42 names."""
    teams = schedule_teams if schedule_teams is not None else schedule_mod.load_teams()
    mapping = wc_team_map(teams, results)
    out: dict[str, list[str]] = {}
    for row in teams.iter_rows(named=True):
        out.setdefault(row["group"].removeprefix("Group "), []).append(mapping[row["team"]])
    if sorted(out) != list("ABCDEFGHIJKL") or any(len(v) != 4 for v in out.values()):
        raise ValueError(f"bad group structure: { {g: len(v) for g, v in out.items()} }")
    return out

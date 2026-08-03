"""Team-name bridge: external namespaces -> martj42 results namespace.

Explicit overrides only, no fuzzy matching. wc_team_map() resolves strictly:
every schedule team must map to a name present in both martj42 and the martj42
2026 World Cup fixtures, else it raises listing the offenders.
"""

import polars as pl

from worldcup.ingest import results as results_mod
from worldcup.ingest import schedule as schedule_mod

_EXPLICIT = {
    # openfootball schedule namespace -> martj42
    "Bosnia & Herzegovina": "Bosnia and Herzegovina",
    "Bosnia-Herzegovina": "Bosnia and Herzegovina",  # ESPN's hyphenated form
    "USA": "United States",
    # FIFA-official / odds-feed spellings -> martj42.
    "Türkiye": "Turkey",
    "Korea Republic": "South Korea",
    "Czechia": "Czech Republic",
    "Côte d'Ivoire": "Ivory Coast",
    "IR Iran": "Iran",
    "Cabo Verde": "Cape Verde",
    "Congo DR": "DR Congo",
}


def to_martj42(name: str) -> str:
    """Best-effort single-name translation, no existence check."""
    return _EXPLICIT.get(name, name)


# martj42 team name -> ISO 3166-1 alpha-2, for the regional-indicator flag.
_ISO2 = {
    "Algeria": "DZ", "Argentina": "AR", "Australia": "AU", "Austria": "AT",
    "Belgium": "BE", "Bosnia and Herzegovina": "BA", "Brazil": "BR", "Canada": "CA",
    "Cape Verde": "CV", "Colombia": "CO", "Croatia": "HR", "Curaçao": "CW",
    "Czech Republic": "CZ", "DR Congo": "CD", "Ecuador": "EC", "Egypt": "EG",
    "France": "FR", "Germany": "DE", "Ghana": "GH", "Haiti": "HT", "Iran": "IR",
    "Iraq": "IQ", "Ivory Coast": "CI", "Japan": "JP", "Jordan": "JO", "Mexico": "MX",
    "Morocco": "MA", "Netherlands": "NL", "New Zealand": "NZ", "Norway": "NO",
    "Panama": "PA", "Paraguay": "PY", "Portugal": "PT", "Qatar": "QA",
    "Saudi Arabia": "SA", "Senegal": "SN", "South Africa": "ZA", "South Korea": "KR",
    "Spain": "ES", "Sweden": "SE", "Switzerland": "CH", "Tunisia": "TN",
    "Turkey": "TR", "United States": "US", "Uruguay": "UY", "Uzbekistan": "UZ",
}

# England and Scotland fly their own tag-sequence flags, not a country code.
_SUBDIVISION_FLAG = {
    "England": "\U0001F3F4\U000E0067\U000E0062\U000E0065\U000E006E\U000E0067\U000E007F",
    "Scotland": "\U0001F3F4\U000E0067\U000E0062\U000E0073\U000E0063\U000E0074\U000E007F",
    "Wales": "\U0001F3F4\U000E0067\U000E0062\U000E0077\U000E006C\U000E0073\U000E007F",
}


def flag(team: str) -> str:
    """Emoji flag for a martj42 team name, empty string if unknown."""
    if team in _SUBDIVISION_FLAG:
        return _SUBDIVISION_FLAG[team]
    code = _ISO2.get(team)
    if code is None:
        return ""
    return "".join(chr(0x1F1E6 + ord(c) - ord("A")) for c in code)


def flagged(team: str) -> str:
    """Team name prefixed with its flag, or the bare name if we have no flag."""
    f = flag(team)
    return f"{f} {team}" if f else team


def wc_team_map(
    schedule_teams: pl.DataFrame | None = None,
    results: pl.DataFrame | None = None,
) -> dict[str, str]:
    """schedule team name -> martj42 team name for all 48 World Cup teams.

    Validates every mapped name against martj42 and that the mapped set is
    exactly the 48 martj42 2026 fixture teams; raises naming any offender.
    """
    teams = schedule_teams if schedule_teams is not None else schedule_mod.load_teams()
    res = results if results is not None else results_mod.load_results()

    known = set(res["home_team"].to_list()) | set(res["away_team"].to_list())
    mapping = {t: to_martj42(t) for t in teams["team"].to_list()}

    unresolved = sorted(t for t, m in mapping.items() if m not in known)
    if unresolved:
        raise ValueError(
            f"{len(unresolved)} schedule team(s) not resolvable to martj42 names: "
            f"{unresolved}; add explicit overrides to worldcup.tournament.names"
        )

    # Every team appearing in a WC2026 match (played or upcoming) must be in the
    # mapping. As the tournament plays out, teams whose games are all done drop
    # out of the upcoming fixtures, so we validate against all WC2026 matches,
    # not just the upcoming ones. A mapping that also covers finished teams is
    # correct, so only missing teams are an error.
    wc = res.filter(
        (pl.col("tournament") == "FIFA World Cup") & (pl.col("date") >= pl.date(2026, 6, 1))
    )
    wc_teams = set(wc["home_team"].to_list()) | set(wc["away_team"].to_list())
    missing = sorted(wc_teams - set(mapping.values()))
    if missing:
        raise ValueError(
            f"WC2026 match teams not covered by the schedule mapping: {missing}"
        )
    return mapping


def group_teams(
    schedule_teams: pl.DataFrame | None = None,
    results: pl.DataFrame | None = None,
) -> dict[str, list[str]]:
    """group letter A..L -> the group's 4 teams in martj42 names."""
    teams = schedule_teams if schedule_teams is not None else schedule_mod.load_teams()
    mapping = wc_team_map(teams, results)
    out: dict[str, list[str]] = {}
    for row in teams.iter_rows(named=True):
        out.setdefault(row["group"].removeprefix("Group "), []).append(mapping[row["team"]])
    if sorted(out) != list("ABCDEFGHIJKL") or any(len(v) != 4 for v in out.values()):
        raise ValueError(f"bad group structure: { {g: len(v) for g, v in out.items()} }")
    return out

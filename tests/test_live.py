"""octopaul.ingest.live merge logic — fully synthetic, no network calls.

current_played() and _parse_scoreboard() are exercised with hand-built
frames/payloads so the precedence rules (martj42 wins, fixture inheritance,
UTC +/-1-day tolerance, neutral-flag guessing) are pinned down offline.
refresh_martj42()'s validation helper is tested on synthetic CSV text; the
download path itself is deliberately not tested here (network).
"""

import datetime as dt

import polars as pl
import pytest

from octopaul.ingest import live

MARTJ42_SCHEMA = {
    "date": pl.Date,
    "home_team": pl.Utf8,
    "away_team": pl.Utf8,
    "home_score": pl.Int64,
    "away_score": pl.Int64,
    "tournament": pl.Utf8,
    "city": pl.Utf8,
    "country": pl.Utf8,
    "neutral": pl.Boolean,
}

D = dt.date(2026, 6, 11)


def _results(rows: list[dict]) -> pl.DataFrame:
    defaults = {"tournament": "FIFA World Cup", "city": "Mexico City", "country": "Mexico"}
    return pl.DataFrame([{**defaults, **r} for r in rows], schema=MARTJ42_SCHEMA)


def _espn(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=live.ESPN_SCHEMA)


def test_no_espn_finals_returns_played_only():
    res = _results(
        [
            {"date": D, "home_team": "Mexico", "away_team": "South Africa",
             "home_score": 2, "away_score": 0, "neutral": False},
            {"date": D, "home_team": "South Korea", "away_team": "Czech Republic",
             "home_score": None, "away_score": None, "neutral": True},
        ]
    )
    out = live.current_played(results=res, espn_finals=_espn([]))
    assert out.height == 1
    assert out["home_team"].to_list() == ["Mexico"]


def test_martj42_wins_conflict_even_on_score_disagreement():
    res = _results(
        [
            {"date": D, "home_team": "Mexico", "away_team": "South Africa",
             "home_score": 2, "away_score": 0, "neutral": False},
        ]
    )
    espn = _espn(
        [
            {"date": D, "home_team": "Mexico", "away_team": "South Africa",
             "home_score": 3, "away_score": 1},  # disagreeing scores
        ]
    )
    out = live.current_played(results=res, espn_finals=espn)
    assert out.height == 1
    assert out.row(0, named=True)["home_score"] == 2  # martj42's score kept


def test_espn_fills_null_score_fixture_keeping_metadata():
    res = _results(
        [
            {"date": D, "home_team": "South Korea", "away_team": "Czech Republic",
             "home_score": None, "away_score": None, "neutral": True,
             "city": "Atlanta", "country": "United States"},
        ]
    )
    # ESPN's UTC date rolls one day past the venue-local martj42 date.
    espn = _espn(
        [
            {"date": D + dt.timedelta(days=1), "home_team": "South Korea",
             "away_team": "Czech Republic", "home_score": 1, "away_score": 2},
        ]
    )
    out = live.current_played(results=res, espn_finals=espn)
    assert out.height == 1
    row = out.row(0, named=True)
    assert (row["home_score"], row["away_score"]) == (1, 2)
    assert row["date"] == D  # fixture's venue-local date kept, not ESPN's UTC date
    assert row["city"] == "Atlanta" and row["country"] == "United States"
    assert row["neutral"] is True


def test_espn_flipped_orientation_realigns_scores():
    res = _results(
        [
            {"date": D, "home_team": "South Korea", "away_team": "Czech Republic",
             "home_score": None, "away_score": None, "neutral": True},
        ]
    )
    espn = _espn(
        [
            {"date": D, "home_team": "Czech Republic", "away_team": "South Korea",
             "home_score": 2, "away_score": 1},
        ]
    )
    out = live.current_played(results=res, espn_finals=espn)
    row = out.row(0, named=True)
    assert row["home_team"] == "South Korea"  # fixture orientation preserved
    assert (row["home_score"], row["away_score"]) == (1, 2)  # scores swapped to match


def test_espn_final_without_fixture_appended_with_guessed_neutral(capsys):
    res = _results(
        [
            {"date": D - dt.timedelta(days=30), "home_team": "Brazil",
             "away_team": "Chile", "home_score": 1, "away_score": 0, "neutral": False},
        ]
    )
    espn = _espn(
        [
            {"date": D, "home_team": "Mexico", "away_team": "South Africa",
             "home_score": 1, "away_score": 0},  # host nation at home
            {"date": D, "home_team": "Qatar", "away_team": "Switzerland",
             "home_score": 0, "away_score": 2},  # non-host at home
        ]
    )
    out = live.current_played(results=res, espn_finals=espn)
    assert out.height == 3
    by_home = {r["home_team"]: r for r in out.iter_rows(named=True)}
    assert by_home["Mexico"]["neutral"] is False  # host at home -> guessed not neutral
    assert by_home["Qatar"]["neutral"] is True
    assert by_home["Qatar"]["city"] is None and by_home["Qatar"]["country"] is None
    assert "no martj42 fixture row" in capsys.readouterr().out


def test_date_beyond_tolerance_does_not_match_fixture():
    res = _results(
        [
            {"date": D, "home_team": "South Korea", "away_team": "Czech Republic",
             "home_score": None, "away_score": None, "neutral": True},
        ]
    )
    espn = _espn(
        [
            {"date": D + dt.timedelta(days=2), "home_team": "South Korea",
             "away_team": "Czech Republic", "home_score": 1, "away_score": 0},
        ]
    )
    out = live.current_played(results=res, espn_finals=espn)
    # 2 days out: not the same match -> appended as its own row, fixture stays open
    assert out.height == 1
    assert out.row(0, named=True)["date"] == D + dt.timedelta(days=2)


def test_output_schema_matches_martj42():
    res = _results(
        [
            {"date": D, "home_team": "Mexico", "away_team": "South Africa",
             "home_score": None, "away_score": None, "neutral": False},
        ]
    )
    espn = _espn(
        [
            {"date": D, "home_team": "Mexico", "away_team": "South Africa",
             "home_score": 1, "away_score": 0},
        ]
    )
    out = live.current_played(results=res, espn_finals=espn)
    assert out.schema == res.schema


def test_parse_scoreboard_finished_only_and_name_mapping(capsys):
    payload = {
        "events": [
            {
                "date": "2026-06-11T19:00Z",
                "name": "Mexico vs South Africa",
                "competitions": [
                    {
                        "status": {"type": {"completed": True, "state": "post",
                                            "description": "Full Time"}},
                        "competitors": [
                            {"homeAway": "home", "score": "1",
                             "team": {"displayName": "Mexico"}},
                            {"homeAway": "away", "score": "0",
                             "team": {"displayName": "South Africa"}},
                        ],
                    }
                ],
            },
            {   # live match: must be excluded
                "date": "2026-06-12T02:00Z",
                "name": "Korea vs Czechia",
                "competitions": [
                    {
                        "status": {"type": {"completed": False, "state": "in",
                                            "description": "First Half"}},
                        "competitors": [
                            {"homeAway": "home", "score": "0",
                             "team": {"displayName": "Korea Republic"}},
                            {"homeAway": "away", "score": "0",
                             "team": {"displayName": "Czechia"}},
                        ],
                    }
                ],
            },
            {   # finished, ESPN variant names: mapped via to_martj42
                "date": "2026-06-12T02:00Z",
                "name": "USA vs Czechia",
                "competitions": [
                    {
                        "status": {"type": {"completed": True, "state": "post",
                                            "description": "Full Time"}},
                        "competitors": [
                            {"homeAway": "home", "score": "2",
                             "team": {"displayName": "USA"}},
                            {"homeAway": "away", "score": "2",
                             "team": {"displayName": "Czechia"}},
                        ],
                    }
                ],
            },
        ]
    }
    known = {"Mexico", "South Africa", "United States", "Czech Republic"}
    out = live._parse_scoreboard(payload, known)
    assert out.height == 2
    assert out["home_team"].to_list() == ["Mexico", "United States"]
    assert out["away_team"].to_list() == ["South Africa", "Czech Republic"]
    assert out["date"].to_list() == [dt.date(2026, 6, 11), dt.date(2026, 6, 12)]


def test_parse_scoreboard_warns_on_unmapped_name(capsys):
    payload = {
        "events": [
            {
                "date": "2026-06-11T19:00Z",
                "name": "Atlantis vs Mexico",
                "competitions": [
                    {
                        "status": {"type": {"completed": True, "state": "post",
                                            "description": "Full Time"}},
                        "competitors": [
                            {"homeAway": "home", "score": "1",
                             "team": {"displayName": "Atlantis"}},
                            {"homeAway": "away", "score": "0",
                             "team": {"displayName": "Mexico"}},
                        ],
                    }
                ],
            }
        ]
    }
    out = live._parse_scoreboard(payload, {"Mexico"})
    assert out.height == 1  # kept, not dropped
    assert out["home_team"].to_list() == ["Atlantis"]
    assert "Atlantis" in capsys.readouterr().out  # but loudly warned about


def test_validate_replacement_rejects_shrink_and_column_change():
    old = "a,b,c\n1,2,3\n4,5,6\n"
    assert live._validate_replacement("a,b,c\n1,2,3\n4,5,6\n7,8,9\n", old, "x") == 3
    with pytest.raises(ValueError, match="rows"):
        live._validate_replacement("a,b,c\n1,2,3\n", old, "x")
    with pytest.raises(ValueError, match="column set"):
        live._validate_replacement("a,b,zzz\n1,2,3\n4,5,6\n", old, "x")
    with pytest.raises(ValueError, match="fields"):
        live._validate_replacement("a,b,c\n1,2\n", None, "x")
    with pytest.raises(ValueError, match="empty"):
        live._validate_replacement("", None, "x")

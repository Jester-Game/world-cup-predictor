"""current_results(): full-frame merge of martj42 + ESPN finals (synthetic, offline)."""

import datetime as dt

import polars as pl

from octopaul.ingest.live import ESPN_SCHEMA, current_results

_RES_SCHEMA = {
    "date": pl.Date, "home_team": pl.Utf8, "away_team": pl.Utf8,
    "home_score": pl.Int64, "away_score": pl.Int64, "tournament": pl.Utf8,
    "city": pl.Utf8, "country": pl.Utf8, "neutral": pl.Boolean,
}


def _results() -> pl.DataFrame:
    return pl.DataFrame(
        [
            {"date": dt.date(2026, 6, 1), "home_team": "A", "away_team": "B",
             "home_score": 2, "away_score": 1, "tournament": "Friendly",
             "city": "X", "country": "Y", "neutral": False},
            {"date": dt.date(2026, 6, 11), "home_team": "Mexico", "away_team": "South Africa",
             "home_score": None, "away_score": None, "tournament": "FIFA World Cup",
             "city": "Mexico City", "country": "Mexico", "neutral": False},
            {"date": dt.date(2026, 6, 12), "home_team": "Canada", "away_team": "C",
             "home_score": None, "away_score": None, "tournament": "FIFA World Cup",
             "city": "Toronto", "country": "Canada", "neutral": False},
        ],
        schema=_RES_SCHEMA,
    )


def _espn_final() -> pl.DataFrame:
    return pl.DataFrame(
        [{"date": dt.date(2026, 6, 11), "home_team": "Mexico", "away_team": "South Africa",
          "home_score": 2, "away_score": 0}],
        schema=ESPN_SCHEMA,
    )


def test_fixture_filled_and_unplayed_retained():
    out = current_results(results=_results(), espn_finals=_espn_final())
    assert out.height == 3  # nothing lost, nothing duplicated
    mex = out.filter(pl.col("home_team") == "Mexico")
    assert mex["home_score"][0] == 2 and mex["away_score"][0] == 0
    assert mex["neutral"][0] is False and mex["city"][0] == "Mexico City"
    can = out.filter(pl.col("home_team") == "Canada")
    assert can["home_score"][0] is None  # still a fixture


def test_no_espn_finals_is_identity():
    out = current_results(results=_results(), espn_finals=pl.DataFrame(schema=ESPN_SCHEMA))
    assert out.height == 3
    assert out.filter(pl.col("home_score").is_null()).height == 2

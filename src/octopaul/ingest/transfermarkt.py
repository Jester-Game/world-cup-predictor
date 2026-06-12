"""Transfermarkt data: davidcariboo Kaggle archive + salimt datalake.

All loaders are lazy (pl.scan_csv) — game_lineups.csv alone is 352 MB.
Callers .collect() only what they need.
"""

import polars as pl

from octopaul.config import TM_ARCHIVE, TM_DATALAKE

_SCAN = {"infer_schema_length": 10_000}


# --- davidcariboo archive (weekly refresh, last 2026-06-02) ---

def players() -> pl.LazyFrame:
    return pl.scan_csv(TM_ARCHIVE / "players.csv", **_SCAN)


def player_valuations() -> pl.LazyFrame:
    return pl.scan_csv(TM_ARCHIVE / "player_valuations.csv", **_SCAN)


def appearances() -> pl.LazyFrame:
    return pl.scan_csv(TM_ARCHIVE / "appearances.csv", **_SCAN)


def game_lineups() -> pl.LazyFrame:
    return pl.scan_csv(TM_ARCHIVE / "game_lineups.csv", **_SCAN)


def games() -> pl.LazyFrame:
    return pl.scan_csv(TM_ARCHIVE / "games.csv", **_SCAN)


def national_teams() -> pl.LazyFrame:
    return pl.scan_csv(TM_ARCHIVE / "national_teams.csv", **_SCAN)


# --- salimt datalake (injury history + profiles) ---

def injuries() -> pl.LazyFrame:
    return pl.scan_csv(TM_DATALAKE / "player_injuries" / "player_injuries.csv", **_SCAN)


def profiles() -> pl.LazyFrame:
    return pl.scan_csv(TM_DATALAKE / "player_profiles" / "player_profiles.csv", **_SCAN)


def latest_market_values() -> pl.LazyFrame:
    return pl.scan_csv(
        TM_DATALAKE / "player_latest_market_value" / "player_latest_market_value.csv", **_SCAN
    )


def national_performances() -> pl.LazyFrame:
    return pl.scan_csv(
        TM_DATALAKE / "player_national_performances" / "player_national_performances.csv", **_SCAN
    )

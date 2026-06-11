"""martj42 international results, 1872 -> present.

results.csv carries future 2026 World Cup fixtures as rows with NA scores,
so this one file provides both training data and the group-stage schedule.
"""

import polars as pl

from octopaul.config import RESULTS_DIR

_SCORE_SCHEMA = {"home_score": pl.Int64, "away_score": pl.Int64}


def load_results() -> pl.DataFrame:
    df = pl.read_csv(
        RESULTS_DIR / "results.csv",
        null_values=["NA"],
        schema_overrides=_SCORE_SCHEMA,
    ).with_columns(pl.col("date").str.to_date())
    if df.schema["neutral"] != pl.Boolean:
        df = df.with_columns(
            (pl.col("neutral").cast(pl.Utf8).str.to_lowercase() == "true").alias("neutral")
        )
    return df


def played(results: pl.DataFrame | None = None) -> pl.DataFrame:
    df = results if results is not None else load_results()
    return df.filter(pl.col("home_score").is_not_null())


def wc2026_fixtures(results: pl.DataFrame | None = None) -> pl.DataFrame:
    df = results if results is not None else load_results()
    return df.filter(
        pl.col("home_score").is_null()
        & (pl.col("tournament") == "FIFA World Cup")
        & (pl.col("date") >= pl.date(2026, 6, 1))
    )


def load_goalscorers() -> pl.DataFrame:
    return pl.read_csv(
        RESULTS_DIR / "goalscorers.csv",
        null_values=["NA"],
        schema_overrides={"minute": pl.Int64},
    ).with_columns(pl.col("date").str.to_date())


def load_shootouts() -> pl.DataFrame:
    return pl.read_csv(RESULTS_DIR / "shootouts.csv", null_values=["NA"]).with_columns(
        pl.col("date").str.to_date()
    )

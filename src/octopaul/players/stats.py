"""Compile per-player stat tables for the 2026 squads (M1 inputs).

Joins resolved Transfermarkt ids against the local archive — market values,
club appearances (minutes/goals/assists), and injury history. No network.
Players without a resolved id (or with an id absent from a given table) get
nulls, never fabricated values; coverage columns make the gaps measurable.

Recency windows are computed relative to the tournament start, not "now",
so reruns are reproducible.
"""

import datetime as dt

import polars as pl

from octopaul.config import PROCESSED, TOURNAMENT_START
from octopaul.ingest import squads as squads_mod
from octopaul.ingest import transfermarkt as tm

KICKOFF = dt.date.fromisoformat(TOURNAMENT_START)
ONE_YEAR = KICKOFF - dt.timedelta(days=365)
TWO_YEARS = KICKOFF - dt.timedelta(days=730)


def _resolved() -> pl.DataFrame:
    path = PROCESSED / "players" / "player_ids.csv"
    if not path.exists():
        raise FileNotFoundError("run `python -m octopaul.players.resolve` first")
    return pl.read_csv(path)


def _latest_value(ids: pl.Series) -> pl.DataFrame:
    return (
        tm.player_valuations()
        .filter(pl.col("player_id").is_in(ids.to_list()))
        .with_columns(pl.col("date").str.to_date(strict=False))
        .sort("date")
        .group_by("player_id")
        .agg(
            pl.col("market_value_in_eur").last().alias("market_value_eur"),
            pl.col("date").last().alias("value_date"),
        )
        .collect()
    )


def _salimt_value_fallback(ids: pl.Series) -> pl.DataFrame:
    """Latest market value from the salimt datalake (raw EUR, verified same
    unit as the archive). The dump is stale (values through ~2025-09), so this
    is strictly a fallback for players the archive doesn't value — staleness
    is exposed via value_source/value_date, never hidden."""
    return (
        tm.latest_market_values()
        .filter(pl.col("player_id").is_in(ids.to_list()) & (pl.col("value") > 0))
        .select(
            "player_id",
            pl.col("value").cast(pl.Int64).alias("salimt_value_eur"),
            pl.col("date_unix").str.to_date(strict=False).alias("salimt_value_date"),
        )
        .collect()
    )


def _appearance_form(ids: pl.Series) -> pl.DataFrame:
    apps = (
        tm.appearances()
        .filter(pl.col("player_id").is_in(ids.to_list()))
        .with_columns(pl.col("date").str.to_date(strict=False))
        .filter(pl.col("date") >= TWO_YEARS)
        .collect()
    )
    recent = apps.filter(pl.col("date") >= ONE_YEAR)

    def agg(df: pl.DataFrame, suffix: str) -> pl.DataFrame:
        return df.group_by("player_id").agg(
            pl.len().alias(f"apps_{suffix}"),
            pl.col("minutes_played").sum().alias(f"minutes_{suffix}"),
            pl.col("goals").sum().alias(f"goals_{suffix}"),
            pl.col("assists").sum().alias(f"assists_{suffix}"),
            pl.col("yellow_cards").sum().alias(f"yellows_{suffix}"),
            pl.col("red_cards").sum().alias(f"reds_{suffix}"),
        )

    return agg(recent, "1y").join(agg(apps, "2y"), on="player_id", how="full", coalesce=True)


def _injury_load(ids: pl.Series) -> pl.DataFrame:
    return (
        tm.injuries()
        .with_columns(pl.col("player_id").cast(pl.Int64, strict=False))
        .filter(pl.col("player_id").is_in(ids.to_list()))
        .with_columns(
            pl.col("from_date").str.to_date(strict=False),
            pl.col("end_date").str.to_date(strict=False),
        )
        .filter(pl.col("from_date") >= TWO_YEARS)
        .group_by("player_id")
        .agg(
            pl.col("days_missed").cast(pl.Int64, strict=False).sum().alias("injury_days_2y"),
            pl.len().alias("injury_spells_2y"),
            pl.col("end_date").max().alias("last_injury_end"),
        )
        .collect()
    )


def build() -> pl.DataFrame:
    res = _resolved()
    sq = squads_mod.load_squads()
    ids = res["tm_player_id"]

    out = (
        sq.join(res.select("team", "player", "tm_player_id", "tm_name", "stage"), on=["team", "player"], how="left")
        .join(_latest_value(ids), left_on="tm_player_id", right_on="player_id", how="left")
        .join(_salimt_value_fallback(ids), left_on="tm_player_id", right_on="player_id", how="left")
        .with_columns(
            pl.when(pl.col("market_value_eur").is_not_null())
            .then(pl.lit("archive"))
            .when(pl.col("salimt_value_eur").is_not_null())
            .then(pl.lit("datalake-stale-2025"))
            .otherwise(pl.lit(None))
            .alias("value_source"),
            pl.coalesce("market_value_eur", "salimt_value_eur").alias("market_value_eur"),
            pl.coalesce("value_date", "salimt_value_date").alias("value_date"),
        )
        .drop("salimt_value_eur", "salimt_value_date")
        .join(_appearance_form(ids), left_on="tm_player_id", right_on="player_id", how="left")
        .join(_injury_load(ids), left_on="tm_player_id", right_on="player_id", how="left")
        .with_columns(
            (pl.col("goals_1y") / (pl.col("minutes_1y") / 90)).round(3).alias("goals_per90_1y"),
            (pl.col("assists_1y") / (pl.col("minutes_1y") / 90)).round(3).alias("assists_per90_1y"),
            # still injured at kickoff = last recorded spell ends after tournament start
            (pl.col("last_injury_end") > KICKOFF).fill_null(False).alias("injured_at_kickoff"),
        )
    )
    return out


def main() -> None:
    out_dir = PROCESSED / "players"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = build()
    df.write_csv(out_dir / "player_stats.csv")

    n = df.height
    print(f"player_stats.csv: {n} rows")
    for col in ("tm_player_id", "market_value_eur", "minutes_1y", "injury_days_2y"):
        cov = 1 - df[col].null_count() / n
        print(f"  coverage {col:<18} {cov:.1%}")
    flagged = df.filter(pl.col("injured_at_kickoff"))
    print(f"  players with injury spell open past kickoff: {flagged.height}")
    if flagged.height:
        print(flagged.select("team", "player", "pos", "last_injury_end").head(15))

    team_value = (
        df.group_by("team")
        .agg((pl.col("market_value_eur").sum() / 1e6).round(0).alias("squad_value_m_eur"))
        .sort("squad_value_m_eur", descending=True)
    )
    print("\nTop 10 squads by total market value (sanity check):")
    print(team_value.head(10))


if __name__ == "__main__":
    main()

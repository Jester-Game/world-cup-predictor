"""M1 player rating v1 — heuristic, deliberately NOT wired into predictions.

rating = z-score of log10(latest market value), the best-validated single
public proxy for international player quality. Club form (per-90s) and
availability are carried as separate columns rather than folded into one
opaque number. This module makes the player layer inspectable; it enters
the prediction chain only when the L2 ablation harness demonstrates a
calibration gain over the team-level baseline (docs/design.md).

Team strength v1 = mean rating of the squad's top 18 by rating (a crude
XI+bench proxy until the expected-XI model M2 exists), with coverage
columns so missing-data teams are visibly uncertain, never silently equal.
"""

import numpy as np
import polars as pl

from octopaul.config import PROCESSED


def build() -> tuple[pl.DataFrame, pl.DataFrame]:
    stats = pl.read_csv(PROCESSED / "players" / "player_stats.csv")
    valued = stats.filter(pl.col("market_value_eur") > 0)
    logv = valued.select(pl.col("market_value_eur").log(10).alias("lv"))["lv"]
    mu, sigma = logv.mean(), logv.std()

    ratings = stats.with_columns(
        ((pl.col("market_value_eur").log(10) - mu) / sigma).round(3).alias("rating")
    ).select(
        "team", "player", "pos", "age_at_kickoff", "tm_player_id",
        "market_value_eur", "rating", "minutes_1y", "goals_per90_1y",
        "assists_per90_1y", "injury_days_2y",
    )

    team = (
        ratings.filter(pl.col("rating").is_not_null())
        .sort("rating", descending=True)
        .group_by("team", maintain_order=True)
        .agg(
            pl.col("rating").head(18).mean().round(3).alias("team_rating_top18"),
            pl.col("rating").head(18).len().alias("rated_players_top18"),
            pl.len().alias("rated_players_total"),
        )
        .join(
            ratings.group_by("team").agg(pl.len().alias("squad_size")),
            on="team",
        )
        .with_columns(
            (pl.col("rated_players_total") / pl.col("squad_size")).round(3).alias("value_coverage")
        )
        .sort("team_rating_top18", descending=True)
    )
    return ratings, team


def main() -> None:
    out = PROCESSED / "players"
    ratings, team = build()
    ratings.write_csv(out / "player_ratings.csv")
    team.write_csv(out / "team_strength_v1.csv")
    print(f"player_ratings.csv: {ratings.height} rows "
          f"({ratings['rating'].null_count()} without market value -> null rating)")
    with pl.Config(tbl_rows=12):
        print("\nTeam strength v1 (top 12) — heuristic, unwired:")
        print(team.head(12))
        print("\nLowest coverage (least trustworthy aggregates):")
        print(team.sort("value_coverage").head(6))


if __name__ == "__main__":
    main()

"""Final 26-man squads for all 48 teams, from openfootball squads.json."""

import json

import polars as pl

from worldcup.config import SCHEDULE_DIR, TOURNAMENT_START


def load_squads() -> pl.DataFrame:
    with open(SCHEDULE_DIR / "worldcup.squads.json", encoding="utf-8") as f:
        teams = json.load(f)
    rows = []
    for t in teams:
        for p in t.get("players", []):
            rows.append(
                {
                    "team": t.get("name"),
                    "fifa_code": t.get("fifa_code"),
                    "group": t.get("group"),
                    "number": p.get("number"),
                    "pos": p.get("pos"),
                    "player": p.get("name"),
                    "date_of_birth": p.get("date_of_birth"),
                }
            )
    return (
        pl.DataFrame(rows)
        .with_columns(pl.col("date_of_birth").str.to_date(strict=False))
        .with_columns(
            ((pl.lit(TOURNAMENT_START).str.to_date() - pl.col("date_of_birth")).dt.total_days() / 365.25)
            .round(1)
            .alias("age_at_kickoff")
        )
    )

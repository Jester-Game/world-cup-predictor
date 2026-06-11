"""StatsBomb open-data event files for WC 2018 (season 3) and WC 2022 (season 106).

Only the selectively-extracted World Cup slice lives in the data room;
events/lineups are loaded per match on demand — never all at once.
"""

import json

import polars as pl

from octopaul.config import STATSBOMB_DATA

MODERN_SEASONS = ("3", "106")  # 2018, 2022


def load_matches(seasons: tuple[str, ...] = MODERN_SEASONS) -> pl.DataFrame:
    rows = []
    for season_file in seasons:
        with open(STATSBOMB_DATA / "matches" / "43" / f"{season_file}.json", encoding="utf-8") as f:
            for m in json.load(f):
                rows.append(
                    {
                        "match_id": m["match_id"],
                        "season": m["season"]["season_name"],
                        "date": m["match_date"],
                        "home": m["home_team"]["home_team_name"],
                        "away": m["away_team"]["away_team_name"],
                        "home_score": m["home_score"],
                        "away_score": m["away_score"],
                        "stage": m["competition_stage"]["name"],
                    }
                )
    return pl.DataFrame(rows).with_columns(pl.col("date").str.to_date())


def events(match_id: int) -> list[dict]:
    with open(STATSBOMB_DATA / "events" / f"{match_id}.json", encoding="utf-8") as f:
        return json.load(f)


def lineups(match_id: int) -> list[dict]:
    with open(STATSBOMB_DATA / "lineups" / f"{match_id}.json", encoding="utf-8") as f:
        return json.load(f)


def available_event_files() -> int:
    return len(list((STATSBOMB_DATA / "events").glob("*.json")))


def available_lineup_files() -> int:
    return len(list((STATSBOMB_DATA / "lineups").glob("*.json")))

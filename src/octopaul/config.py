"""Paths into the data room (raw downloads, outside the repo) and project storage."""

import os
from pathlib import Path

DATA_ROOM = Path(os.environ.get("OCTOPAUL_DATA_ROOM", "/Users/sid/Documents/#36 World Cup"))

RESULTS_DIR = DATA_ROOM / "international_results-master"
SCHEDULE_DIR = DATA_ROOM / "2026 WC Schedule"
STATSBOMB_DATA = DATA_ROOM / "statsbomb-wc" / "data"
TM_ARCHIVE = DATA_ROOM / "archive"
TM_DATALAKE = DATA_ROOM / "football-datasets-main" / "datalake" / "transfermarkt"
FIFA_SQUADS_PDF = DATA_ROOM / "SquadLists-English.pdf"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED = PROJECT_ROOT / "data" / "processed"
PREDICTIONS = PROJECT_ROOT / "predictions"

TOURNAMENT_START = "2026-06-11"

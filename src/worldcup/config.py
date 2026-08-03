"""Where the data lives, and which pieces you actually need.

Everything defaults to inside the repo, so a fresh clone works with no manual
setup. Point WORLDCUP_DATA_ROOM at another directory to keep downloads
elsewhere, which is worth doing on Colab if you mount Drive.

The data comes in tiers, and you only need the first to run the model:

  core           7 MB  every international match since 1872. The 2026 fixture
                        list it pairs with is already committed here.
  statsbomb     380 MB  ball-by-ball events for the 2018 and 2022 World Cups.
                        Only the expected-goals and match-engine experiments
                        touch it.
  transfermarkt 700 MB  player market values, appearances, injuries. Only the
                        squad-value experiments touch it, and it needs a free
                        Kaggle account, so we cannot fetch it for you.

Run `worldcup setup --list` to see what you have and what each tier unlocks.
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOM = Path(os.environ.get("WORLDCUP_DATA_ROOM", PROJECT_ROOT / "data" / "raw"))

# Core tier, downloaded by `worldcup setup core`.
RESULTS_DIR = DATA_ROOM / "international_results-master"

# Committed: the 2026 fixture list, venues, groups and teams from openfootball
# (public domain), about 40 KB. Fixed now the tournament is over.
SCHEDULE_DIR = PROJECT_ROOT / "data" / "schedule"

# Optional tiers. statsbomb downloads; transfermarkt is fetched by hand.
STATSBOMB_DATA = DATA_ROOM / "statsbomb" / "data"
TM_ARCHIVE = DATA_ROOM / "transfermarkt"
TM_DATALAKE = DATA_ROOM / "transfermarkt-extra" / "datalake" / "transfermarkt"

PROCESSED = PROJECT_ROOT / "data" / "processed"
PREDICTIONS = PROJECT_ROOT / "predictions"

TOURNAMENT_START = "2026-06-11"

# Optional API keys, bring your own. The two scout/odds features need them, the
# core forecasting does not. console.groq.com for GROQ_API_KEY,
# the-odds-api.com for THE_ODDS_API_KEY. Both have a free tier.
KEY_HINTS = {
    "GROQ_API_KEY": "console.groq.com (free tier)",
    "THE_ODDS_API_KEY": "the-odds-api.com (free tier)",
}


def get_key(name: str, root: Path | None = None) -> str | None:
    """Read an API key, repo .env first then the environment.

    Returns None when the key is absent. Never raises just for being missing,
    and never logs the value. Callers raise a friendly error only when a key is
    actually needed.
    """
    env_file = (root or PROJECT_ROOT) / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line.startswith("#") or "=" not in line:
                continue
            key_name, _, value = line.partition("=")
            if key_name.strip() == name:
                value = value.strip().strip("'\"")
                if value:
                    return value
    value = os.environ.get(name, "").strip()
    return value or None

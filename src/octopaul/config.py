"""Where the data lives and where the project writes.

Everything defaults to inside the repo, so a fresh clone works with no manual
setup. `octopaul setup` downloads the results archive into data/raw. Point
OCTOPAUL_DATA_ROOM at another directory if you already keep the files elsewhere.
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Downloaded, gitignored: martj42 international results (CC0), about 13 MB.
DATA_ROOM = Path(os.environ.get("OCTOPAUL_DATA_ROOM", PROJECT_ROOT / "data" / "raw"))
RESULTS_DIR = DATA_ROOM / "international_results-master"

# Committed: the 2026 fixture list, venues, groups and teams from openfootball
# (public domain), about 40 KB. Fixed now the tournament is over.
SCHEDULE_DIR = PROJECT_ROOT / "data" / "schedule"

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

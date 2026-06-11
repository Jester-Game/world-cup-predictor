"""The Odds API v4 client (stdlib-only) for World Cup market snapshots.

BUDGET WARNING: the free tier allows 500 requests/month total. Every call to
fetch_h2h() or fetch_outrights() spends exactly one request and persists the
raw response under data/processed/odds/ so it never has to be refetched.
Never call these in a loop. The API key comes from the THE_ODDS_API_KEY env
var, falling back to the repo .env file; it is never logged or printed.
"""

import json
import os
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from octopaul.config import PROCESSED, PROJECT_ROOT

ODDS_DIR = PROCESSED / "odds"
_BASE = "https://api.the-odds-api.com/v4/sports"


def _api_key() -> str:
    key = os.environ.get("THE_ODDS_API_KEY", "").strip()
    if key:
        return key
    env_file = PROJECT_ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line.startswith("#") or "=" not in line:
                continue
            name, _, value = line.partition("=")
            if name.strip() == "THE_ODDS_API_KEY" and value.strip():
                return value.strip().strip("'\"")
    raise RuntimeError("THE_ODDS_API_KEY not set in environment or .env")


def _fetch(sport: str, markets: str, suffix: str) -> tuple[Any, str | None]:
    params = urllib.parse.urlencode(
        {
            "regions": "us",
            "markets": markets,
            "oddsFormat": "decimal",
            "apiKey": _api_key(),
        }
    )
    req = urllib.request.Request(f"{_BASE}/{sport}/odds?{params}")
    with urllib.request.urlopen(req, timeout=30) as resp:
        body = resp.read()
        remaining = resp.headers.get("x-requests-remaining")

    parsed = json.loads(body)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
    ODDS_DIR.mkdir(parents=True, exist_ok=True)
    out = ODDS_DIR / f"{stamp}_{suffix}.json"
    out.write_bytes(body)
    return parsed, remaining


def fetch_h2h() -> tuple[Any, str | None]:
    return _fetch("soccer_fifa_world_cup", "h2h", "h2h")


def fetch_outrights() -> tuple[Any, str | None]:
    return _fetch("soccer_fifa_world_cup_winner", "outrights", "outright")


def latest_snapshot(suffix: str) -> Path | None:
    if not ODDS_DIR.exists():
        return None
    files = sorted(ODDS_DIR.glob(f"*_{suffix}.json"))
    return files[-1] if files else None

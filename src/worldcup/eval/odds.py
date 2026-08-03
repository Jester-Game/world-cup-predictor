"""The Odds API v4 client (stdlib-only) for World Cup market snapshots.

BUDGET WARNING: free tier is 500 requests/month. Each fetch_h2h() /
fetch_outrights() call spends one request and persists the raw response under
data/processed/odds/; never call them in a loop. The key comes from
THE_ODDS_API_KEY (env, then repo .env) and is never logged.
"""

import json
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from worldcup.config import PROCESSED, PROJECT_ROOT, get_key

ODDS_DIR = PROCESSED / "odds"
_BASE = "https://api.the-odds-api.com/v4/sports"


def _api_key() -> str:
    # .env first, then the environment. Needed only for the market sheet.
    key = get_key("THE_ODDS_API_KEY", PROJECT_ROOT)
    if not key:
        raise RuntimeError(
            "THE_ODDS_API_KEY not set. Put it in .env (THE_ODDS_API_KEY=...). "
            "Get a free key at the-odds-api.com."
        )
    return key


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

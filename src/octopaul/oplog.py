"""Operations log: append-only JSONL record of what the system actually did.

Every pipeline step and server action writes one event here. The dashboard
tails it so the internal process is visible, not narrated. Events are facts
about executed actions — never predictions, never editorial.
"""

import datetime as dt
import json

from octopaul.config import PROCESSED

LOG_PATH = PROCESSED / "oplog.jsonl"


def log_event(component: str, message: str, **fields) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    event = {
        "ts": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "component": component,
        "message": message,
        **fields,
    }
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")


def tail(n: int = 50) -> list[dict]:
    if not LOG_PATH.exists():
        return []
    lines = LOG_PATH.read_text(encoding="utf-8").splitlines()
    out = []
    for line in lines[-n:]:
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            out.append({"ts": "", "component": "oplog", "message": f"unparseable: {line[:80]}"})
    return out

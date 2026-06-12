"""Intelligence officer: web-searches team news, returns structured availability.

Two stages: groq/compound-mini performs the web search SERVER-SIDE (Groq's
built-in tools), then llama-3.1-8b-instant converts the findings into strict
JSON records. The boundary from docs/design.md holds: nothing here is a
probability; every output carries provenance and a retrieval timestamp and
enters M3 availability as ordinary, logged, human-auditable data.

Honesty notes baked into the format: status values are what sources REPORT,
not ground truth; compound may surface stale or wrong articles, so records
keep the raw scouting report alongside for audit. Budget: scout only teams
with a match in the next ~48h, not all 48 squads daily.
"""

import datetime as dt
import json

from octopaul.config import PROCESSED
from octopaul.intel.groq_client import EXTRACT_MODEL, SCOUT_MODEL, chat, text_of

SCOUT_PROMPT = (
    "Search for news from the last 3 days about the {team} national football "
    "team at the 2026 FIFA World Cup. Summarize everything availability-"
    "relevant that sources actually report: injuries, suspensions, fitness "
    "doubts, players returning to fitness, AND projected/expected starting "
    "lineups or selection debates. Name players and cite where each item came "
    "from. Faithfully summarize what the search returned — only say there is "
    "no news if the search results genuinely contain none."
)

EXTRACT_PROMPT = (
    'Convert this scouting report to JSON of the form '
    '{{"records": [{{"player": str, "team": str, "status": "out"|"doubtful"|'
    '"fit"|"suspended"|"unknown", "detail": str}}]}}. Include only players with '
    "explicit availability information; an empty records list is the correct "
    "output when the report has none. Never invent players.\n\nREPORT:\n{report}"
)


def extract_availability(report: str) -> list[dict]:
    resp = chat(
        [{"role": "user", "content": EXTRACT_PROMPT.format(report=report)}],
        model=EXTRACT_MODEL,
        json_mode=True,
        temperature=0.0,
    )
    return json.loads(text_of(resp)).get("records", [])


def scout(team: str) -> dict:
    resp = chat(
        [{"role": "user", "content": SCOUT_PROMPT.format(team=team)}],
        model=SCOUT_MODEL,
        temperature=0.1,
        max_tokens=4096,  # compound burns tokens on search results + reasoning
    )
    report = text_of(resp)
    msg = resp.get("choices", [{}])[0].get("message", {})
    tools = msg.get("executed_tools") or resp.get("executed_tools")

    out = {
        "team": team,
        "retrieved_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "records": extract_availability(report),
        "report": report,
        "executed_tools": tools,
    }
    intel_dir = PROCESSED / "intel"
    intel_dir.mkdir(parents=True, exist_ok=True)
    path = intel_dir / f"{dt.date.today()}_{team.replace(' ', '_')}.json"
    path.write_text(json.dumps(out, indent=2))
    out["saved_to"] = str(path)
    return out

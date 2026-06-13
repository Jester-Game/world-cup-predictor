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

# Common abbreviations/inputs -> canonical national-team names. A vague query
# like "usa" makes the compound model's web search pull in a huge context that
# Groq rejects with 413; a specific national-team name keeps the search tight.
_TEAM_ALIASES = {
    "usa": "United States", "us": "United States", "usmnt": "United States",
    "uk": "England", "korea": "South Korea", "holland": "Netherlands",
    "bosnia": "Bosnia and Herzegovina", "czechia": "Czech Republic",
    "ivory coast": "Côte d'Ivoire", "uae": "United Arab Emirates",
}


def normalize_team(team: str) -> str:
    t = team.strip()
    return _TEAM_ALIASES.get(t.lower(), t.title() if t.islower() else t)


SCOUT_PROMPT = (
    "Search recent news (last ~3 days) about the {team} men's national soccer "
    "team's squad for the 2026 FIFA World Cup. In one concise summary report "
    "only availability-relevant facts the sources actually state — injuries, "
    "suspensions, fitness doubts, returns to fitness, and projected starting XI "
    "or selection debates — naming the player and the source for each. Keep it "
    "brief (a short list, not long quotes). If the sources show no significant "
    "news, say exactly that."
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
    team = normalize_team(team)
    try:
        resp = chat(
            [{"role": "user", "content": SCOUT_PROMPT.format(team=team)}],
            model=SCOUT_MODEL,
            temperature=0.1,
            max_tokens=4096,  # compound burns tokens on search results + reasoning
        )
    except Exception as e:
        # Compound web search can fail transiently (413/5xx) even after retries.
        # Degrade honestly rather than crash the caller / show a raw 500.
        report = None
        tools = None
        unavailable = f"(scouting temporarily unavailable: {e})"
    else:
        report = text_of(resp)
        msg = resp.get("choices", [{}])[0].get("message", {})
        tools = msg.get("executed_tools") or resp.get("executed_tools")
        unavailable = None

    out = {
        "team": team,
        "retrieved_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "records": extract_availability(report) if report else [],
        "report": report if report else unavailable,
        "executed_tools": tools,
        "unavailable": unavailable is not None,
    }
    # Always persist (success or degraded), so saved_to is always defined and
    # the operations record is complete either way.
    intel_dir = PROCESSED / "intel"
    intel_dir.mkdir(parents=True, exist_ok=True)
    path = intel_dir / f"{dt.date.today()}_{team.replace(' ', '_')}.json"
    path.write_text(json.dumps(out, indent=2))
    out["saved_to"] = str(path)
    return out

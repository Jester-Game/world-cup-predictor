"""Intel module tests — offline only, the network path is exercised manually."""

import json

import octopaul.intel.officer as officer
from octopaul.intel.groq_client import _key


def test_key_from_env(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test123")
    assert _key() == "gsk_test123"


def test_extract_parses_canned_response(monkeypatch):
    canned = {
        "choices": [
            {"message": {"content": json.dumps({"records": [
                {"player": "Chris Richards", "team": "United States",
                 "status": "fit", "detail": "cleared after ankle injury"}
            ]})}}
        ]
    }
    monkeypatch.setattr(officer, "chat", lambda *a, **k: canned)
    records = officer.extract_availability("some report")
    assert records == [
        {"player": "Chris Richards", "team": "United States",
         "status": "fit", "detail": "cleared after ankle injury"}
    ]


def test_extract_empty_records(monkeypatch):
    canned = {"choices": [{"message": {"content": '{"records": []}'}}]}
    monkeypatch.setattr(officer, "chat", lambda *a, **k: canned)
    assert officer.extract_availability("nothing here") == []


def test_prompts_demand_honesty():
    assert "Never invent players" in officer.EXTRACT_PROMPT
    assert "actually report" in officer.SCOUT_PROMPT or "actually say" in officer.SCOUT_PROMPT

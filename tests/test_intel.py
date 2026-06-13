"""Intel module tests — offline only, the network path is exercised manually."""

import json

import octopaul.intel.groq_client as gc
import octopaul.intel.officer as officer
from octopaul.intel.groq_client import _key


def test_env_file_is_authoritative_over_shell(monkeypatch, tmp_path):
    # .env wins over a (possibly stale) shell export — the bug fix this pins.
    (tmp_path / ".env").write_text("GROQ_API_KEY=gsk_from_env_file\n")
    monkeypatch.setattr(gc, "PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_stale_shell")
    assert _key() == "gsk_from_env_file"


def test_key_falls_back_to_shell_when_no_env_file(monkeypatch, tmp_path):
    monkeypatch.setattr(gc, "PROJECT_ROOT", tmp_path)  # no .env here
    monkeypatch.setenv("GROQ_API_KEY", "gsk_shell_only")
    assert _key() == "gsk_shell_only"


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
    assert "actually state" in officer.SCOUT_PROMPT or "no significant news" in officer.SCOUT_PROMPT


def test_team_aliases_normalize():
    assert officer.normalize_team("usa") == "United States"
    assert officer.normalize_team("korea") == "South Korea"
    assert officer.normalize_team("Brazil") == "Brazil"  # already canonical, untouched

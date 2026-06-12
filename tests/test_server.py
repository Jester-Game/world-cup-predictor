"""Server + oplog tests — function-level, no sockets, no network."""

import json

import octopaul.oplog as oplog
from octopaul.server import latest_odds_summary, players_table


def test_oplog_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(oplog, "LOG_PATH", tmp_path / "oplog.jsonl")
    oplog.log_event("test", "first", n=1)
    oplog.log_event("test", "second", n=2)
    events = oplog.tail(10)
    assert [e["message"] for e in events] == ["first", "second"]
    assert events[1]["n"] == 2


def test_oplog_tail_survives_garbage(tmp_path, monkeypatch):
    path = tmp_path / "oplog.jsonl"
    monkeypatch.setattr(oplog, "LOG_PATH", path)
    oplog.log_event("test", "good")
    with open(path, "a") as f:
        f.write("not json\n")
    events = oplog.tail(10)
    assert len(events) == 2 and "unparseable" in events[1]["message"]


def test_players_table_filters():
    rows = players_table("argentina")
    assert rows and all(
        "argentina" in (r["team"] or "").lower() or "argentina" in (r["player"] or "").lower()
        for r in rows
    )


def test_odds_summary_reads_saved_snapshot():
    d = latest_odds_summary()
    assert d["snapshot"] is None or (d["games"] and "best_prices" in d["games"][0])


def test_dynamic_dashboard_has_panels_and_no_innerhtml():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "build_dashboard", Path(__file__).parents[1] / "scripts" / "build_dashboard.py"
    )
    bd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bd)
    html = bd.build(dynamic=True)
    for marker in ("/api/live", "/api/scout", "/api/simulate", "/api/log", "Operations log"):
        assert marker in html
    assert "innerHTML" not in html  # DOM-methods-only contract
    static = bd.build(dynamic=False)
    assert "/api/scout" not in static and "octopaul serve" in static

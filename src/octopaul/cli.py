"""octopaul CLI — every routine operation as one command, no assistant required.

Commands:
  update    refresh martj42 CSVs in the data room (validated, .bak kept)
  predict   run the Monte Carlo, write a new predictions/<UTC>/ directory
  score     score every finished fixture into predictions/scores_ledger.csv
  sheet     regenerate the paper money sheet for the newest predictions
  validate  run the data room gate
  live      print the live ESPN scoreboard
  show      latest tournament table, upcoming match probs, ledger summary
  daily     update -> predict -> score -> sheet, stopping at first failure
  scout     LLM intelligence officer: web-search injury/lineup news for a team
  dashboard build dashboard/index.html from the latest artifacts and open it
  serve     run the local interactive dashboard server (http://127.0.0.1:8765)

Run via: uv run octopaul <command>
"""

import argparse
import subprocess
import sys

import polars as pl

from octopaul.config import PREDICTIONS, PROJECT_ROOT


def _script(name: str, *args: str) -> int:
    return subprocess.call([sys.executable, str(PROJECT_ROOT / "scripts" / name), *args])


def cmd_update() -> int:
    from octopaul.ingest.live import refresh_martj42

    for fname, n in refresh_martj42().items():
        print(f"  {fname}: {n} rows")
    return 0


def cmd_live() -> int:
    import json
    import urllib.request

    url = "https://site.api.espn.com/apis/site/v2/sports/soccer/fifa.world/scoreboard"
    with urllib.request.urlopen(url, timeout=20) as r:
        d = json.load(r)
    events = d.get("events", [])
    if not events:
        print("no matches on the ESPN board right now")
    for ev in events:
        c = ev["competitions"][0]
        t = {x["homeAway"]: (x["team"]["displayName"], x.get("score")) for x in c["competitors"]}
        st = ev["status"]
        print(
            f"{t['home'][0]} {t['home'][1]} - {t['away'][1]} {t['away'][0]}"
            f"  | {st['type']['description']} {st.get('displayClock', '')}"
        )
    return 0


def cmd_show() -> int:
    pred_metas = sorted(PREDICTIONS.glob("*/meta.json"))
    if not pred_metas:
        print("no predictions yet — run: uv run octopaul predict")
        return 1
    pred_dir = pred_metas[-1].parent
    print(f"latest predictions: {pred_dir.name}\n")
    tp = pl.read_csv(pred_dir / "tournament_probs.csv")
    with pl.Config(tbl_rows=12, tbl_width_chars=120):
        print(tp.head(12))
    mp_path = pred_dir / "match_probs_upcoming.csv"
    if mp_path.exists():
        with pl.Config(tbl_rows=-1, tbl_cols=-1, fmt_str_lengths=44, tbl_width_chars=150):
            print(pl.read_csv(mp_path))
    ledger_path = PREDICTIONS / "scores_ledger.csv"
    if ledger_path.exists():
        ledger = pl.read_csv(ledger_path)
        print(f"\nledger: {ledger.height} scored match(es)")
        print(
            ledger.select(
                pl.col("brier").mean().round(4).alias("model_brier"),
                pl.col("market_brier").mean().round(4).alias("market_brier"),
                pl.col("log_loss").mean().round(4).alias("model_logloss"),
                pl.col("market_log_loss").mean().round(4).alias("market_logloss"),
            )
        )
    return 0


def cmd_scout(team: str) -> int:
    from octopaul.intel.officer import scout

    out = scout(team)
    print(f"scouted {out['team']} at {out['retrieved_utc']} -> {out['saved_to']}")
    if not out["records"]:
        print("no availability information found")
    for r in out["records"]:
        print(f"  [{r.get('status', '?'):<9}] {r.get('player', '?')} — {r.get('detail', '')}")
    print("\n--- raw report (audit) ---")
    print(out["report"][:1500])
    return 0


def cmd_daily(sims: int) -> int:
    steps: list[tuple[str, object]] = [
        ("update", cmd_update),
        ("predict", lambda: _script("run_predictions.py", "--sims", str(sims))),
        ("score", lambda: _script("score_predictions.py")),
        ("sheet", lambda: _script("money_sheet.py")),
        ("dashboard", lambda: _script("build_dashboard.py")),
    ]
    for name, fn in steps:
        print(f"\n== {name} ==")
        rc = fn()
        if rc != 0:
            print(f"daily stopped: step '{name}' failed with exit {rc}")
            return rc
    print("\ndaily complete — remember to commit predictions/ for the timestamp")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="octopaul",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("update")
    p_pred = sub.add_parser("predict")
    p_pred.add_argument("--sims", type=int, default=20_000)
    p_pred.add_argument("--seed", type=int, default=42)
    sub.add_parser("score")
    sub.add_parser("sheet")
    sub.add_parser("validate")
    sub.add_parser("live")
    sub.add_parser("show")
    p_daily = sub.add_parser("daily")
    p_daily.add_argument("--sims", type=int, default=20_000)
    p_scout = sub.add_parser("scout")
    p_scout.add_argument("team")
    sub.add_parser("dashboard")
    p_serve = sub.add_parser("serve")
    p_serve.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    dispatch = {
        "update": lambda: cmd_update(),
        "predict": lambda: _script(
            "run_predictions.py", "--sims", str(args.sims), "--seed", str(args.seed)
        ),
        "score": lambda: _script("score_predictions.py"),
        "sheet": lambda: _script("money_sheet.py"),
        "validate": lambda: _script("validate_data.py"),
        "live": lambda: cmd_live(),
        "show": lambda: cmd_show(),
        "daily": lambda: cmd_daily(args.sims),
        "scout": lambda: cmd_scout(args.team),
        "dashboard": lambda: (_script("build_dashboard.py") or subprocess.call(["open", str(PROJECT_ROOT / "dashboard" / "index.html")])),
        "serve": lambda: __import__("octopaul.server", fromlist=["main"]).main(args.port),
    }
    from octopaul.oplog import log_event

    log_event("cli", f"{args.cmd} started")
    rc = dispatch[args.cmd]() or 0
    log_event("cli", f"{args.cmd} finished", exit_code=rc)
    sys.exit(rc)

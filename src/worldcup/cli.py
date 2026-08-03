"""worldcup CLI, every routine operation as one command, no assistant required.

Commands:
  setup     download the match archive, then check it; run this first
  backtest  score the model against a past tournament, any in the data
  update    refresh the match CSVs to the latest upstream (validated, .bak kept)
  predict   run the Monte Carlo, write a new predictions/<UTC>/ directory
  score     score every finished fixture into predictions/scores_ledger.csv
  sheet     regenerate the paper money sheet for the newest predictions
  validate  run the data gate
  live      print the live ESPN scoreboard
  show      latest tournament table, upcoming match probs, ledger summary
  daily     update -> predict -> score -> sheet, stopping at first failure
  scout     LLM intelligence officer: web-search injury/lineup news for a team
  dashboard build dashboard/index.html from the latest artifacts and open it
  calibrate fit and report the live calibration on scored matches
  serve     run the local interactive dashboard server (http://127.0.0.1:8765)
  keys      report which optional API keys are configured, never the values
  sim       exploratory in-memory Monte Carlo, NOT the committed forecast

Optional API keys are bring your own. Core forecasting needs none. For the two
features that do, copy .env.example to .env and fill in the keys you want:
  GROQ_API_KEY        scout web search, free key at console.groq.com
  THE_ODDS_API_KEY    sheet market odds, free key at the-odds-api.com

Run via: uv run worldcup <command>
"""

import argparse
import subprocess
import sys

import polars as pl

from worldcup.config import KEY_HINTS, PREDICTIONS, PROJECT_ROOT, get_key


def _script(name: str, *args: str) -> int:
    return subprocess.call([sys.executable, str(PROJECT_ROOT / "scripts" / name), *args])


def _backtest_args(args) -> list[str]:
    if args.list is not None:
        return ["--list", args.list] if args.list else ["--list"]
    out = ["--tournament", args.tournament]
    if args.year:
        out += ["--year", *(str(y) for y in args.year)]
    return out


def cmd_update() -> int:
    from worldcup.ingest.live import refresh_martj42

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
    from worldcup.tournament.names import flagged, to_martj42

    for ev in events:
        c = ev["competitions"][0]
        t = {x["homeAway"]: (x["team"]["displayName"], x.get("score")) for x in c["competitors"]}
        st = ev["status"]
        home = flagged(to_martj42(t["home"][0]))
        away = flagged(to_martj42(t["away"][0]))
        print(
            f"{home} {t['home'][1]} - {t['away'][1]} {away}"
            f"  | {st['type']['description']} {st.get('displayClock', '')}"
        )
    return 0


def cmd_show() -> int:
    pred_metas = sorted(PREDICTIONS.glob("*/meta.json"))
    if not pred_metas:
        print("no predictions yet, run: uv run worldcup predict")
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
    from worldcup.intel.officer import scout

    out = scout(team)
    print(f"scouted {out['team']} at {out['retrieved_utc']} -> {out['saved_to']}")
    if not out["records"]:
        print("no availability information found")
    for r in out["records"]:
        print(f"  [{r.get('status', '?'):<9}] {r.get('player', '?')}: {r.get('detail', '')}")
    print("\n--- raw report (audit) ---")
    print(out["report"][:1500])
    return 0


def cmd_daily(sims: int) -> int:
    steps: list[tuple[str, object]] = [
        ("update", cmd_update),
        ("calibrate", lambda: _script("calibrate_live.py")),
        ("predict", lambda: _script("run_predictions.py", "--sims", str(sims))),
        ("score", lambda: _script("score_predictions.py")),
        ("sheet", lambda: _script("money_sheet.py")),
        ("charts", lambda: _script("build_charts.py")),
        ("dashboard", lambda: _script("build_dashboard.py")),
    ]
    for name, fn in steps:
        print(f"\n== {name} ==")
        rc = fn()
        if rc != 0:
            print(f"daily stopped: step '{name}' failed with exit {rc}")
            return rc
    print("\ndaily complete, remember to commit predictions/ for the timestamp")
    return 0


def cmd_keys() -> int:
    # Report presence only, never the value.
    print("optional API keys (core forecasting needs none):\n")
    for name, hint in KEY_HINTS.items():
        present = get_key(name) is not None
        if present:
            print(f"  {name:<20} present")
        else:
            print(f"  {name:<20} absent   get one at {hint}")
    print("\nto configure, copy .env.example to .env and fill in the keys you want")
    return 0


def cmd_sim(sims: int, seed: int) -> int:
    import json

    # seed passed through to the sim.
    proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "exploratory_sim.py"),
            str(sims),
            str(seed),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        return proc.returncode
    out = json.loads(proc.stdout)
    print("exploratory Monte Carlo, NOT the committed forecast")
    print(f"sims={out['sims']}  seed={out['seed']}  data cutoff={out['data_cutoff']}\n")
    from worldcup.tournament.names import flagged

    print(f"  {'champion %':>11}{'reach R32 %':>13}   team")
    for row in out["top"]:
        team = row.get("team", "?")
        champ = row.get("p_champion", 0.0)
        r32 = row.get("p_advance_r32", 0.0)
        print(f"  {champ * 100:>10.1f}%{r32 * 100:>12.1f}%   {flagged(team)}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="worldcup",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_setup = sub.add_parser("setup")
    p_setup.add_argument("tier", nargs="?", default=None,
                         help="core, statsbomb or transfermarkt; omit to list")
    p_setup.add_argument("--list", action="store_true")
    p_back = sub.add_parser("backtest")
    p_back.add_argument("--tournament", default="FIFA World Cup")
    p_back.add_argument("--year", type=int, nargs="+")
    p_back.add_argument("--list", nargs="?", const="", metavar="TEXT")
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
    sub.add_parser("calibrate")
    p_serve = sub.add_parser("serve")
    p_serve.add_argument("--port", type=int, default=8765)
    sub.add_parser("keys")
    p_sim = sub.add_parser("sim")
    p_sim.add_argument("--sims", type=int, default=5000)
    p_sim.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dispatch = {
        "setup": lambda: _script("setup_data.py", *([args.tier] if args.tier else [])),
        "backtest": lambda: _script("backtest.py", *_backtest_args(args)),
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
        "dashboard": lambda: (_script("build_charts.py") or _script("build_dashboard.py") or subprocess.call(["open", str(PROJECT_ROOT / "dashboard" / "index.html")])),
        "calibrate": lambda: _script("calibrate_live.py"),
        "serve": lambda: __import__("worldcup.server", fromlist=["main"]).main(args.port),
        "keys": lambda: cmd_keys(),
        "sim": lambda: cmd_sim(args.sims, args.seed),
    }
    from worldcup.oplog import log_event

    log_event("cli", f"{args.cmd} started")
    rc = dispatch[args.cmd]() or 0
    log_event("cli", f"{args.cmd} finished", exit_code=rc)
    sys.exit(rc)

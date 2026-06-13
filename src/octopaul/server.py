"""octopaul local server: the interactive dashboard backend.

Stdlib http.server bound to 127.0.0.1 only. Serves the dashboard page plus
JSON endpoints the page's vanilla JS calls:

  GET  /                   dashboard (rebuilt per request, dynamic panels on)
  GET  /api/live           ESPN scoreboard, live (cached 30s to be polite)
  GET  /api/odds           newest SAVED odds snapshot (no API spend)
  POST /api/odds/refresh   fetch a fresh snapshot — SPENDS 2 of 500 monthly credits
  GET  /api/players?q=     player stats rows (substring filter on player/team)
  POST /api/scout          {"team": ...} -> LLM officer report (20-40s, Groq)
  POST /api/simulate       {"sims": N} -> exploratory in-memory Monte Carlo;
                           NOT written to predictions/ — the committed record
                           comes only from `octopaul predict` / `daily`
  GET  /api/log?n=50       tail of the operations log

Every endpoint logs to the oplog, so the page's log panel shows the server's
own actions too.
"""

import importlib.util
import json
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import polars as pl

from octopaul.config import PROCESSED, PROJECT_ROOT
from octopaul.oplog import log_event, tail

_ESPN = "https://site.api.espn.com/apis/site/v2/sports/soccer/fifa.world/scoreboard"
_live_cache: dict = {"at": 0.0, "data": None}
_sim_lock = threading.Lock()


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def live_scoreboard() -> list[dict]:
    now = time.time()
    if _live_cache["data"] is not None and now - _live_cache["at"] < 30:
        return _live_cache["data"]
    with urllib.request.urlopen(_ESPN, timeout=20) as r:
        d = json.load(r)
    rows = []
    for ev in d.get("events", []):
        c = ev["competitions"][0]
        t = {x["homeAway"]: (x["team"]["displayName"], x.get("score")) for x in c["competitors"]}
        rows.append(
            {
                "home": t["home"][0], "home_score": t["home"][1],
                "away": t["away"][0], "away_score": t["away"][1],
                "status": ev["status"]["type"]["description"],
                "clock": ev["status"].get("displayClock", ""),
            }
        )
    _live_cache.update(at=now, data=rows)
    return rows


def latest_odds_summary() -> dict:
    import glob

    paths = sorted(glob.glob(str(PROCESSED / "odds" / "*_h2h.json")))
    if not paths:
        return {"snapshot": None, "games": []}
    path = Path(paths[-1])
    games = []
    for g in json.loads(path.read_text()):
        best: dict[str, float] = {}
        for bk in g.get("bookmakers", []):
            for mkt in bk.get("markets", []):
                for o in mkt.get("outcomes", []):
                    if o["price"] > best.get(o["name"], 0):
                        best[o["name"]] = o["price"]
        games.append(
            {
                "match": f'{g["home_team"]} v {g["away_team"]}',
                "commence": g["commence_time"],
                "best_prices": best,
                "n_bookmakers": len(g.get("bookmakers", [])),
            }
        )
    return {"snapshot": path.name, "games": games}


def players_table(query: str = "") -> list[dict]:
    path = PROCESSED / "players" / "player_stats.csv"
    if not path.exists():
        return []
    df = pl.read_csv(path).select(
        "team", "player", "pos", "age_at_kickoff", "market_value_eur",
        "minutes_1y", "goals_per90_1y", "assists_per90_1y", "injury_days_2y",
    )
    if query:
        q = query.lower()
        df = df.filter(
            pl.col("player").str.to_lowercase().str.contains(q, literal=True)
            | pl.col("team").str.to_lowercase().str.contains(q, literal=True)
        )
    return df.head(200).to_dicts()


def run_exploratory_sim(sims: int) -> dict:
    """Monte Carlo via a clean subprocess rooted at the repo. Deliberately NOT
    written to predictions/ — exploratory numbers and the committed record must
    never be confused. The subprocess (vs in-process import in a server thread)
    avoids any caller-directory / interpreter-state fragility."""
    import subprocess

    sims = max(500, min(int(sims), 50_000))
    with _sim_lock:  # one heavy fit at a time
        proc = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "scripts" / "exploratory_sim.py"), str(sims)],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=300,
        )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip().splitlines()[-1] if proc.stderr else "sim failed")
    return json.loads(proc.stdout)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # quiet the default stderr spam
        pass

    def _json(self, payload, code: int = 200) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _html(self, text: str) -> None:
        body = text.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        try:
            if url.path == "/":
                bd = _load_script("build_dashboard")
                self._html(bd.build(dynamic=True))
            elif url.path == "/api/live":
                rows = live_scoreboard()
                log_event("server", "live scoreboard served", matches=len(rows))
                self._json(rows)
            elif url.path == "/api/odds":
                self._json(latest_odds_summary())
            elif url.path == "/api/players":
                q = parse_qs(url.query).get("q", [""])[0]
                self._json(players_table(q))
            elif url.path == "/api/log":
                n = int(parse_qs(url.query).get("n", ["50"])[0])
                self._json(tail(min(n, 500)))
            else:
                self._json({"error": "not found"}, 404)
        except Exception as e:
            log_event("server", "GET error", path=url.path, error=str(e))
            self._json({"error": str(e)}, 500)

    def do_POST(self):
        url = urlparse(self.path)
        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length) or b"{}")
            if url.path == "/api/scout":
                team = payload.get("team", "").strip()
                if not team:
                    return self._json({"error": "team required"}, 400)
                log_event("intel", "scout requested", team=team)
                from octopaul.intel.officer import scout

                out = scout(team)
                log_event("intel", "scout complete", team=team, records=len(out["records"]))
                self._json(out)
            elif url.path == "/api/simulate":
                sims = payload.get("sims", 5000)
                log_event("simulate", "exploratory sim started", sims=sims)
                out = run_exploratory_sim(sims)
                log_event(
                    "simulate", "exploratory sim complete",
                    sims=out["sims"], seed=out["seed"], data_cutoff=out["data_cutoff"],
                )
                self._json(out)
            elif url.path == "/api/odds/refresh":
                log_event("odds", "snapshot refresh requested (2 credits)")
                from octopaul.eval.odds import fetch_h2h, fetch_outrights

                _, rem1 = fetch_h2h()
                _, rem2 = fetch_outrights()
                log_event("odds", "snapshot refreshed", requests_remaining=rem2 or rem1)
                self._json({"ok": True, "requests_remaining": rem2 or rem1})
            else:
                self._json({"error": "not found"}, 404)
        except Exception as e:
            log_event("server", "POST error", path=url.path, error=str(e))
            self._json({"error": str(e)}, 500)


def main(port: int = 8765) -> int:
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    log_event("server", "started", port=port)
    print(f"octopaul server: http://127.0.0.1:{port}  (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log_event("server", "stopped")
        print("\nstopped")
    return 0


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 8765))

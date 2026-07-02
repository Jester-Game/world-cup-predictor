"""Build dashboard/index.html, a single-file, dependency-free view of octopaul.

One dark panel: track record (model vs market), tournament forecast, upcoming
match probabilities, and model config. Reads only committed/derived artifacts.
"""

import datetime as dt
import glob
import json
import sys
from pathlib import Path

import polars as pl

from octopaul.config import PREDICTIONS, PROJECT_ROOT
from octopaul.tournament.names import flagged

OUT = PROJECT_ROOT / "dashboard" / "index.html"

CSS = """
:root {
  --bg: #101214; --panel: #16191c; --line: rgba(255,255,255,0.07);
  --text: #d7dadd; --dim: #8a9097; --accent: #4fa3ff; --warn: #e0a44c;
  --good: #5dbb7a; --bad: #c96f6f;
}
* { margin: 0; padding: 0; box-sizing: border-box; }
body {
  background: var(--bg); color: var(--text);
  font: 15px/1.55 -apple-system, "Segoe UI", system-ui, sans-serif;
  padding: 48px 24px 96px;
}
main { max-width: 880px; margin: 0 auto; }
h1 { font-size: 22px; font-weight: 600; letter-spacing: 0.01em; }
h2 {
  font-size: 12px; font-weight: 600; color: var(--dim);
  text-transform: uppercase; letter-spacing: 0.14em;
  margin: 44px 0 14px;
}
.meta { color: var(--dim); font-size: 13px; margin-top: 6px; }
.meta code { color: var(--text); font-family: ui-monospace, monospace; font-size: 12px; }
section { background: var(--panel); border-radius: 10px; padding: 18px 20px; }
table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
th {
  text-align: left; font-size: 11px; font-weight: 600; color: var(--dim);
  text-transform: uppercase; letter-spacing: 0.1em; padding: 6px 10px 8px;
}
td { padding: 7px 10px; border-top: 1px solid var(--line); font-size: 14px; }
td.num, th.num { text-align: right; font-family: ui-monospace, monospace; font-size: 13px; }
.bar { display: inline-block; height: 5px; border-radius: 3px; background: var(--accent);
       vertical-align: middle; margin-right: 8px; }
.lead { color: var(--good); } .trail { color: var(--bad); }
td.dim { color: var(--dim); }
.note { color: var(--dim); font-size: 13px; margin-top: 12px; }
.scoreline { color: var(--dim); font-size: 12px; font-family: ui-monospace, monospace; }
input, button {
  background: #1d2125; color: var(--text); border: 1px solid var(--line);
  border-radius: 6px; padding: 7px 10px; font: inherit; font-size: 13px;
}
button { cursor: pointer; } button:hover { border-color: var(--accent); }
button:disabled { opacity: 0.5; cursor: wait; }
.controls { display: flex; gap: 8px; margin-bottom: 12px; align-items: center; }
#log {
  font: 12px/1.7 ui-monospace, monospace; color: var(--dim);
  max-height: 320px; overflow-y: auto; white-space: pre-wrap;
}
#log .c { color: var(--accent); }
"""


def pct(x: float) -> str:
    return f"{x:.1%}"


def bar(p: float, scale: float = 120.0) -> str:
    return f'<span class="bar" style="width:{max(2, p * scale):.0f}px"></span>'


def _rows(cells: list[list[str]], classes: list[str]) -> str:
    out = []
    for row in cells:
        tds = "".join(
            f'<td class="{cls}">{val}</td>' for val, cls in zip(row, classes)
        )
        out.append(f"<tr>{tds}</tr>")
    return "\n".join(out)


def build(dynamic: bool = False) -> str:
    pred_dir = Path(sorted(glob.glob(str(PREDICTIONS / "*" / "meta.json")))[-1]).parent
    meta = json.loads((pred_dir / "meta.json").read_text())
    probs = pl.read_csv(pred_dir / "tournament_probs.csv")
    upcoming = pl.read_csv(pred_dir / "match_probs_upcoming.csv")

    # Track record
    ledger_html = "<p class='note'>No matches scored yet.</p>"
    ledger_path = PREDICTIONS / "scores_ledger.csv"
    if ledger_path.exists():
        led = pl.read_csv(ledger_path)
        if led.height:
            per_match = (
                led.sort("prediction_ts")
                .group_by(["date", "home", "away"], maintain_order=True)
                .first()
            )
            mb = per_match["brier"].mean()
            kb = per_match["market_brier"].drop_nulls().mean()
            lead_cls, verdict = (
                ("lead", "model leads") if mb < kb else ("trail", "market leads")
            )
            rows = _rows(
                [
                    [
                        r["date"], f"{flagged(r['home'])} v {flagged(r['away'])}", r["actual_score"],
                        f"{r['brier']:.3f}", f"{r['market_brier']:.3f}" if r["market_brier"] is not None else "",
                    ]
                    for r in per_match.iter_rows(named=True)
                ],
                ["", "", "num", "num", "num"],
            )
            ledger_html = f"""
<table>
<tr><th>Date</th><th>Match</th><th class="num">Score</th>
<th class="num">Model Brier</th><th class="num">Market Brier</th></tr>
{rows}
</table>
<p class="note">Mean Brier (first pre-kickoff forecast per match, lower is better):
model <strong>{mb:.4f}</strong> vs market <strong>{kb:.4f}</strong>,
<span class="{lead_cls}">{verdict}</span> after {per_match.height} match(es).</p>"""

    tour_rows = _rows(
        [
            [
                flagged(r["team"]),
                bar(r["p_champion"], 320) + pct(r["p_champion"]),
                pct(r["p_final"]), pct(r["p_sf"]), pct(r["p_advance_r32"]),
            ]
            for r in probs.head(14).iter_rows(named=True)
        ],
        ["", "num", "num", "num", "num"],
    )

    up_rows = _rows(
        [
            [
                str(r["date"]),
                f"{flagged(r['home'])} v {flagged(r['away'])}",
                bar(r["dc_p_home"]) + pct(r["dc_p_home"]),
                pct(r["dc_p_draw"]), pct(r["dc_p_away"]),
                f'<span class="scoreline">{r["top_scorelines"]}</span>',
            ]
            for r in upcoming.iter_rows(named=True)
        ],
        ["", "", "num", "num", "num", ""],
    )

    bracket_html = _bracket_section(pred_dir)

    built = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>octopaul</title><style>{CSS}</style></head>
<body><main>
<h1>octopaul</h1>
<p class="meta">World Cup 2026 forecasting system, forecast <code>{pred_dir.name}</code>,
data through <code>{meta["data_cutoff_date"]}</code>,
{meta["sims"]:,} simulations, git <code>{meta["git_head"][:10]}</code></p>

<h2>Track record, model vs market</h2>
<section>{ledger_html}</section>

<h2>Tournament forecast, top 14</h2>
<section><table>
<tr><th>Team</th><th class="num">Champion</th><th class="num">Final</th>
<th class="num">Semi</th><th class="num">Reach R32</th></tr>
{tour_rows}
</table></section>

<h2>Upcoming matches</h2>
<section><table>
<tr><th>Date</th><th>Match</th><th class="num">Home</th><th class="num">Draw</th>
<th class="num">Away</th><th>Most likely scores</th></tr>
{up_rows}
</table></section>

{bracket_html}

{_dynamic_panels() if dynamic else _static_note()}

<h2>Model</h2>
<section><p class="note">{meta["model"]}</p>
<p class="note">Knockout extra time and penalties use an Elo-weighted coin pending the
match engine. Player-level data is not wired into predictions (ablation found no
out-of-sample benefit). Forecasts are committed to git before kickoff; the commit
history is the audit trail. Dashboard built {built}.</p></section>
</main></body></html>
"""


def _bracket_section(pred_dir) -> str:
    path = pred_dir / "bracket.json"
    if not path.exists():
        return ""
    rounds: dict[str, list] = {}
    for slot in json.loads(path.read_text()):
        rounds.setdefault(slot["round"], []).append(slot)
    order = ["Round of 32", "Round of 16", "Quarter-final", "Semi-final", "Final"]
    blocks = []
    for rnd in order:
        slots = rounds.get(rnd, [])
        if not slots:
            continue
        rows = []
        for slot in slots:
            a = slot["side_a"][0] if slot["side_a"] else {"team": "?", "p": 0}
            b = slot["side_b"][0] if slot["side_b"] else {"team": "?", "p": 0}
            rows.append(
                f'<tr><td class="num">{slot["match"]}</td>'
                f'<td>{flagged(a["team"])} <span class="scoreline">{a["p"]:.0%}</span></td>'
                f'<td class="dim">v</td>'
                f'<td>{flagged(b["team"])} <span class="scoreline">{b["p"]:.0%}</span></td></tr>'
            )
        blocks.append(
            f'<h3 style="font-size:13px;color:var(--dim);margin:16px 0 6px">{rnd}</h3>'
            f'<table>{"".join(rows)}</table>'
        )
    return (
        '\n<h2>Projected bracket, most likely occupant of each slot</h2>\n<section>'
        + "".join(blocks)
        + '<p class="note">Each cell is the team that most often reaches that slot '
        "across all simulations, with its probability. This is NOT a single "
        "predicted bracket, the chance of any exact bracket is vanishingly small, "
        "and the two most-likely teams for a slot can be on the same side. Read it "
        "as: who is most likely to be here.</p></section>"
    )


def _static_note() -> str:
    return (
        '\n<h2>Interactive mode</h2>\n<section><p class="note">This is the static '
        "snapshot. Run <code>octopaul serve</code> for the live ESPN scoreboard, "
        "saved odds, player search, the LLM scout, exploratory simulations, and "
        "the operations log.</p></section>"
    )


def _dynamic_panels() -> str:
    # Dynamic content uses DOM methods (textContent), never innerHTML. No markup injection.
    return """
<h2>Live (ESPN, refreshes every 60s)</h2>
<section id="live"><p class="note">loading</p></section>

<h2>Odds (newest saved snapshot)</h2>
<section><div class="controls">
<button id="oddsbtn">Refresh snapshot from API (spends 2 of 500 monthly credits)</button>
<span id="oddsmeta" class="note"></span></div>
<div id="odds"></div></section>

<h2>Player stats</h2>
<section><div class="controls">
<input id="pq" placeholder="filter by player or team" size="32"></div>
<div id="players" style="max-height:340px;overflow-y:auto"></div></section>

<h2>Intelligence (LLM scout: web search, sourced, never a probability)</h2>
<section><div class="controls">
<input id="steam" placeholder="team, e.g. United States" size="28">
<button id="sbtn">Scout</button>
<span class="note">takes 20-40s; output is reported news, not ground truth</span></div>
<div id="sout"></div></section>

<h2>Exploratory simulation</h2>
<section><div class="controls">
<input id="nsims" value="5000" size="8"><button id="simbtn">Run Monte Carlo</button>
<span class="note">exploratory only, the committed record comes from octopaul predict</span></div>
<div id="simout"></div></section>

<h2>Operations log</h2>
<section><div id="log">loading</div></section>

<script>
"use strict";
const $ = id => document.getElementById(id);
const j = (url, opts) => fetch(url, opts).then(r => r.json());

function el(tag, text, cls) {
  const n = document.createElement(tag);
  if (text !== undefined && text !== null) n.textContent = String(text);
  if (cls) n.className = cls;
  return n;
}

function clearAndNote(node, msg) {
  node.replaceChildren(el("p", msg, "note"));
}

function renderTable(node, rows, cols) {
  if (!rows.length) return clearAndNote(node, "nothing to show");
  const table = el("table");
  const head = el("tr");
  cols.forEach(c => head.appendChild(el("th", c)));
  table.appendChild(head);
  rows.forEach(r => {
    const tr = el("tr");
    cols.forEach(c => tr.appendChild(el("td", r[c] ?? "")));
    table.appendChild(tr);
  });
  node.replaceChildren(table);
}

async function refreshLive() {
  try {
    const rows = await j("/api/live");
    renderTable($("live"), rows.map(r => ({
      match: r.home + " " + r.home_score + " - " + r.away_score + " " + r.away,
      status: r.status + " " + r.clock,
    })), ["match", "status"]);
  } catch (e) { clearAndNote($("live"), "live fetch failed: " + e); }
}

async function refreshOdds() {
  const d = await j("/api/odds");
  $("oddsmeta").textContent = d.snapshot ? "snapshot: " + d.snapshot : "no snapshot saved";
  renderTable($("odds"), d.games.slice(0, 20).map(g => ({
    match: g.match, commence: g.commence, books: g.n_bookmakers,
    best: Object.entries(g.best_prices).map(kv => kv[0] + " " + kv[1]).join("  "),
  })), ["match", "commence", "books", "best"]);
}

async function refreshPlayers() {
  const rows = await j("/api/players?q=" + encodeURIComponent($("pq").value));
  renderTable($("players"), rows, ["team", "player", "pos", "age_at_kickoff",
    "market_value_eur", "minutes_1y", "goals_per90_1y", "injury_days_2y"]);
}

async function refreshLog() {
  try {
    const rows = await j("/api/log?n=60");
    const box = el("div");
    rows.slice().reverse().forEach(e => {
      const line = el("div");
      line.appendChild(el("span", e.ts + " "));
      line.appendChild(el("span", e.component, "c"));
      const extra = Object.entries(e)
        .filter(kv => !["ts", "component", "message"].includes(kv[0]))
        .map(kv => kv[0] + "=" + kv[1]).join(" ");
      line.appendChild(el("span", " " + e.message + (extra ? "  " + extra : "")));
      box.appendChild(line);
    });
    $("log").replaceChildren(box);
  } catch (e) {}
}

$("pq").addEventListener("input", () => {
  clearTimeout(window._pt); window._pt = setTimeout(refreshPlayers, 250);
});

$("sbtn").addEventListener("click", async () => {
  $("sbtn").disabled = true;
  clearAndNote($("sout"), "scouting (compound web search + extraction)");
  try {
    const d = await j("/api/scout", {method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({team: $("steam").value})});
    if (d.error) throw d.error;
    renderTable($("sout"), d.records, ["player", "team", "status", "detail"]);
    if (d.unavailable) {
      $("sout").appendChild(el("p", d.report || "scouting unavailable", "note"));
    }
    $("sout").appendChild(el("p", "retrieved " + d.retrieved_utc +
      (d.saved_to ? ", raw report kept at " + d.saved_to : ""), "note"));
  } catch (e) { clearAndNote($("sout"), "scout failed: " + e); }
  $("sbtn").disabled = false;
});

$("simbtn").addEventListener("click", async () => {
  $("simbtn").disabled = true;
  clearAndNote($("simout"), "fitting models and simulating");
  try {
    const d = await j("/api/simulate", {method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({sims: parseInt($("nsims").value) || 5000})});
    if (d.error) throw d.error;
    renderTable($("simout"), d.top.map(r => ({
      team: r.team,
      champion: (r.p_champion * 100).toFixed(1) + "%",
      final: (r.p_final * 100).toFixed(1) + "%",
      reach_r32: (r.p_advance_r32 * 100).toFixed(1) + "%",
    })), ["team", "champion", "final", "reach_r32"]);
    $("simout").insertBefore(el("p", d.sims + " sims, seed " + d.seed +
      ", data through " + d.data_cutoff + ", exploratory, not committed", "note"),
      $("simout").firstChild);
  } catch (e) { clearAndNote($("simout"), "simulation failed: " + e); }
  $("simbtn").disabled = false;
});

$("oddsbtn").addEventListener("click", async () => {
  if (!confirm("Spend 2 of the 500 monthly Odds API credits on a fresh snapshot?")) return;
  $("oddsbtn").disabled = true;
  const d = await j("/api/odds/refresh", {method: "POST",
    headers: {"Content-Type": "application/json"}, body: "{}"});
  $("oddsbtn").disabled = false;
  if (d.error) { alert("refresh failed: " + d.error); return; }
  $("oddsmeta").textContent = "refreshed, " + d.requests_remaining + " credits remaining";
  refreshOdds();
});

refreshLive(); setInterval(refreshLive, 60000);
refreshOdds(); refreshPlayers();
refreshLog(); setInterval(refreshLog, 5000);
</script>"""


def main() -> int:
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(build())
    print(f"dashboard: {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

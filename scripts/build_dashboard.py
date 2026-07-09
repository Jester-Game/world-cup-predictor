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
main { max-width: 1080px; margin: 0 auto; }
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
.chip {
  display: inline-block; padding: 2px 9px; border-radius: 999px;
  font-size: 11px; font-weight: 600; letter-spacing: 0.03em; white-space: nowrap;
}
.chip.right { background: rgba(93,187,122,0.12); color: var(--good); }
.chip.wrong { background: rgba(201,111,111,0.12); color: var(--bad); }
.chip.pending { background: rgba(79,163,255,0.10); color: var(--accent); }
.chip.nf { background: rgba(255,255,255,0.05); color: var(--dim); }
tr.rnd td {
  border-top: none; padding: 22px 10px 6px; color: var(--dim);
  font-size: 11px; text-transform: uppercase; letter-spacing: 0.12em; font-weight: 600;
}
td.desc { color: var(--dim); font-size: 12.5px; line-height: 1.45; }
#allmatches tr:hover td { background: rgba(255,255,255,0.015); }
#allmatches tr.rnd:hover td { background: none; }
#allmatches td:nth-child(1), #allmatches td:nth-child(3),
#allmatches td:nth-child(4), #allmatches td:nth-child(5) { white-space: nowrap; }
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


def _round_of(date: dt.date) -> str:
    if date <= dt.date(2026, 6, 27):
        return "Group stage"
    if date <= dt.date(2026, 7, 3):
        return "Round of 32"
    if date <= dt.date(2026, 7, 8):
        return "Round of 16"
    if date <= dt.date(2026, 7, 12):
        return "Quarter-finals"
    if date <= dt.date(2026, 7, 16):
        return "Semi-finals"
    if date == dt.date(2026, 7, 18):
        return "Third place"
    return "Final"


def _forecast_row(ts: str, home: str, away: str, cache: dict):
    """The published probabilities row for one match from one forecast run."""
    if ts not in cache:
        path = PREDICTIONS / ts / "match_probs_upcoming.csv"
        cache[ts] = pl.read_csv(path).to_dicts() if path.exists() else []
    for r in cache[ts]:
        if {r["home"], r["away"]} == {home, away}:
            return r
    return None


def _lean(fx: dict, knockout: bool) -> tuple[str, float]:
    """(side we had likelier, its probability). Knockouts lean on advancing,
    group matches on the modal 90-minute outcome including the draw."""
    if knockout:
        pa = fx.get("p_adv_home")
        if pa is not None:
            return (fx["home"], pa) if pa >= 0.5 else (fx["away"], fx["p_adv_away"])
        if fx["dc_p_home"] >= fx["dc_p_away"]:
            return fx["home"], fx["dc_p_home"]
        return fx["away"], fx["dc_p_away"]
    triples = [
        (fx["home"], fx["dc_p_home"]),
        ("the draw", fx["dc_p_draw"]),
        (fx["away"], fx["dc_p_away"]),
    ]
    return max(triples, key=lambda t: t[1])


def _chances(fx: dict, knockout: bool) -> str:
    if knockout and fx.get("p_adv_home") is not None:
        return f'{fx["p_adv_home"]:.0%} / {fx["p_adv_away"]:.0%}'
    return f'{fx["dc_p_home"]:.0%} / {fx["dc_p_draw"]:.0%} / {fx["dc_p_away"]:.0%}'


def _market_clause(brier, market_brier) -> str:
    if market_brier is None:
        return ""
    if abs(brier - market_brier) < 0.005:
        return " Dead heat with the market."
    return " Beat the market here." if brier < market_brier else " The market read it better."


def _all_matches_section(pred_dir) -> str:
    """Every tournament match, played or not: the published call, the result,
    and an honest verdict. Reads martj42 for the full list, the ledger for
    scores, and each forecast run for the probabilities it published."""
    from octopaul.ingest import results as results_mod

    res = results_mod.load_results()
    wc = res.filter(
        (pl.col("tournament") == "FIFA World Cup") & (pl.col("date") >= pl.date(2026, 6, 11))
    )
    shootout_winner = {
        frozenset({r["home_team"], r["away_team"]}): r["winner"]
        for r in results_mod.load_shootouts()
        .filter(pl.col("date") >= pl.date(2026, 6, 11))
        .iter_rows(named=True)
    }

    led = pl.read_csv(PREDICTIONS / "scores_ledger.csv")
    first = (
        led.sort("prediction_ts").group_by(["date", "home", "away"], maintain_order=True).first()
    )
    # Keyed by unordered pair, matched within a day, the same tolerance the
    # scorer uses: martj42 sometimes corrects a match date after the fact.
    scored_by_pair: dict = {}
    for r in first.iter_rows(named=True):
        scored_by_pair.setdefault(frozenset({r["home"], r["away"]}), []).append(r)

    def scored_row(date: dt.date, home: str, away: str):
        for r in scored_by_pair.get(frozenset({home, away}), []):
            if abs((dt.date.fromisoformat(r["date"]) - date).days) <= 1:
                return r
        return None

    cache: dict = {}

    entries = []
    for m in wc.filter(pl.col("home_score").is_not_null()).iter_rows(named=True):
        date, home, away = m["date"], m["home_team"], m["away_team"]
        ko = date >= dt.date(2026, 6, 28)
        hg, ag = m["home_score"], m["away_score"]
        pens = ko and hg == ag
        advancer = (
            shootout_winner.get(frozenset({home, away}))
            if pens
            else (home if hg > ag else away)
        ) if ko else None
        score_html = f"{hg}-{ag}" + (", pens" if pens else "")

        row = scored_row(date, home, away)
        fx = _forecast_row(row["prediction_ts"], home, away, cache) if row else None
        if row is None or fx is None:
            entries.append(
                {
                    "date": date, "home": home, "away": away,
                    "chances": "", "call": "", "result": score_html,
                    "chip": '<span class="chip nf">no forecast</span>',
                    "desc": "Nothing was committed before kickoff, so this match was never scored.",
                }
            )
            continue

        # Orient the forecast row to martj42's home/away for display.
        flipped = fx["home"] != home
        disp = dict(fx)
        if flipped:
            disp["home"], disp["away"] = fx["away"], fx["home"]
            disp["dc_p_home"], disp["dc_p_away"] = fx["dc_p_away"], fx["dc_p_home"]
            if fx.get("p_adv_home") is not None:
                disp["p_adv_home"], disp["p_adv_away"] = fx["p_adv_away"], fx["p_adv_home"]

        side, p = _lean(disp, ko)
        if ko:
            hit = side == advancer
            pens_note = f"Level after 90, {advancer} took the shootout. " if pens else ""
            if hit:
                desc = f"{pens_note}Had {side} through at {p:.0%}."
            else:
                desc = f"{pens_note}Leaned {side} at {p:.0%}; {advancer} went through."
        else:
            outcome = {"H": home, "D": "the draw", "A": away}[row["outcome"]]
            hit = side == outcome
            if hit:
                desc = f"Called {side} at {p:.0%}."
            else:
                finish = f"{outcome} won" if outcome != "the draw" else "it ended level"
                desc = f"Leaned {side} at {p:.0%}; {finish} {hg}-{ag}."
        desc += _market_clause(row["brier"], row["market_brier"])
        desc += (
            f' <span class="scoreline">Brier {row["brier"]:.2f}'
            + (f' vs market {row["market_brier"]:.2f}' if row["market_brier"] is not None else "")
            + "</span>"
        )
        entries.append(
            {
                "date": date, "home": home, "away": away,
                "chances": _chances(disp, ko),
                "call": _likeliest(disp.get("top_scorelines", "")),
                "result": score_html,
                "chip": f'<span class="chip {"right" if hit else "wrong"}">{"right" if hit else "wrong"}</span>',
                "desc": desc,
            }
        )

    played_keys = {(e["date"], frozenset({e["home"], e["away"]})) for e in entries}
    for fx in pl.read_csv(pred_dir / "match_probs_upcoming.csv").iter_rows(named=True):
        date = dt.date.fromisoformat(str(fx["date"]))
        if (date, frozenset({fx["home"], fx["away"]})) in played_keys:
            continue
        ko = date >= dt.date(2026, 6, 28)
        side, p = _lean(fx, ko)
        goal = "to advance" if ko else "to win"
        entries.append(
            {
                "date": date, "home": fx["home"], "away": fx["away"],
                "chances": _chances(fx, ko),
                "call": _likeliest(fx["top_scorelines"]),
                "result": '<span class="scoreline">not played</span>',
                "chip": '<span class="chip pending">pending</span>',
                "desc": f"Plays {date:%b %d}. {side} {goal} at {p:.0%}.",
            }
        )

    entries.sort(key=lambda e: (e["date"], e["home"]))
    body = []
    current_round = None
    for e in entries:
        rnd = _round_of(e["date"])
        if rnd != current_round:
            current_round = rnd
            body.append(f'<tr class="rnd"><td colspan="7">{rnd}</td></tr>')
        body.append(
            f'<tr><td class="dim">{e["date"]:%m-%d}</td>'
            f'<td>{flagged(e["home"])} v {flagged(e["away"])}</td>'
            f'<td class="num">{e["chances"]}</td>'
            f'<td class="num">{e["call"]}</td>'
            f'<td class="num">{e["result"]}</td>'
            f'<td>{e["chip"]}</td>'
            f'<td class="desc">{e["desc"]}</td></tr>'
        )
    n_played = len(played_keys)
    return f"""
<h2>Every match, the call and the result</h2>
<section><table id="allmatches">
<tr><th>Date</th><th>Match</th><th class="num">Chances</th><th class="num">Call</th>
<th class="num">Result</th><th>Verdict</th><th>How it went</th></tr>
{"".join(body)}
</table>
<p class="note">All {len(entries)} matches so far, {n_played} played. Chances are the
probabilities published before kickoff: home / draw / away for group games, and the
advance split for knockouts, where a level 90 minutes goes to extra time and
penalties. The earliest knockout forecasts predate the advance format and show
home / draw / away. Call is the single most likely scoreline. Group verdicts compare the most
likely outcome with what happened; knockout verdicts compare the side we had likelier
to go through with who actually went through. Matches marked no forecast fell on days
nothing was committed pre-kickoff, and they are never scored or backfilled. Semi-final
and final rows appear once their matchups are set.</p></section>"""


def _likeliest(scorelines: str) -> str:
    return scorelines.split(":", 1)[0] if scorelines else ""


def build(dynamic: bool = False) -> str:
    pred_dir = Path(sorted(glob.glob(str(PREDICTIONS / "*" / "meta.json")))[-1]).parent
    meta = json.loads((pred_dir / "meta.json").read_text())
    probs = pl.read_csv(pred_dir / "tournament_probs.csv")
    upcoming = pl.read_csv(pred_dir / "match_probs_upcoming.csv")

    # Track record, summary only; the full per-match story lives in the
    # Every match section below.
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
            with_mkt = per_match.filter(pl.col("market_brier").is_not_null())
            mb = with_mkt["brier"].mean()
            kb = with_mkt["market_brier"].mean()
            wins = with_mkt.filter(pl.col("brier") < pl.col("market_brier")).height
            lead_cls, verdict = (
                ("lead", "the model leads") if mb < kb else ("trail", "the market leads")
            )
            ledger_html = f"""
<p class="note" style="margin-top:0">Counting each match once, on its first
pre-kickoff forecast, against matches with a market price. Lower Brier is better.</p>
<p style="margin-top:10px;font-size:15px">Model <strong>{mb:.4f}</strong> vs de-vigged
market <strong>{kb:.4f}</strong> over <strong>{with_mkt.height}</strong> matches,
model better in <strong>{wins}</strong> of them:
<span class="{lead_cls}">{verdict}</span>.</p>
<p class="note">{per_match.height} matches scored in total, the rest lacked a saved
market snapshot. The full match-by-match story is in the Every match table below.</p>"""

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
    all_matches_html = _all_matches_section(pred_dir)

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

{all_matches_html}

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

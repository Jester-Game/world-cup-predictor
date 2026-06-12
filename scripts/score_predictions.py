"""Brier ledger: score every stored forecast against final results, model vs market.

For each predictions/<ts>/match_probs_upcoming.csv, every fixture that now has
a final result in octopaul.ingest.live.current_played() gets one ledger row in
predictions/scores_ledger.csv with the model's (dc_p_home, dc_p_draw,
dc_p_away) scored by Brier / log loss / RPS, plus the market's de-vigged
probabilities for the same fixture scored identically (market_* columns), so
model-vs-market is one file.

Conventions, stated honestly:
- Idempotent: a (prediction_ts, date, home, away) key is never appended twice;
  re-runs only add fixtures that finished since the last run.
- Finals are matched on the unordered team pair within +/-1 day of the
  prediction's (martj42, venue-local) date, because ESPN-sourced finals carry
  UTC dates. Scores are re-aligned when the final's home/away orientation is
  flipped relative to the prediction row.
- Market probabilities come from the NEWEST saved h2h snapshot under
  data/processed/odds/ (no API requests are spent here): per bookmaker,
  (home, draw, away) prices are de-vigged proportionally, then the per-outcome
  median across bookmakers is renormalized to sum to 1. The snapshot may
  postdate the prediction, which flatters the market slightly; with one
  snapshot per day this is the honest best available.
- Market columns are null when no snapshot covers the fixture.
"""

import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

from octopaul.config import PREDICTIONS
from octopaul.eval.metrics import brier, devig_proportional, log_loss, rps
from octopaul.eval.odds import latest_snapshot
from octopaul.ingest import results as results_mod
from octopaul.ingest.live import _pair_within, current_played
from octopaul.tournament.names import to_martj42

LEDGER_PATH = PREDICTIONS / "scores_ledger.csv"
KEY = ("prediction_ts", "date", "home", "away")
LEDGER_SCHEMA = {
    "prediction_ts": pl.Utf8,
    "date": pl.Utf8,
    "home": pl.Utf8,
    "away": pl.Utf8,
    "actual_score": pl.Utf8,
    "outcome": pl.Utf8,
    "brier": pl.Float64,
    "log_loss": pl.Float64,
    "rps": pl.Float64,
    "market_brier": pl.Float64,
    "market_log_loss": pl.Float64,
    "market_rps": pl.Float64,
}


def final_for(
    played: pl.DataFrame, date: dt.date, home: str, away: str
) -> tuple[int, int] | None:
    """(home_goals, away_goals) aligned to (home, away), or None if not final."""
    hit = _pair_within(played, date, home, away)
    if hit.height == 0:
        return None
    row = hit.row(0, named=True)
    if row["home_team"] == home:
        return int(row["home_score"]), int(row["away_score"])
    return int(row["away_score"]), int(row["home_score"])


def market_probs(
    h2h_games: list[dict], date: dt.date, home: str, away: str
) -> tuple[float, float, float] | None:
    """Median de-vigged (p_home, p_draw, p_away) across bookmakers, or None.

    Matched on the unordered (martj42-mapped) team pair with commence_time
    within +/-1 day of the fixture's local date (UTC rollover)."""
    game = next(
        (
            g
            for g in h2h_games
            if {to_martj42(g["home_team"]), to_martj42(g["away_team"])} == {home, away}
            and abs((dt.date.fromisoformat(g["commence_time"][:10]) - date).days) <= 1
        ),
        None,
    )
    if game is None:
        return None
    mkt_home = game["home_team"]  # prices are keyed by the API's own names
    mkt_away = game["away_team"]
    if to_martj42(mkt_home) == away:  # API orientation flipped vs prediction
        mkt_home, mkt_away = mkt_away, mkt_home
    per_book: list[np.ndarray] = []
    for bk in game.get("bookmakers", []):
        for m in bk.get("markets", []):
            if m.get("key") != "h2h":
                continue
            prices = {o["name"]: o["price"] for o in m.get("outcomes", [])}
            if {mkt_home, "Draw", mkt_away} <= set(prices):
                per_book.append(
                    devig_proportional([prices[mkt_home], prices["Draw"], prices[mkt_away]])
                )
    if not per_book:
        return None
    med = np.median(np.vstack(per_book), axis=0)
    med = med / med.sum()  # medians need not sum to 1
    return float(med[0]), float(med[1]), float(med[2])


def _kickoff_lookup() -> dict[frozenset, str]:
    """(unordered martj42 team pair) -> kickoff_utc ISO string, from the schedule."""
    from octopaul.ingest.schedule import load_matches
    from octopaul.tournament.names import to_martj42

    out: dict[frozenset, str] = {}
    for m in load_matches().iter_rows(named=True):
        try:
            pair = frozenset({to_martj42(m["team1"]), to_martj42(m["team2"])})
        except Exception:
            continue  # knockout placeholders ('1E', 'W74') have no team names yet
        if m["kickoff_utc"]:
            out[pair] = m["kickoff_utc"]
    return out


def score_prediction_dir(
    pred_dir: Path, played: pl.DataFrame, h2h_games: list[dict],
    kickoffs: dict[frozenset, str] | None = None,
) -> list[dict]:
    """Ledger rows for every fixture in pred_dir that now has a final.

    Integrity guard: a forecast directory timestamped AT or AFTER a match's
    kickoff is never scored on that match — predictions made mid-match or
    post-hoc must not enter the ledger. Both timestamps are zero-padded UTC
    ISO strings ('2026-06-11T19:00Z'), so string comparison is correct.
    """
    if kickoffs is None:
        kickoffs = _kickoff_lookup()
    mp = pl.read_csv(pred_dir / "match_probs_upcoming.csv")
    rows = []
    for fx in mp.iter_rows(named=True):
        date = dt.date.fromisoformat(str(fx["date"]))
        ko = kickoffs.get(frozenset({fx["home"], fx["away"]}))
        if ko is not None and pred_dir.name >= ko:
            print(
                f"  integrity: skipping {fx['home']} v {fx['away']} for forecast "
                f"{pred_dir.name} (kickoff {ko} was not after the forecast)"
            )
            continue
        final = final_for(played, date, fx["home"], fx["away"])
        if final is None:
            continue
        hg, ag = final
        outcome_idx = 0 if hg > ag else (1 if hg == ag else 2)
        p = (fx["dc_p_home"], fx["dc_p_draw"], fx["dc_p_away"])
        mkt = market_probs(h2h_games, date, fx["home"], fx["away"])
        rows.append(
            {
                "prediction_ts": pred_dir.name,
                "date": str(date),
                "home": fx["home"],
                "away": fx["away"],
                "actual_score": f"{hg}-{ag}",
                "outcome": "HDA"[outcome_idx],
                "brier": round(brier(p, outcome_idx), 6),
                "log_loss": round(log_loss(p, outcome_idx), 6),
                "rps": round(rps(p, outcome_idx), 6),
                "market_brier": round(brier(mkt, outcome_idx), 6) if mkt else None,
                "market_log_loss": round(log_loss(mkt, outcome_idx), 6) if mkt else None,
                "market_rps": round(rps(mkt, outcome_idx), 6) if mkt else None,
            }
        )
    return rows


def load_ledger(path: Path) -> pl.DataFrame:
    if path.exists():
        return pl.read_csv(path, schema_overrides=LEDGER_SCHEMA)
    return pl.DataFrame(schema=LEDGER_SCHEMA)


def append_rows(ledger: pl.DataFrame, rows: list[dict]) -> tuple[pl.DataFrame, int]:
    """Ledger with rows whose (prediction_ts, date, home, away) key is new
    appended; never duplicates a key. Returns (ledger, n_appended)."""
    existing = {tuple(r[k] for k in KEY) for r in ledger.iter_rows(named=True)}
    fresh = [r for r in rows if tuple(r[k] for k in KEY) not in existing]
    if not fresh:
        return ledger, 0
    return pl.concat([ledger, pl.DataFrame(fresh, schema=LEDGER_SCHEMA)]), len(fresh)


def main() -> int:
    try:
        played = current_played()
    except Exception as exc:  # offline / ESPN hiccup: degrade to martj42 only
        print(f"WARNING: live merge failed ({exc}); scoring from martj42 alone")
        played = results_mod.played()

    h2h_path = latest_snapshot("h2h")
    h2h_games = json.loads(h2h_path.read_text()) if h2h_path else []
    kickoffs = _kickoff_lookup()
    if not h2h_games:
        print("WARNING: no h2h odds snapshot found; market columns will be null")

    ledger = load_ledger(LEDGER_PATH)
    n_new = 0
    for pred_csv in sorted(PREDICTIONS.glob("*/match_probs_upcoming.csv")):
        rows = score_prediction_dir(pred_csv.parent, played, h2h_games, kickoffs)
        ledger, n = append_rows(ledger, rows)
        n_new += n
    ledger = ledger.sort(["prediction_ts", "date", "home"])
    ledger.write_csv(LEDGER_PATH)

    print(f"\nappended {n_new} new row(s); ledger has {ledger.height} total")
    if ledger.height:
        with pl.Config(tbl_rows=-1, tbl_cols=-1, fmt_str_lengths=30, tbl_width_chars=150):
            print(ledger)
        print(
            f"\nmodel  mean brier {ledger['brier'].mean():.4f}  "
            f"log_loss {ledger['log_loss'].mean():.4f}  rps {ledger['rps'].mean():.4f}"
        )
        scored = ledger.filter(pl.col("market_brier").is_not_null())
        if scored.height:
            print(
                f"market mean brier {scored['market_brier'].mean():.4f}  "
                f"log_loss {scored['market_log_loss'].mean():.4f}  "
                f"rps {scored['market_rps'].mean():.4f}  (on {scored.height} with markets)"
            )
    else:
        print("no finished fixtures to score yet")
    print(f"ledger: {LEDGER_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

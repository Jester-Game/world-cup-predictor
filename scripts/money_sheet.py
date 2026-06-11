"""Paper-money sheet: model probabilities vs live market prices, with EV and Kelly stakes.

PAPER ANALYSIS ONLY. EV figures assume the model's probabilities are exactly
right — an assumption with zero scored matches behind it as of first run.
Positive EV here is a hypothesis to be tested by the Brier track record,
not a recommendation to wager money.

Reads the newest predictions/<ts>/ artifacts and the newest odds snapshots;
writes money_sheet.csv next to the predictions and prints both tables.

Fixture matching: unordered (martj42-mapped) team pair, with the snapshot's
UTC commence_time date allowed to sit +/-1 day from the prediction's
(martj42, venue-local) date — late kickoffs in the Americas roll to the next
UTC day. Each group-stage pair meets only once, so the tolerance cannot
cross-match fixtures.
"""

import datetime as dt
import glob
import json
import sys
from pathlib import Path

import polars as pl

from octopaul.config import PREDICTIONS, PROCESSED


def _to_martj42(name: str) -> str:
    try:
        from octopaul.tournament.names import to_martj42

        return to_martj42(name)
    except Exception:
        return name


def _best_prices(game: dict) -> dict[str, float]:
    best: dict[str, float] = {}
    for bk in game.get("bookmakers", []):
        for mkt in bk.get("markets", []):
            for o in mkt.get("outcomes", []):
                name = o["name"]
                if o["price"] > best.get(name, 0):
                    best[name] = o["price"]
    return best


def _row(label: str, p: float, price: float, stake: float = 25.0, bankroll: float = 1000.0) -> dict:
    b = price - 1.0
    edge = p * price - 1.0
    ev = edge * stake
    kelly = max(0.0, (b * p - (1 - p)) / b) if b > 0 else 0.0
    return {
        "bet": label,
        "model_p": round(p, 4),
        "best_price": price,
        "implied_p": round(1 / price, 4),
        "edge": round(edge, 4),
        "ev_per_$25": round(ev, 2),
        "qtr_kelly_$1k": round(bankroll * kelly / 4, 2),
    }


def main() -> int:
    pred_dir = Path(sorted(glob.glob(str(PREDICTIONS / "*" / "meta.json")))[-1]).parent
    mp = pl.read_csv(pred_dir / "match_probs_upcoming.csv")
    tp = pl.read_csv(pred_dir / "tournament_probs.csv")
    h2h = json.load(open(sorted(glob.glob(str(PROCESSED / "odds" / "*_h2h.json")))[-1]))
    outright = json.load(open(sorted(glob.glob(str(PROCESSED / "odds" / "*_outright.json")))[-1]))

    rows = []
    for fx in mp.iter_rows(named=True):
        fx_date = dt.date.fromisoformat(str(fx["date"]))
        game = next(
            (
                g
                for g in h2h
                if {_to_martj42(g["home_team"]), _to_martj42(g["away_team"])}
                == {fx["home"], fx["away"]}
                and abs((dt.date.fromisoformat(g["commence_time"][:10]) - fx_date).days) <= 1
            ),
            None,
        )
        if game is None:
            print(f"  (no market for {fx['home']} v {fx['away']} {fx['date']} — skipped)")
            continue
        best = {_to_martj42(k) if k != "Draw" else "Draw": v for k, v in _best_prices(game).items()}
        for label, team_key, p in (
            (f"{fx['home']} win", fx["home"], fx["dc_p_home"]),
            (f"{fx['home']}-{fx['away']} draw", "Draw", fx["dc_p_draw"]),
            (f"{fx['away']} win", fx["away"], fx["dc_p_away"]),
        ):
            if team_key in best:
                rows.append({"date": str(fx["date"]), **_row(label, p, best[team_key])})

    out_rows = []
    best_outright: dict[str, float] = {}
    for g in outright:
        for name, price in _best_prices(g).items():
            mname = _to_martj42(name)
            if price > best_outright.get(mname, 0):
                best_outright[mname] = price
    for r in tp.head(12).iter_rows(named=True):
        if r["team"] in best_outright:
            out_rows.append(
                {"date": "outright", **_row(f"{r['team']} champion", r["p_champion"], best_outright[r["team"]])}
            )

    sheet = pl.DataFrame(rows + out_rows)
    sheet.write_csv(pred_dir / "money_sheet.csv")

    with pl.Config(tbl_rows=-1, tbl_cols=-1, fmt_str_lengths=40, tbl_width_chars=140):
        print("\n=== MATCH MARKETS (next 72h) ===")
        print(pl.DataFrame(rows).sort("edge", descending=True))
        print("\n=== OUTRIGHT (championship) — model top 12 ===")
        print(pl.DataFrame(out_rows).sort("edge", descending=True))
    print(f"\nSheet written: {pred_dir / 'money_sheet.csv'}")
    print("PAPER ONLY: EV assumes model probabilities are correct (unvalidated, 0 scored matches).")
    return 0


if __name__ == "__main__":
    sys.exit(main())

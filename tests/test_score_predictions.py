"""scripts/score_predictions.py ledger mechanics — synthetic, no network/API.

Covers append_rows idempotency on the (prediction_ts, date, home, away) key,
the load/write round-trip, final_for orientation alignment, and market_probs
de-vigging from a synthetic h2h snapshot structure.
"""

import datetime as dt
import importlib.util
from pathlib import Path

import polars as pl

from octopaul.eval.metrics import devig_proportional


def _load_script():
    path = Path(__file__).parents[1] / "scripts" / "score_predictions.py"
    spec = importlib.util.spec_from_file_location("score_predictions", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SP = _load_script()

ROW = {
    "prediction_ts": "2026-06-11T07:55Z",
    "date": "2026-06-11",
    "home": "Mexico",
    "away": "South Africa",
    "actual_score": "2-0",
    "outcome": "H",
    "brier": 0.2,
    "log_loss": 0.5,
    "rps": 0.1,
    "market_brier": 0.25,
    "market_log_loss": 0.55,
    "market_rps": 0.12,
}


def test_append_rows_idempotent_on_key():
    ledger = pl.DataFrame(schema=SP.LEDGER_SCHEMA)
    ledger, n = SP.append_rows(ledger, [ROW])
    assert n == 1 and ledger.height == 1

    # exact re-run: nothing appended
    ledger, n = SP.append_rows(ledger, [ROW])
    assert n == 0 and ledger.height == 1

    # same key with different metric values: still a duplicate, first row wins
    ledger, n = SP.append_rows(ledger, [{**ROW, "brier": 9.9}])
    assert n == 0 and ledger.height == 1
    assert ledger["brier"].to_list() == [0.2]

    # a different key (other prediction_ts) appends
    ledger, n = SP.append_rows(ledger, [{**ROW, "prediction_ts": "2026-06-12T08:00Z"}])
    assert n == 1 and ledger.height == 2


def test_ledger_roundtrip_preserves_idempotency(tmp_path):
    path = tmp_path / "scores_ledger.csv"
    ledger, _ = SP.append_rows(SP.load_ledger(path), [ROW])
    ledger.write_csv(path)

    reloaded = SP.load_ledger(path)
    assert reloaded.height == 1
    again, n = SP.append_rows(reloaded, [ROW])
    assert n == 0 and again.height == 1


def test_ledger_roundtrip_with_null_market_columns(tmp_path):
    path = tmp_path / "scores_ledger.csv"
    row = {**ROW, "market_brier": None, "market_log_loss": None, "market_rps": None}
    ledger, _ = SP.append_rows(SP.load_ledger(path), [row])
    ledger.write_csv(path)
    reloaded = SP.load_ledger(path)
    assert reloaded["market_brier"].null_count() == 1
    _, n = SP.append_rows(reloaded, [row])
    assert n == 0


def test_final_for_orientation():
    played = pl.DataFrame(
        {
            "date": [dt.date(2026, 6, 11)],
            "home_team": ["Mexico"],
            "away_team": ["South Africa"],
            "home_score": [2],
            "away_score": [0],
        }
    )
    assert SP.final_for(played, dt.date(2026, 6, 11), "Mexico", "South Africa") == (2, 0)
    # flipped query orientation: scores re-aligned
    assert SP.final_for(played, dt.date(2026, 6, 11), "South Africa", "Mexico") == (0, 2)
    # ESPN UTC date one day later still matches
    assert SP.final_for(played, dt.date(2026, 6, 12), "Mexico", "South Africa") == (2, 0)
    # unknown pair -> None
    assert SP.final_for(played, dt.date(2026, 6, 11), "Brazil", "Morocco") is None


def _h2h_game(home: str, away: str, commence: str, books: list[tuple[float, float, float]]):
    return {
        "home_team": home,
        "away_team": away,
        "commence_time": commence,
        "bookmakers": [
            {
                "markets": [
                    {
                        "key": "h2h",
                        "outcomes": [
                            {"name": home, "price": h},
                            {"name": "Draw", "price": d},
                            {"name": away, "price": a},
                        ],
                    }
                ]
            }
            for h, d, a in books
        ],
    }


def test_market_probs_devig_and_orientation():
    games = [_h2h_game("USA", "Paraguay", "2026-06-13T01:00:00Z", [(2.0, 3.5, 4.0)])]
    # fixture is dated 06-12 venue-local; commence_time rolls to 06-13 UTC
    p = SP.market_probs(games, dt.date(2026, 6, 12), "United States", "Paraguay")
    expected = devig_proportional([2.0, 3.5, 4.0])
    assert p is not None
    assert all(abs(a - b) < 1e-12 for a, b in zip(p, expected))

    # prediction orientation flipped vs the API: probabilities follow the swap
    q = SP.market_probs(games, dt.date(2026, 6, 12), "Paraguay", "United States")
    assert all(abs(a - b) < 1e-12 for a, b in zip(q, expected[::-1]))

    # no snapshot coverage -> None
    assert SP.market_probs(games, dt.date(2026, 6, 12), "Haiti", "Scotland") is None
    # date too far off -> None
    assert SP.market_probs(games, dt.date(2026, 6, 20), "United States", "Paraguay") is None


def test_market_probs_median_across_books_renormalized():
    games = [
        _h2h_game(
            "Mexico", "South Africa", "2026-06-11T19:00:00Z",
            [(1.4, 4.6, 9.0), (1.5, 4.4, 8.0), (1.45, 4.5, 8.5)],
        )
    ]
    p = SP.market_probs(games, dt.date(2026, 6, 11), "Mexico", "South Africa")
    assert p is not None
    assert abs(sum(p) - 1.0) < 1e-12
    assert p[0] > p[1] > p[2]  # heavy favourite ordering preserved

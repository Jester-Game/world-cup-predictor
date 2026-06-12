"""The ledger integrity guard: forecasts timestamped at/after kickoff never score."""

import datetime as dt
import importlib.util
from pathlib import Path

import polars as pl

_spec = importlib.util.spec_from_file_location(
    "score_predictions", Path(__file__).parents[1] / "scripts" / "score_predictions.py"
)
sp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sp)

_PLAYED = pl.DataFrame(
    [{
        "date": dt.date(2026, 6, 12), "home_team": "Canada",
        "away_team": "Bosnia and Herzegovina", "home_score": 0, "away_score": 1,
        "tournament": "FIFA World Cup", "city": "Toronto", "country": "Canada",
        "neutral": False,
    }]
)

_KICKOFFS = {frozenset({"Canada", "Bosnia and Herzegovina"}): "2026-06-12T19:00Z"}


def _pred_dir(tmp_path: Path, name: str) -> Path:
    d = tmp_path / name
    d.mkdir()
    pl.DataFrame(
        [{
            "date": "2026-06-12", "home": "Canada", "away": "Bosnia and Herzegovina",
            "dc_p_home": 0.6, "dc_p_draw": 0.26, "dc_p_away": 0.14,
        }]
    ).write_csv(d / "match_probs_upcoming.csv")
    return d


def test_pre_kickoff_forecast_scores(tmp_path):
    d = _pred_dir(tmp_path, "2026-06-12T03:57Z")
    rows = sp.score_prediction_dir(d, _PLAYED, [], _KICKOFFS)
    assert len(rows) == 1 and rows[0]["outcome"] == "A"


def test_mid_match_forecast_never_scores(tmp_path):
    d = _pred_dir(tmp_path, "2026-06-12T19:35Z")
    assert sp.score_prediction_dir(d, _PLAYED, [], _KICKOFFS) == []


def test_exact_kickoff_forecast_never_scores(tmp_path):
    d = _pred_dir(tmp_path, "2026-06-12T19:00Z")
    assert sp.score_prediction_dir(d, _PLAYED, [], _KICKOFFS) == []

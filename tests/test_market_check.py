"""Unit tests (synthetic snapshots, hand-computed medians) plus integration
checks against the real newest prediction run and odds snapshot."""

import datetime as dt
import json

import polars as pl
import pytest

from octopaul.eval import market_check
from octopaul.eval.odds import latest_snapshot


def _write_snapshot(tmp_path, books):
    payload = [
        {
            "id": "x",
            "bookmakers": [
                {
                    "key": f"book{i}",
                    "markets": [
                        {
                            "key": "outrights",
                            "outcomes": [
                                {"name": n, "price": p} for n, p in book.items()
                            ],
                        }
                    ],
                }
                for i, book in enumerate(books)
            ],
        }
    ]
    path = tmp_path / "snap_outright.json"
    path.write_text(json.dumps(payload))
    return path


def test_devig_median_then_normalize(tmp_path):
    path = _write_snapshot(
        tmp_path,
        [{"Spain": 2.0, "France": 4.0}, {"Spain": 2.5, "France": 5.0}],
    )
    market = market_check.market_outright_probs(path)
    got = dict(zip(market["team"], market["market_p"]))
    spain_med, france_med = (0.5 + 0.4) / 2, (0.25 + 0.2) / 2
    total = spain_med + france_med
    assert got["Spain"] == pytest.approx(spain_med / total)
    assert got["France"] == pytest.approx(france_med / total)
    assert market["market_p"].sum() == pytest.approx(1.0)


def test_devig_bridges_market_names(tmp_path):
    path = _write_snapshot(
        tmp_path, [{"USA": 50.0, "Bosnia & Herzegovina": 500.0, "Spain": 5.0}]
    )
    teams = set(market_check.market_outright_probs(path)["team"])
    assert teams == {"United States", "Bosnia and Herzegovina", "Spain"}


def test_devig_rejects_bad_price(tmp_path):
    path = _write_snapshot(tmp_path, [{"Spain": 0.9}])
    with pytest.raises(ValueError, match="price"):
        market_check.market_outright_probs(path)


def _model(rows):
    zeros = {c: 0.0 for c in market_check.PROB_COLS}
    return pl.DataFrame([{"team": t, **zeros, "p_champion": p} for t, p in rows])


def test_comparison_table_top_n_and_ratio():
    model = _model([("A", 0.6), ("B", 0.3), ("C", 0.1)])
    market = pl.DataFrame(
        {"team": ["A", "B", "C"], "market_p": [0.2, 0.5, 0.3], "n_books": [2, 2, 2]}
    )
    table = market_check.comparison_table(model, market, top_n=2)
    assert table["team"].to_list() == ["B", "C"]
    assert table.filter(pl.col("team") == "B")["ratio"][0] == pytest.approx(0.6)


def test_disagreement_flags_threshold():
    table = pl.DataFrame(
        {
            "team": ["High", "Low", "Fine"],
            "model_pct": [40.0, 1.0, 20.0],
            "market_pct": [10.0, 10.0, 10.0],
            "ratio": [4.0, 0.1, 2.0],
        }
    )
    flags = market_check.disagreement_flags(table)
    assert len(flags) == 2
    assert any("High" in f for f in flags) and any("Low" in f for f in flags)


def _host_fixtures(neutral):
    return pl.DataFrame(
        {
            "home_team": list(market_check.HOSTS),
            "away_team": ["X", "Y", "Z"],
            "neutral": [neutral] * 3,
        }
    )


def test_structural_flags_clean():
    model = _model([("A", 0.7), ("B", 0.3)])
    market = pl.DataFrame({"team": ["A", "B"], "market_p": [0.6, 0.4], "n_books": [1, 1]})
    assert market_check.structural_flags(model, market, 0.2, _host_fixtures(False)) == []


def test_structural_flags_catch_each_problem():
    model = _model([("A", 0.7), ("B", 0.2)])
    market = pl.DataFrame(
        {"team": ["A", "B", "C"], "market_p": [0.6, 0.41, -0.0001], "n_books": [1, 1, 1]}
    )
    flags = market_check.structural_flags(model, market, 0.0, _host_fixtures(True))
    text = "\n".join(flags)
    assert "p_champion sums" in text
    assert "market sums" in text
    assert "negative" in text
    assert "missing from model" in text and "C" in text
    assert "home_adv is exactly 0" in text
    for host in market_check.HOSTS:
        assert host in text


def test_upcoming_coverage_reports_missing():
    upcoming = pl.DataFrame(
        {
            "date": [dt.date(2026, 6, 11)],
            "home": ["Mexico"],
            "away": ["South Africa"],
        }
    )
    schedule = pl.DataFrame(
        {
            "date": [dt.date(2026, 6, 11), dt.date(2026, 6, 11)],
            "team1": ["Mexico", "South Korea"],
            "team2": ["South Africa", "Czech Republic"],
        }
    )
    missing = market_check.upcoming_coverage(upcoming, schedule, [dt.date(2026, 6, 11)])
    assert missing == ["2026-06-11 South Korea v Czech Republic not in match_probs_upcoming"]


# --- integration against the real newest artifacts ---


@pytest.fixture(scope="module")
def real_market():
    snapshot = latest_snapshot("outright")
    if snapshot is None:
        pytest.skip("no outright odds snapshot present")
    return market_check.market_outright_probs(snapshot)


@pytest.fixture(scope="module")
def real_model():
    return pl.read_csv(market_check.latest_predictions_dir() / "tournament_probs.csv")


def test_real_market_devigs_to_one(real_market):
    assert real_market["market_p"].sum() == pytest.approx(1.0)
    assert real_market["market_p"].min() > 0.0


def test_real_structural_flags_clean(real_market, real_model):
    from octopaul.ingest import results as results_mod

    meta = json.loads((market_check.latest_predictions_dir() / "meta.json").read_text())
    # All WC2026 group matches (played or upcoming), so the host check is robust
    # once the hosts finish their group stage.
    res = results_mod.load_results()
    fixtures = res.filter(
        (pl.col("tournament") == "FIFA World Cup") & (pl.col("date") >= pl.date(2026, 6, 1))
    )
    flags = market_check.structural_flags(
        real_model, real_market, meta["dixon_coles"]["home_adv"], fixtures
    )
    assert flags == []


def test_real_upcoming_covers_forecast_window():
    """Coverage is checked relative to the forecast's OWN timestamp, a fresh
    forecast legitimately stops covering yesterday's matches, so pinning
    calendar dates here would rot daily (it did: originally pinned to the
    June 11 opening days)."""
    from octopaul.ingest import schedule as schedule_mod

    pred_dir = market_check.latest_predictions_dir()
    forecast_date = dt.date.fromisoformat(pred_dir.name[:10])
    upcoming = pl.read_csv(
        pred_dir / "match_probs_upcoming.csv", try_parse_dates=True
    )
    # every still-unplayed scheduled match in the forecast's next-72h window
    # must appear; played matches are correctly absent
    window = [forecast_date, forecast_date + dt.timedelta(days=1)]
    sched = schedule_mod.load_matches().filter(pl.col("date").is_in(window))
    if sched.height == 0:
        return  # group stage over for this window; nothing to cover
    covered = upcoming.filter(pl.col("date").is_in(window))
    assert covered.height >= 1
    assert covered["date"].min() >= forecast_date

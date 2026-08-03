"""World Football Elo: formula units, a hand-computed sequence, full-history smoke."""

import datetime
import time

import polars as pl
import pytest

from worldcup.models.elo import compute_elo, expected_score, goal_multiplier, k_factor


def test_expected_score_symmetry_neutral():
    assert expected_score(1500, 1500, neutral=True) == pytest.approx(0.5)
    assert expected_score(1600, 1400, neutral=True) + expected_score(
        1400, 1600, neutral=True
    ) == pytest.approx(1.0)


def test_expected_score_home_advantage_shift():
    neutral = expected_score(1500, 1500, neutral=False)
    assert neutral == pytest.approx(1.0 / (1.0 + 10.0 ** (-100.0 / 400.0)))
    assert expected_score(1500, 1600, neutral=False) == pytest.approx(
        expected_score(1550, 1550, neutral=True)
    )
    assert expected_score(1500, 1500, neutral=False) > expected_score(1500, 1500, neutral=True)


def test_k_factor_mapping():
    assert k_factor("FIFA World Cup") == 60
    assert k_factor("UEFA Euro") == 50
    assert k_factor("Copa América") == 50
    assert k_factor("AFC Asian Cup") == 50
    assert k_factor("African Cup of Nations") == 50
    assert k_factor("Gold Cup") == 50
    assert k_factor("CONCACAF Championship") == 50
    assert k_factor("Oceania Nations Cup") == 50
    assert k_factor("FIFA World Cup qualification") == 40
    assert k_factor("UEFA Euro qualification") == 40
    assert k_factor("African Cup of Nations qualification") == 40
    assert k_factor("Gold Cup qualification") == 40
    assert k_factor("UEFA Nations League") == 40
    assert k_factor("Friendly") == 20
    assert k_factor("CECAFA Cup") == 30
    assert k_factor("CONCACAF Nations League") == 30
    assert k_factor("Confederations Cup") == 30


def test_goal_multiplier_mapping():
    assert goal_multiplier(0) == 1.0
    assert goal_multiplier(1) == 1.0
    assert goal_multiplier(-1) == 1.0
    assert goal_multiplier(2) == 1.5
    assert goal_multiplier(-2) == 1.5
    assert goal_multiplier(3) == pytest.approx(14.0 / 8.0)
    assert goal_multiplier(5) == pytest.approx(16.0 / 8.0)
    assert goal_multiplier(-7) == pytest.approx(18.0 / 8.0)


def _toy_results() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "date": [datetime.date(2020, 1, 1), datetime.date(2020, 1, 2)],
            "home_team": ["A", "B"],
            "away_team": ["B", "A"],
            "home_score": [2, 1],
            "away_score": [0, 1],
            "tournament": ["Friendly", "FIFA World Cup"],
            "city": ["x", "y"],
            "country": ["x", "y"],
            "neutral": [False, True],
        }
    )


def test_two_match_hand_computed_sequence():
    # Match 1: A beats B 2-0 at home, Friendly. K=20, G=1.5,
    # We = 1/(1+10**(-100/400)) = 0.6400649998..., delta = 30*(1-We) = 10.79805...
    # Match 2: B draws A 1-1, World Cup, neutral. K=60, G=1,
    # We(B) = 0.4689606789..., delta = 60*(0.5-We) = 1.86236...
    table = compute_elo(_toy_results())
    elo = dict(zip(table["team"], table["elo"]))
    assert elo["A"] == pytest.approx(1508.9356907401823)
    assert elo["B"] == pytest.approx(1491.0643092598177)
    assert table["elo"].sum() == pytest.approx(3000.0)
    assert table["team"].to_list() == ["A", "B"]

    counts = dict(zip(table["team"], table["matches_played"]))
    assert counts == {"A": 2, "B": 2}
    last = dict(zip(table["team"], table["last_match"]))
    assert last["A"] == last["B"] == datetime.date(2020, 1, 2)

    after_one = compute_elo(_toy_results(), through=datetime.date(2020, 1, 1))
    one = dict(zip(after_one["team"], after_one["elo"]))
    assert one["A"] == pytest.approx(1510.7980500059134)
    assert one["B"] == pytest.approx(1489.2019499940866)


def test_full_history_smoke_top10_and_runtime():
    start = time.perf_counter()
    table = compute_elo()
    elapsed = time.perf_counter() - start
    assert elapsed < 60.0

    assert table.columns == ["team", "elo", "matches_played", "last_match"]
    assert table["elo"].is_sorted(descending=True)

    top10 = set(table["team"].head(10).to_list())
    expected = {
        "Argentina",
        "Spain",
        "France",
        "England",
        "Brazil",
        "Portugal",
        "Netherlands",
        "Germany",
    }
    assert len(top10 & expected) >= 5, f"top 10 was {sorted(top10)}"

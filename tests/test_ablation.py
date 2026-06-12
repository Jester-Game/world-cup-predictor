"""Ablation harness + Elo outcome head: synthetic fits, hand-computed scores,
and the no-leakage tripwire. No real data, no network."""

import datetime as dt

import numpy as np
import polars as pl
import pytest

from octopaul.eval.ablation import (
    assert_no_leakage,
    score_models,
    summarize,
    uniform_probs,
)
from octopaul.models.elo import INITIAL_RATING
from octopaul.models.elo_outcome import fit_elo_outcome


# ---------------------------------------------------------------------------
# Synthetic match history for the Elo outcome head: four teams of graded true
# skill playing a seeded round-robin where the outcome is SAMPLED from skill-
# dependent probabilities. Noise matters: a deterministic pecking order is
# quasi-separable in the Elo-difference feature, the MLE slope diverges, and
# the softmax saturates. Sampled upsets keep the fitted slope finite and the
# probabilities strictly monotone, like real football data.
# ---------------------------------------------------------------------------


def _synthetic_results(n_rounds: int = 30, seed: int = 7) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    skill = {"Alpha": 1.2, "Beta": 0.4, "Gamma": -0.4, "Delta": -1.2}
    teams = list(skill)
    rows = []
    day = dt.date(2001, 1, 1)
    step = dt.timedelta(days=7)
    for _ in range(n_rounds):
        for i, home in enumerate(teams):
            for away in teams[i + 1 :]:
                d = skill[home] - skill[away] + 0.3  # mild home edge
                e = np.exp([d, 0.0, -d])
                p_home, p_draw, p_away = e / e.sum()
                outcome = rng.choice(3, p=[p_home, p_draw, p_away])
                hs, as_ = [(2, 0), (1, 1), (0, 2)][outcome]
                rows.append(
                    {
                        "date": day,
                        "home_team": home,
                        "away_team": away,
                        "home_score": hs,
                        "away_score": as_,
                        "tournament": "Friendly",
                        "city": "Testville",
                        "country": "Testland",
                        "neutral": False,
                    }
                )
                day += step
    return pl.DataFrame(rows)


@pytest.fixture(scope="module")
def elo_outcome_model():
    return fit_elo_outcome(_synthetic_results())


def test_elo_outcome_probs_sum_to_one(elo_outcome_model):
    for diff in (-800.0, -200.0, 0.0, 200.0, 800.0):
        for neutral in (True, False):
            p = elo_outcome_model.probs(
                INITIAL_RATING + diff, INITIAL_RATING, neutral
            )
            assert all(0.0 < pi < 1.0 for pi in p)
            assert sum(p) == pytest.approx(1.0, abs=1e-9)


def test_elo_outcome_monotone_in_elo_diff(elo_outcome_model):
    grid = np.linspace(-1000.0, 1000.0, 41)
    p = np.array(
        [elo_outcome_model.probs(INITIAL_RATING + d, INITIAL_RATING, True) for d in grid]
    )
    assert np.all(np.diff(p[:, 0]) > 0), "P(home win) must rise with elo_diff"
    assert np.all(np.diff(p[:, 2]) < 0), "P(away win) must fall with elo_diff"


def test_elo_outcome_home_advantage_shifts_probs(elo_outcome_model):
    neutral = elo_outcome_model.probs(INITIAL_RATING, INITIAL_RATING, True)
    at_home = elo_outcome_model.probs(INITIAL_RATING, INITIAL_RATING, False)
    assert at_home[0] > neutral[0]
    assert at_home[2] < neutral[2]


def test_elo_outcome_rejects_degenerate_training_window():
    # Every match a home win -> only one outcome class -> must refuse to fit.
    df = _synthetic_results().with_columns(
        pl.lit(2, dtype=pl.Int64).alias("home_score"),
        pl.lit(0, dtype=pl.Int64).alias("away_score"),
    )
    with pytest.raises(ValueError, match="outcome classes"):
        fit_elo_outcome(df)


# ---------------------------------------------------------------------------
# score_models vs hand-computed metrics
# ---------------------------------------------------------------------------


def _matches() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "date": [dt.date(2022, 11, 21), dt.date(2022, 11, 22)],
            "home_team": ["A", "B"],
            "away_team": ["B", "C"],
            "neutral": [True, False],
            "outcome_idx": [0, 1],  # home win, then draw
        }
    )


def _const_probs(home: str, away: str, neutral: bool) -> tuple[float, float, float]:
    return (0.5, 0.3, 0.2)


def test_score_models_brier_matches_hand_computation():
    per_match, summary = score_models(_matches(), {"const": _const_probs})

    const = per_match.filter(pl.col("model") == "const").sort("date")
    # match 1, outcome home: (0.5-1)^2 + 0.3^2 + 0.2^2 = 0.38
    assert const["brier"][0] == pytest.approx(0.38)
    # match 2, outcome draw: 0.5^2 + (0.3-1)^2 + 0.2^2 = 0.78
    assert const["brier"][1] == pytest.approx(0.78)
    assert const["log_loss"][0] == pytest.approx(-np.log(0.5))
    assert const["log_loss"][1] == pytest.approx(-np.log(0.3))
    # RPS match 1: ((0.5-1)^2 + (0.8-1)^2) / 2 = 0.145
    assert const["rps"][0] == pytest.approx(0.145)

    row = summary.filter(pl.col("model") == "const")
    assert row["n"][0] == 2
    assert row["brier"][0] == pytest.approx((0.38 + 0.78) / 2)


def test_score_models_always_includes_uniform_reference():
    per_match, summary = score_models(_matches(), {"const": _const_probs})
    assert set(summary["model"]) == {"uniform", "const"}
    u = per_match.filter(pl.col("model") == "uniform")
    assert u["p_home"].to_list() == pytest.approx([1 / 3, 1 / 3])
    # uniform brier is the same whatever the outcome: (2/3)^2 + 2*(1/3)^2
    assert u["brier"].to_list() == pytest.approx([2 / 3] * 2)


def test_score_models_rejects_non_normalized_probs():
    with pytest.raises(ValueError, match="summing to"):
        score_models(_matches(), {"bad": lambda h, a, n: (0.5, 0.5, 0.5)})


def test_score_models_rejects_missing_columns_and_bad_outcomes():
    with pytest.raises(ValueError, match="missing required columns"):
        score_models(_matches().drop("outcome_idx"), {})
    with pytest.raises(ValueError, match="outcome_idx"):
        score_models(_matches().with_columns(pl.lit(3).alias("outcome_idx")), {})


def test_summarize_on_filtered_subset():
    per_match, _ = score_models(_matches(), {"const": _const_probs})
    sub = summarize(per_match.filter(pl.col("date") == dt.date(2022, 11, 21)))
    assert sub.filter(pl.col("model") == "const")["brier"][0] == pytest.approx(0.38)


def test_uniform_probs_is_a_third_each():
    assert uniform_probs("X", "Y", True) == pytest.approx((1 / 3, 1 / 3, 1 / 3))


# ---------------------------------------------------------------------------
# no-leakage tripwire
# ---------------------------------------------------------------------------


def test_assert_no_leakage_fires_on_poisoned_frame():
    cutoff = dt.date(2022, 11, 19)
    poisoned = pl.DataFrame(
        {"date": [dt.date(2022, 11, 1), dt.date(2022, 11, 20), dt.date(2022, 12, 18)]}
    )
    with pytest.raises(AssertionError, match="leakage: 2 training row"):
        assert_no_leakage(poisoned, cutoff)


def test_assert_no_leakage_passes_clean_frame():
    cutoff = dt.date(2022, 11, 19)
    clean = pl.DataFrame({"date": [dt.date(2000, 1, 1), dt.date(2022, 11, 19)]})
    assert_no_leakage(clean, cutoff)  # cutoff day itself is allowed

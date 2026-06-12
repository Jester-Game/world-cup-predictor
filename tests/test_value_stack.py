"""Value stack + squad value feature: normalization, reduction to
Dixon-Coles, degenerate-safe fallback, parameter recovery on synthetic data,
and the no-leakage guard on the valuation as-of lookup. No real data."""

import datetime as dt

import numpy as np
import polars as pl
import pytest

from octopaul.models.value_stack import (
    MIN_TRAIN,
    ValueStack,
    fit_value_stack,
    squad_log_values,
)

# ---------------------------------------------------------------------------
# stack head
# ---------------------------------------------------------------------------


def _random_inputs(n: int = 200, seed: int = 11):
    rng = np.random.default_rng(seed)
    raw = rng.dirichlet(np.ones(3) * 2.0, size=n)
    d = rng.normal(0.0, 1.5, size=n)
    return raw, d


def test_stack_probs_sum_to_one_and_are_positive():
    probs, diffs = _random_inputs()
    stack = ValueStack(
        dc_weight=0.7, value_coef=0.4, draw_intercept=-0.2, n_train=999
    )
    for p, d in zip(probs, diffs):
        out = stack.predict(tuple(p), d)
        assert sum(out) == pytest.approx(1.0, abs=1e-9)
        assert all(0.0 < q < 1.0 for q in out)


def test_identity_coefficients_reproduce_dc_exactly():
    probs, _ = _random_inputs()
    stack = ValueStack(dc_weight=1.0, value_coef=0.0, draw_intercept=0.0, n_train=0)
    for p in probs:
        out = stack.predict(tuple(p), 3.7)  # value diff must be inert at b=0
        assert out == pytest.approx(tuple(p), abs=1e-12)


def test_zero_value_coefficient_preserves_dc_ranking():
    probs, _ = _random_inputs()
    stack = ValueStack(dc_weight=0.55, value_coef=0.0, draw_intercept=0.0, n_train=0)
    for p in probs:
        out = stack.predict(tuple(p), -2.0)
        assert np.argsort(out).tolist() == np.argsort(p).tolist()


def test_fit_falls_back_to_identity_on_tiny_or_degenerate_input():
    probs, diffs = _random_inputs(n=MIN_TRAIN - 1)
    small = fit_value_stack(probs, diffs, np.zeros(MIN_TRAIN - 1, dtype=int))
    assert small.fallback
    # single outcome class, even with plenty of rows
    probs, diffs = _random_inputs(n=400)
    one_class = fit_value_stack(probs, diffs, np.full(400, 1))
    assert one_class.fallback
    for stack in (small, one_class):
        p = (0.5, 0.3, 0.2)
        assert stack.predict(p, 1.0) == pytest.approx(p, abs=1e-12)


def _sample_outcomes(z: np.ndarray, rng) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    q = np.exp(z)
    q /= q.sum(axis=1, keepdims=True)
    u = rng.random(len(q))
    cum = q.cumsum(axis=1)
    return (u[:, None] > cum).sum(axis=1)


def test_fit_recovers_no_value_signal_when_dc_is_the_truth():
    """Outcomes drawn from the DC probs themselves: b should be ~0 and the
    placebo (b frozen at 0) should reach essentially the same likelihood."""
    rng = np.random.default_rng(3)
    n = 20_000
    probs = rng.dirichlet(np.ones(3) * 3.0, size=n)
    d = rng.normal(0.0, 1.5, size=n)
    y = _sample_outcomes(np.log(probs), rng)

    full = fit_value_stack(probs, d, y, with_value=True)
    placebo = fit_value_stack(probs, d, y, with_value=False)
    assert not full.fallback and not placebo.fallback
    assert full.dc_weight == pytest.approx(1.0, abs=0.05)
    assert full.value_coef == pytest.approx(0.0, abs=0.02)
    assert placebo.value_coef == 0.0
    assert full.nll == pytest.approx(placebo.nll, rel=1e-3)


def test_fit_finds_planted_value_signal():
    """Outcomes drawn from softmax(ln p + b*d): the fit must recover b."""
    rng = np.random.default_rng(5)
    n = 20_000
    probs = rng.dirichlet(np.ones(3) * 3.0, size=n)
    d = rng.normal(0.0, 1.5, size=n)
    b_true = 0.35
    z = np.log(probs) + np.column_stack([b_true * d, np.zeros(n), -b_true * d])
    y = _sample_outcomes(z, rng)

    full = fit_value_stack(probs, d, y, with_value=True)
    assert not full.fallback
    assert full.value_coef == pytest.approx(b_true, abs=0.05)
    # and the placebo, denied the value feature, must fit measurably worse
    placebo = fit_value_stack(probs, d, y, with_value=False)
    assert placebo.nll > full.nll + 10.0


# ---------------------------------------------------------------------------
# squad value feature: aggregation + no-leakage
# ---------------------------------------------------------------------------


def _toy_market(cutoff: dt.date):
    link = pl.DataFrame(
        {"team": ["X"] * 4 + ["Y"] * 2, "player_id": [1, 2, 3, 6, 4, 5]}
    )
    valuations = pl.DataFrame(
        {
            "player_id": [1, 1, 2, 3, 6, 4, 5],
            "date": [
                cutoff - dt.timedelta(days=400),
                cutoff - dt.timedelta(days=30),  # player 1: last pre-cutoff = 5m
                cutoff - dt.timedelta(days=100),
                cutoff - dt.timedelta(days=2000),  # player 3: stale -> inactive
                cutoff - dt.timedelta(days=50),  # player 6: active but cheap
                cutoff,  # on the cutoff day itself: allowed
                cutoff - dt.timedelta(days=10),
            ],
            "market_value_in_eur": [1_000_000, 5_000_000, 2_000_000, 99_000_000, 250_000, 3_000_000, 4_000_000],
        }
    )
    queries = pl.DataFrame({"team": ["X", "Y"], "date": [cutoff] * 2})
    return link, valuations, queries


def test_squad_log_values_top_n_recency_and_min_players():
    cutoff = dt.date(2022, 11, 19)
    link, valuations, queries = _toy_market(cutoff)
    out = squad_log_values(
        link, valuations, queries, top_n=2, active_days=540, min_players=2
    ).sort("team")
    x, y = out.to_dicts()
    # X: players 1 (5m, latest of two), 2 (2m), 6 (0.25m) active; 3 stale ->
    # excluded despite its huge value; top-2 sum = 7m
    assert x["n_active"] == 3
    assert x["log_value"] == pytest.approx(np.log(7_000_000))
    # Y: cutoff-day valuation counts; top-2 of {3m, 4m}
    assert y["n_active"] == 2
    assert y["log_value"] == pytest.approx(np.log(7_000_000))
    # raising min_players above coverage nulls the value but keeps the count
    thin = squad_log_values(
        link, valuations, queries, top_n=2, active_days=540, min_players=3
    ).sort("team")
    assert thin.filter(pl.col("team") == "X")["log_value"][0] is not None
    assert thin.filter(pl.col("team") == "Y")["log_value"][0] is None
    assert thin.filter(pl.col("team") == "Y")["n_active"][0] == 2  # count kept


def test_squad_log_values_ignore_poisoned_future_valuation():
    """A valuation dated after the query date must not change the
    aggregate, no matter how large — the no-leakage guard."""
    cutoff = dt.date(2022, 11, 19)
    link, valuations, queries = _toy_market(cutoff)
    kwargs = dict(top_n=2, active_days=540, min_players=2)
    clean = squad_log_values(link, valuations, queries, **kwargs).sort("team")
    poisoned_rows = pl.DataFrame(
        {
            "player_id": [2, 5],
            "date": [cutoff + dt.timedelta(days=1), cutoff + dt.timedelta(days=200)],
            "market_value_in_eur": [500_000_000, 750_000_000],
        }
    )
    poisoned = squad_log_values(
        link, pl.concat([valuations, poisoned_rows]), queries, **kwargs
    ).sort("team")
    assert poisoned["log_value"].to_list() == pytest.approx(
        clean["log_value"].to_list()
    )
    assert poisoned["n_active"].to_list() == clean["n_active"].to_list()

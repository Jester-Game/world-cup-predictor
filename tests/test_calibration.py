"""Calibration layers: reduction to identity at the null parameter, the
qualitative effect of each knob (softening, shrinkage, draw lift), output
validity (sum to 1, in [0, 1]), a no-leakage guard, and recovery of a planted
overconfidence (synthesized overconfident probs ⇒ fitted T > 1). No real data.
"""

import numpy as np
import pytest

from octopaul.models.calibration import (
    MIN_TRAIN,
    PlattCalibration,
    ShrinkageCalibration,
    TemperatureScaling,
    fit_platt,
    fit_shrinkage,
    fit_temperature,
)


def _random_probs(n: int = 300, seed: int = 7, conc: float = 2.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.dirichlet(np.ones(3) * conc, size=n)


def _entropy(p) -> float:
    p = np.asarray(p, dtype=np.float64)
    return float(-np.sum(p * np.log(np.clip(p, 1e-12, 1.0))))


def _sample_outcomes(probs: np.ndarray, rng) -> np.ndarray:
    """Draw a categorical outcome per row from `probs`."""
    cum = probs.cumsum(axis=1)
    u = rng.random(len(probs))
    return (u[:, None] > cum).sum(axis=1).clip(0, 2)


# ---------------------------------------------------------------------------
# reduction to identity at the null parameter
# ---------------------------------------------------------------------------


def test_temperature_identity_at_T_one_reproduces_dc():
    probs = _random_probs()
    cal = TemperatureScaling(temperature=1.0)
    for p in probs:
        out = cal.predict(tuple(p))
        assert out == pytest.approx(tuple(p), abs=1e-12)


def test_shrinkage_identity_at_alpha_zero_reproduces_dc():
    probs = _random_probs()
    cal = ShrinkageCalibration(alpha=0.0, base_rate=(0.45, 0.25, 0.30))
    for p in probs:
        out = cal.predict(tuple(p))
        assert out == pytest.approx(tuple(p), abs=1e-12)


def test_platt_identity_map_reproduces_dc():
    probs = _random_probs()
    cal = PlattCalibration(weight=np.eye(3), bias=np.zeros(3))
    for p in probs:
        out = cal.predict(tuple(p))
        assert out == pytest.approx(tuple(p), abs=1e-12)


# ---------------------------------------------------------------------------
# qualitative behaviour of each knob
# ---------------------------------------------------------------------------


def test_temperature_above_one_softens_lowers_max_raises_entropy():
    probs = _random_probs()
    cal = TemperatureScaling(temperature=2.0)
    for p in probs:
        out = np.asarray(cal.predict(tuple(p)))
        # only meaningful when the input is not already uniform
        if np.ptp(p) > 1e-6:
            assert out.max() < p.max() + 1e-12
            assert _entropy(out) > _entropy(p) - 1e-12


def test_temperature_below_one_sharpens_raises_max_lowers_entropy():
    probs = _random_probs()
    cal = TemperatureScaling(temperature=0.5)
    for p in probs:
        out = np.asarray(cal.predict(tuple(p)))
        if np.ptp(p) > 1e-6:
            assert out.max() > p.max() - 1e-12
            assert _entropy(out) < _entropy(p) + 1e-12


def test_temperature_preserves_ranking():
    probs = _random_probs()
    for T in (0.5, 1.5, 3.0):
        cal = TemperatureScaling(temperature=T)
        for p in probs:
            out = cal.predict(tuple(p))
            assert np.argsort(out).tolist() == np.argsort(p).tolist()


def test_shrinkage_moves_probs_toward_base_rate():
    probs = _random_probs()
    r = np.array([0.40, 0.30, 0.30])
    cal = ShrinkageCalibration(alpha=0.5, base_rate=tuple(r))
    for p in probs:
        out = np.asarray(cal.predict(tuple(p)))
        # every component lands strictly between p and r (no renorm distortion
        # here because (1-a)p + a r already sums to 1), so distance to r shrinks
        assert np.abs(out - r).sum() < np.abs(np.asarray(p) - r).sum() + 1e-12


def test_shrinkage_full_weight_returns_base_rate():
    probs = _random_probs()
    r = (0.44, 0.26, 0.30)
    cal = ShrinkageCalibration(alpha=1.0, base_rate=r)
    for p in probs:
        assert cal.predict(tuple(p)) == pytest.approx(r, abs=1e-12)


def test_platt_can_lift_draw_mass():
    """A Platt map with a positive draw bias must raise the draw probability."""
    probs = _random_probs()
    cal = PlattCalibration(weight=np.eye(3), bias=np.array([0.0, 1.0, 0.0]))
    for p in probs:
        out = cal.predict(tuple(p))
        assert out[1] > p[1] - 1e-12


# ---------------------------------------------------------------------------
# output validity
# ---------------------------------------------------------------------------


def test_all_maps_output_valid_simplex():
    probs = _random_probs(n=400, seed=99)
    maps = [
        TemperatureScaling(temperature=2.5),
        TemperatureScaling(temperature=0.4),
        ShrinkageCalibration(alpha=0.3, base_rate=(0.5, 0.2, 0.3)),
        PlattCalibration(
            weight=np.array([[1.2, -0.1, 0.0], [0.3, 1.4, 0.2], [0.0, 0.0, 0.9]]),
            bias=np.array([0.1, 0.5, -0.2]),
        ),
    ]
    for cal in maps:
        for p in probs:
            out = cal.predict(tuple(p))
            assert sum(out) == pytest.approx(1.0, abs=1e-9)
            assert all(0.0 <= q <= 1.0 for q in out)


def test_predict_many_matches_predict():
    probs = _random_probs(n=50, seed=3)
    maps = [
        TemperatureScaling(temperature=1.7),
        ShrinkageCalibration(alpha=0.25, base_rate=(0.42, 0.28, 0.30)),
        PlattCalibration(
            weight=np.array([[1.1, 0.0, -0.2], [0.2, 1.3, 0.1], [-0.1, 0.0, 1.0]]),
            bias=np.array([0.0, 0.3, -0.1]),
        ),
    ]
    for cal in maps:
        batch = cal.predict_many(probs)
        for k, p in enumerate(probs):
            assert np.allclose(batch[k], cal.predict(tuple(p)), atol=1e-12)


# ---------------------------------------------------------------------------
# degenerate-safe fallback to identity
# ---------------------------------------------------------------------------


def test_fits_fall_back_to_identity_on_tiny_or_single_class():
    rng = np.random.default_rng(1)
    tiny_p = rng.dirichlet(np.ones(3), size=MIN_TRAIN - 1)
    tiny_y = rng.integers(0, 3, size=MIN_TRAIN - 1)
    big_p = rng.dirichlet(np.ones(3), size=400)
    one_class_y = np.full(400, 1)

    for fit in (fit_temperature, fit_shrinkage, fit_platt):
        small = fit(tiny_p, tiny_y)
        one = fit(big_p, one_class_y)
        assert small.fallback and one.fallback
        for cal, src in ((small, tiny_p), (one, big_p)):
            p = tuple(src[0])
            assert cal.predict(p) == pytest.approx(p, abs=1e-12)

    assert fit_temperature(tiny_p, tiny_y).temperature == pytest.approx(1.0)
    assert fit_shrinkage(tiny_p, tiny_y).alpha == pytest.approx(0.0)
    plat = fit_platt(tiny_p, tiny_y)
    assert np.allclose(plat.weight, np.eye(3)) and np.allclose(plat.bias, 0.0)


# ---------------------------------------------------------------------------
# no-leakage guard: a future outcome cannot change a past-fitted parameter
# ---------------------------------------------------------------------------


def test_no_leakage_future_outcome_cannot_change_fitted_temperature():
    """The fit sees only the rows it is given. Appending a (poisoned) future
    row changes the fit; withholding it — as a leak-free backtest must — leaves
    the past-only parameter untouched. This pins down that the parameter is a
    pure function of the supplied (past) data, so a future label cannot leak in
    unless the caller wrongly feeds it."""
    rng = np.random.default_rng(21)
    n = 600
    # overconfident past probs (see recovery test) so T is well away from the
    # T=1 boundary and a single poisoned row visibly moves it
    truth = rng.dirichlet(np.ones(3) * 2.5, size=n)
    sharp = truth ** 3.0
    sharp /= sharp.sum(axis=1, keepdims=True)
    y_past = _sample_outcomes(truth, rng)

    past_only = fit_temperature(sharp, y_past)

    poison_p = np.array([[0.98, 0.01, 0.01]] * 40)
    poison_y = np.full(40, 1)  # "future" draws against confident home calls
    leaked = fit_temperature(
        np.vstack([sharp, poison_p]), np.concatenate([y_past, poison_y])
    )

    # the past-only fit is unchanged by data it never saw; the leaked fit moved
    assert abs(leaked.temperature - past_only.temperature) > 1e-3
    refit = fit_temperature(sharp, y_past)
    assert refit.temperature == pytest.approx(past_only.temperature, abs=1e-9)


def test_no_leakage_future_outcome_cannot_change_fitted_shrinkage():
    rng = np.random.default_rng(22)
    n = 600
    truth = rng.dirichlet(np.ones(3) * 2.5, size=n)
    sharp = truth ** 3.0
    sharp /= sharp.sum(axis=1, keepdims=True)
    y_past = _sample_outcomes(truth, rng)
    r = np.array([(y_past == k).mean() for k in range(3)])

    past_only = fit_shrinkage(sharp, y_past, base_rate=r)
    poison_p = np.array([[0.98, 0.01, 0.01]] * 60)
    poison_y = np.full(60, 1)
    leaked = fit_shrinkage(
        np.vstack([sharp, poison_p]),
        np.concatenate([y_past, poison_y]),
        base_rate=r,
    )
    assert abs(leaked.alpha - past_only.alpha) > 1e-3
    assert fit_shrinkage(sharp, y_past, base_rate=r).alpha == pytest.approx(
        past_only.alpha, abs=1e-9
    )


# ---------------------------------------------------------------------------
# recovery of a PLANTED overconfidence: fitted T must exceed 1
# ---------------------------------------------------------------------------


def test_temperature_recovers_planted_overconfidence():
    """Synthesize overconfident probabilities — outcomes drawn from a softer
    'truth', predictions an over-sharpened version of it — and confirm the fit
    recovers T > 1 (softening), the overconfidence verdict the ledger expects.
    """
    rng = np.random.default_rng(0)
    n = 40_000
    truth = rng.dirichlet(np.ones(3) * 2.0, size=n)
    y = _sample_outcomes(truth, rng)
    # overconfident model: raise truth to a power > 1 and renormalize
    over = truth ** 2.5
    over /= over.sum(axis=1, keepdims=True)

    cal = fit_temperature(over, y)
    assert not cal.fallback
    assert cal.temperature > 1.0
    # softening must not hurt log-loss vs the raw (overconfident) probs
    rows = np.arange(n)
    raw_ll = -np.log(np.clip(over[rows, y], 1e-12, 1.0)).mean()
    cal_ll = -np.log(
        np.clip(cal.predict_many(over)[rows, y], 1e-12, 1.0)
    ).mean()
    assert cal_ll <= raw_ll + 1e-9


def test_temperature_recovers_calibrated_truth_near_one():
    """When predictions ARE the truth, the fit should sit near T = 1 (no
    spurious softening). Guards against a fit that always softens."""
    rng = np.random.default_rng(2)
    n = 40_000
    truth = rng.dirichlet(np.ones(3) * 2.0, size=n)
    y = _sample_outcomes(truth, rng)
    cal = fit_temperature(truth, y)
    assert not cal.fallback
    assert cal.temperature == pytest.approx(1.0, abs=0.08)


def test_platt_recovers_identity_when_dc_is_calibrated():
    """Outcomes drawn from the DC probs themselves: the Platt fit should reach
    essentially the log-loss of the identity map (no real recalibration to do).
    """
    rng = np.random.default_rng(4)
    n = 30_000
    probs = rng.dirichlet(np.ones(3) * 3.0, size=n)
    y = _sample_outcomes(probs, rng)
    cal = fit_platt(probs, y)
    assert not cal.fallback
    rows = np.arange(n)
    ident_ll = -np.log(np.clip(probs[rows, y], 1e-12, 1.0)).mean()
    assert cal.nll == pytest.approx(ident_ll, abs=5e-3)

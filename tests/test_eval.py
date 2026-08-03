"""Hand-computed checks for scoring metrics and de-vigging. No network calls."""

import numpy as np
import pytest

from worldcup.eval.metrics import brier, devig_proportional, log_loss, rps


def test_brier_certain_correct_is_zero():
    assert brier([1.0, 0.0, 0.0], 0) == 0.0


def test_brier_certain_wrong_is_two():
    assert brier([0.0, 1.0, 0.0], 0) == pytest.approx(2.0)


def test_brier_uniform_hda():
    p = [1 / 3, 1 / 3, 1 / 3]
    expected = (1 / 3 - 1) ** 2 + 2 * (1 / 3) ** 2
    for idx in range(3):
        assert brier(p, idx) == pytest.approx(expected)


def test_log_loss_hand_values():
    assert log_loss([0.5, 0.3, 0.2], 0) == pytest.approx(np.log(2))
    assert log_loss([1 / 3, 1 / 3, 1 / 3], 1) == pytest.approx(np.log(3))


def test_log_loss_clips_zero_prob():
    assert log_loss([0.0, 1.0], 0) == pytest.approx(-np.log(1e-12))


def test_rps_certain_correct_is_zero():
    assert rps([0.0, 0.0, 1.0], 2) == 0.0


def test_rps_uniform_hand_value():
    assert rps([1 / 3, 1 / 3, 1 / 3], 0) == pytest.approx(((2 / 3) ** 2 + (1 / 3) ** 2) / 2)


def test_rps_rewards_mass_near_true_outcome():
    near = rps([0.1, 0.6, 0.3], 0)
    far = rps([0.1, 0.3, 0.6], 0)
    assert near < far


def test_rps_distinguishes_what_brier_cannot():
    near = [0.1, 0.6, 0.3]
    far = [0.1, 0.3, 0.6]
    assert brier(near, 0) == pytest.approx(brier(far, 0))
    assert rps(near, 0) < rps(far, 0)


def test_devig_sums_to_one():
    probs = devig_proportional([2.5, 3.2, 3.0])
    assert probs.sum() == pytest.approx(1.0)
    assert np.all(probs > 0)


def test_devig_even_money_pair():
    np.testing.assert_allclose(devig_proportional([1.9, 1.9]), [0.5, 0.5])


def test_devig_preserves_odds_ordering():
    probs = devig_proportional([1.5, 4.0, 7.0])
    assert probs[0] > probs[1] > probs[2]


def test_devig_rejects_subunit_odds():
    with pytest.raises(ValueError):
        devig_proportional([0.9, 2.0])

"""Live calibration: temperature mechanics and the cross-validation gate."""

import numpy as np

from worldcup.eval import live_calibration as lc


def test_temper_identity_at_one():
    p = np.array([[0.6, 0.25, 0.15], [0.2, 0.3, 0.5]])
    assert np.allclose(lc.temper(p, 1.0), p)


def test_temper_softens_above_one():
    p = np.array([[0.8, 0.15, 0.05]])
    soft = lc.temper(p, 1.5)
    assert soft[0, 0] < 0.8 and abs(soft.sum() - 1.0) < 1e-9


def test_apply_to_hda_identity():
    assert lc.apply_to_hda(0.6, 0.25, 0.15, 1.0) == (0.6, 0.25, 0.15)


def test_apply_to_hda_renormalizes():
    h, d, a = lc.apply_to_hda(0.7, 0.2, 0.1, 1.4)
    assert abs(h + d + a - 1.0) < 1e-9 and h < 0.7


def test_fit_live_too_few_is_identity(tmp_path):
    # empty predictions dir -> no scored matches -> no-op
    info = lc.fit_live(predictions_dir=tmp_path)
    assert info["t_apply"] == 1.0 and info["helps"] is False

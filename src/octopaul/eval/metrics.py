"""Proper scoring rules for probabilistic forecasts, plus odds de-vigging.

Conventions: `probs` is an array-like over mutually exclusive outcomes summing
to ~1; `outcome_idx` is the index of the realized outcome. Brier here is the
full multiclass sum-of-squares (certain-and-correct = 0, worst = 2), not the
halved variant. RPS assumes the outcome ordering is meaningful — for football
1X2 that is (home, draw, away). De-vigging uses the proportional (basic
normalization) method, which ignores favourite-longshot bias.
"""

import numpy as np


def brier(probs, outcome_idx: int) -> float:
    p = np.asarray(probs, dtype=np.float64)
    y = np.zeros_like(p)
    y[outcome_idx] = 1.0
    return float(np.sum((p - y) ** 2))


def log_loss(probs, outcome_idx: int) -> float:
    p = np.asarray(probs, dtype=np.float64)
    return float(-np.log(np.clip(p[outcome_idx], 1e-12, 1.0)))


def rps(probs_hda, outcome_idx: int) -> float:
    p = np.asarray(probs_hda, dtype=np.float64)
    y = np.zeros_like(p)
    y[outcome_idx] = 1.0
    cum_diff = np.cumsum(p) - np.cumsum(y)
    return float(np.sum(cum_diff[:-1] ** 2) / (len(p) - 1))


def devig_proportional(decimal_odds) -> np.ndarray:
    odds = np.asarray(decimal_odds, dtype=np.float64)
    if np.any(odds < 1.0):
        raise ValueError(f"decimal odds must be >= 1.0, got {odds}")
    raw = 1.0 / odds
    return raw / raw.sum()

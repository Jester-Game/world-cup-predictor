"""Post-hoc calibration layers over Dixon-Coles 1X2 probabilities.

The live ledger flagged a specific failure mode: octopaul (Dixon-Coles) is
OVERCONFIDENT on favourites and UNDERWEIGHTS draws — it priced Switzerland at
89.3% vs a market 80.1% and the draw at 8.0% vs 14.1%, then lost the row when
the match drew. A calibration layer maps a raw DC triple (pH, pD, pA) to a
recalibrated triple, with every parameter FIT ON PRE-CUTOFF internationals and
then frozen for the held-out tournament. This module is the model side; the
leak-free fitting/scoring lives in scripts/ablate_calibration.py.

Three maps, each reducing to the identity (= raw Dixon-Coles) at its null
parameter so a backtest can always fall back to DC:

1. TemperatureScaling — p_i' ∝ p_i^(1/T). T > 1 softens (less confident, higher
   entropy), T < 1 sharpens. Null: T = 1. A single global knob; directly tests
   the overconfidence hypothesis (genuine overconfidence ⇒ fitted T > 1).

2. ShrinkageCalibration — p' = (1 - a)·p + a·r toward a fixed base-rate vector
   r (the pre-cutoff empirical H/D/A frequencies). Null: a = 0. Pulls every
   prediction a constant fraction toward the unconditional rate; if draws are
   systematically underweighted and r has more draw mass than the model, this
   lifts draw probability everywhere.

3. PlattCalibration — the general 3-class multinomial-logit (matrix Platt) map
   z = W·ln(p) + b, (pH', pD', pA') = softmax(z), with a 3×3 W and a 3-vector
   b. Null: W = I, b = 0, which makes softmax invert the log exactly and
   reproduce p. This is the most expressive map and the only one that can lift
   draw mass *conditionally* (e.g. only in the mid-probability regime) via the
   draw row of W and the draw bias — the "draw-targeted" recalibration.

Fitting (the `fit_*` functions) minimizes mean log-loss on a validation set of
(DC probs, realized outcome) pairs by L-BFGS-B. The CALLER is responsible for
making those DC probs out-of-sample for the validation matches (yearly time
folds, mirroring value_stack); fitting on in-sample DC probs would let the map
memorize and is a leak. Each fit is degenerate-safe: too few rows, a single
realized outcome class, or a non-finite optimum returns the identity map with
`fallback=True`, i.e. exactly Dixon-Coles, rather than raising.

Scoring conventions match octopaul.eval.metrics: outcomes are indexed
0 = home, 1 = draw, 2 = away.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

MIN_TRAIN = 50  # mirror value_stack: fewer rows than this ⇒ identity fallback
_P_FLOOR = 1e-12


def _as_prob_matrix(probs) -> np.ndarray:
    """Coerce to an (n, 3) float array of clipped, valid probability rows."""
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim == 1:
        p = p.reshape(1, -1)
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError(f"expected probabilities of shape (n, 3), got {p.shape}")
    return np.clip(p, _P_FLOOR, 1.0)


def _renorm(p: np.ndarray) -> np.ndarray:
    return p / p.sum(axis=-1, keepdims=True)


def _mean_log_loss(q: np.ndarray, y: np.ndarray) -> float:
    rows = np.arange(len(y))
    return float(-np.log(np.clip(q[rows, y], _P_FLOOR, 1.0)).mean())


def _degenerate(p: np.ndarray, y: np.ndarray) -> bool:
    n = len(y)
    return (
        n < MIN_TRAIN
        or p.shape != (n, 3)
        or not np.isfinite(p).all()
        or len(np.unique(y)) < 2
    )


# ---------------------------------------------------------------------------
# 1. temperature scaling
# ---------------------------------------------------------------------------


@dataclass
class TemperatureScaling:
    """p_i' ∝ p_i^(1/T). T = 1 is the identity; T > 1 softens, T < 1 sharpens."""

    temperature: float = 1.0
    n_train: int = 0
    nll: float = float("nan")
    fallback: bool = False

    def predict(
        self, probs: tuple[float, float, float]
    ) -> tuple[float, float, float]:
        p = _as_prob_matrix(probs)
        out = _renorm(p ** (1.0 / self.temperature))[0]
        return float(out[0]), float(out[1]), float(out[2])

    def predict_many(self, probs) -> np.ndarray:
        p = _as_prob_matrix(probs)
        return _renorm(p ** (1.0 / self.temperature))

    def summary(self) -> str:
        return (
            f"TemperatureScaling(T={self.temperature:.4f}, n_train={self.n_train}, "
            f"nll/n={self.nll:.4f}, fallback={self.fallback})"
        )


def fit_temperature(
    dc_probs, outcome_idx, *, bounds: tuple[float, float] = (0.2, 5.0)
) -> TemperatureScaling:
    """Fit the softening temperature by minimizing mean log-loss.

    Optimizes in log-T so the search is symmetric about the T = 1 null and the
    box `bounds` on T maps to a box on log-T. Returns the identity (T = 1) on
    degenerate input or a failed optimization.
    """
    p = _as_prob_matrix(dc_probs)
    y = np.asarray(outcome_idx, dtype=np.intp)
    if _degenerate(p, y):
        return TemperatureScaling(temperature=1.0, n_train=len(y), fallback=True)

    lnp = np.log(p)

    def obj(theta: np.ndarray) -> float:
        inv_t = np.exp(-theta[0])  # 1 / T, theta = log T
        z = inv_t * lnp
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        q = e / e.sum(axis=1, keepdims=True)
        return _mean_log_loss(q, y)

    lo, hi = np.log(bounds[0]), np.log(bounds[1])
    res = minimize(
        obj, np.array([0.0]), method="L-BFGS-B", bounds=[(lo, hi)]
    )
    if not res.success or not np.isfinite(res.fun):
        return TemperatureScaling(temperature=1.0, n_train=len(y), fallback=True)
    return TemperatureScaling(
        temperature=float(np.exp(res.x[0])),
        n_train=len(y),
        nll=float(res.fun),
    )


# ---------------------------------------------------------------------------
# 2. linear shrinkage toward the base rate
# ---------------------------------------------------------------------------


@dataclass
class ShrinkageCalibration:
    """p' = (1 - a)·p + a·r toward a fixed base-rate r. a = 0 is the identity."""

    alpha: float = 0.0
    base_rate: tuple[float, float, float] = (1 / 3, 1 / 3, 1 / 3)
    n_train: int = 0
    nll: float = float("nan")
    fallback: bool = False
    _r: np.ndarray = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self._r = np.asarray(self.base_rate, dtype=np.float64)

    def predict(
        self, probs: tuple[float, float, float]
    ) -> tuple[float, float, float]:
        p = _as_prob_matrix(probs)[0]
        out = (1.0 - self.alpha) * p + self.alpha * self._r
        out = out / out.sum()
        return float(out[0]), float(out[1]), float(out[2])

    def predict_many(self, probs) -> np.ndarray:
        p = _as_prob_matrix(probs)
        out = (1.0 - self.alpha) * p + self.alpha * self._r[None, :]
        return _renorm(out)

    def summary(self) -> str:
        r = self._r
        return (
            f"ShrinkageCalibration(a={self.alpha:.4f}, "
            f"r=({r[0]:.3f},{r[1]:.3f},{r[2]:.3f}), n_train={self.n_train}, "
            f"nll/n={self.nll:.4f}, fallback={self.fallback})"
        )


def fit_shrinkage(
    dc_probs,
    outcome_idx,
    *,
    base_rate: Sequence[float] | None = None,
) -> ShrinkageCalibration:
    """Fit the shrinkage weight a ∈ [0, 1] toward `base_rate` by minimizing
    mean log-loss.

    `base_rate` r is supplied by the caller (the pre-cutoff empirical H/D/A
    frequencies — leak-free) and held fixed; only a is optimized. If omitted, r
    defaults to the empirical frequencies of `outcome_idx` itself, which is only
    leak-free when those outcomes are themselves all pre-cutoff. Returns the
    identity (a = 0) on degenerate input or a failed optimization.
    """
    p = _as_prob_matrix(dc_probs)
    y = np.asarray(outcome_idx, dtype=np.intp)
    if base_rate is None:
        r = np.array([(y == k).mean() for k in range(3)], dtype=np.float64)
    else:
        r = np.asarray(base_rate, dtype=np.float64)
        r = r / r.sum()
    if _degenerate(p, y):
        return ShrinkageCalibration(
            alpha=0.0, base_rate=tuple(r), n_train=len(y), fallback=True
        )

    def obj(theta: np.ndarray) -> float:
        a = theta[0]
        mix = (1.0 - a) * p + a * r[None, :]
        q = _renorm(np.clip(mix, _P_FLOOR, 1.0))
        return _mean_log_loss(q, y)

    res = minimize(obj, np.array([0.0]), method="L-BFGS-B", bounds=[(0.0, 1.0)])
    if not res.success or not np.isfinite(res.fun):
        return ShrinkageCalibration(
            alpha=0.0, base_rate=tuple(r), n_train=len(y), fallback=True
        )
    return ShrinkageCalibration(
        alpha=float(res.x[0]),
        base_rate=tuple(r),
        n_train=len(y),
        nll=float(res.fun),
    )


# ---------------------------------------------------------------------------
# 3. draw-targeted matrix-Platt recalibration
# ---------------------------------------------------------------------------


@dataclass
class PlattCalibration:
    """3-class matrix Platt: z = W·ln(p) + b, p' = softmax(z).

    W = I, b = 0 is the identity (softmax inverts the log, reproducing p). The
    draw row of W and the draw entry of b let the map lift draw mass — possibly
    conditionally on the input probabilities — which is the draw-targeted
    recalibration the ledger motivates.
    """

    weight: np.ndarray = field(default_factory=lambda: np.eye(3))
    bias: np.ndarray = field(default_factory=lambda: np.zeros(3))
    n_train: int = 0
    nll: float = float("nan")
    fallback: bool = False

    def __post_init__(self) -> None:
        self.weight = np.asarray(self.weight, dtype=np.float64).reshape(3, 3)
        self.bias = np.asarray(self.bias, dtype=np.float64).reshape(3)

    def predict_many(self, probs) -> np.ndarray:
        p = _as_prob_matrix(probs)
        z = np.log(p) @ self.weight.T + self.bias[None, :]
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def predict(
        self, probs: tuple[float, float, float]
    ) -> tuple[float, float, float]:
        out = self.predict_many(probs)[0]
        return float(out[0]), float(out[1]), float(out[2])

    def summary(self) -> str:
        w = self.weight.ravel()
        return (
            "PlattCalibration(W=["
            + ",".join(f"{v:+.2f}" for v in w)
            + f"], b=({self.bias[0]:+.2f},{self.bias[1]:+.2f},{self.bias[2]:+.2f}), "
            f"n_train={self.n_train}, nll/n={self.nll:.4f}, "
            f"fallback={self.fallback})"
        )


def fit_platt(dc_probs, outcome_idx) -> PlattCalibration:
    """Fit the matrix-Platt map (W, b) by minimizing mean log-loss, L-BFGS-B
    initialized at the identity (W = I, b = 0).

    Softmax is invariant to adding a constant to every logit, so the parameters
    are identified only up to a gauge; this is harmless for the fitted
    *probabilities* (the only thing used) and L-BFGS-B settles on one
    representative. Returns the identity on degenerate input or a failed
    optimization.
    """
    p = _as_prob_matrix(dc_probs)
    y = np.asarray(outcome_idx, dtype=np.intp)
    if _degenerate(p, y):
        return PlattCalibration(n_train=len(y), fallback=True)

    lnp = np.log(p)
    n = len(y)
    rows = np.arange(n)

    def unpack(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return theta[:9].reshape(3, 3), theta[9:]

    def nll_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        W, b = unpack(theta)
        z = lnp @ W.T + b[None, :]
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        q = e / e.sum(axis=1, keepdims=True)
        nll = float(-np.log(np.clip(q[rows, y], _P_FLOOR, 1.0)).mean())
        r = q.copy()
        r[rows, y] -= 1.0  # d(per-row NLL)/dz, summed below then averaged
        g_W = (r.T @ lnp) / n  # (3 logits) x (3 ln-prob inputs)
        g_b = r.mean(axis=0)
        return nll, np.concatenate([g_W.ravel(), g_b])

    theta0 = np.concatenate([np.eye(3).ravel(), np.zeros(3)])
    res = minimize(nll_grad, theta0, jac=True, method="L-BFGS-B")
    if not res.success or not np.isfinite(res.fun):
        return PlattCalibration(n_train=n, fallback=True)
    W, b = unpack(res.x)
    return PlattCalibration(weight=W, bias=b, n_train=n, nll=float(res.fun))

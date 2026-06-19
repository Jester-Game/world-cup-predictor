"""Live calibration fit on octopaul's own scored 2026 predictions.

A single temperature T is fit on every match played so far, then gated by
leave-one-out cross-validation: it is only recommended for forward use when it
actually lowers held-out Brier. On a small sample that gate stays closed, so
the forecast is left as raw Dixon-Coles until the evidence earns a change. The
fit only ever sees past matches, so applying it to a future forecast is
leak-free.
"""

import glob
from pathlib import Path

import numpy as np
import polars as pl

from octopaul.config import PREDICTIONS
from octopaul.eval.metrics import brier

EPS = 1e-12
SHRINK_FULL_AT = 100  # full temperature weight only near this many matches


def temper(p: np.ndarray, t: float) -> np.ndarray:
    """Raise probability rows to 1/t and renormalize. t=1 is identity."""
    q = np.clip(p, EPS, 1.0) ** (1.0 / t)
    return q / q.sum(axis=1, keepdims=True)


def _fit_t(p: np.ndarray, y: np.ndarray, lo: float = 0.3, hi: float = 3.0) -> float:
    from scipy.optimize import minimize_scalar

    def nll(t):
        q = temper(p, t)
        return -np.log(np.clip(q[np.arange(len(y)), y], EPS, 1.0)).mean()

    return float(minimize_scalar(nll, bounds=(lo, hi), method="bounded").x)


def load_scored(predictions_dir: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Recover (model HDA probs, outcome index) per scored match, first forecast."""
    pred = predictions_dir or PREDICTIONS
    ledger_path = pred / "scores_ledger.csv"
    if not ledger_path.exists():
        return np.empty((0, 3)), np.empty(0, dtype=int)
    ledger = (
        pl.read_csv(ledger_path)
        .sort("prediction_ts")
        .group_by(["date", "home", "away"], maintain_order=True)
        .first()
    )
    cache: dict[str, pl.DataFrame | None] = {}
    probs, ys = [], []
    for r in ledger.iter_rows(named=True):
        ts = r["prediction_ts"]
        if ts not in cache:
            mp = pred / ts / "match_probs_upcoming.csv"
            cache[ts] = pl.read_csv(mp) if mp.exists() else None
        mp = cache[ts]
        if mp is None:
            continue
        hit = mp.filter((pl.col("home") == r["home"]) & (pl.col("away") == r["away"]))
        if hit.height == 0:
            continue
        row = hit.row(0, named=True)
        probs.append([row["dc_p_home"], row["dc_p_draw"], row["dc_p_away"]])
        ys.append("HDA".index(r["outcome"]))
    return np.array(probs) if probs else np.empty((0, 3)), np.array(ys, dtype=int)


def fit_live(predictions_dir: Path | None = None, min_n: int = 5) -> dict:
    """Fit and gate the live temperature. `t_apply` is 1.0 unless the gate opens."""
    p, y = load_scored(predictions_dir)
    n = len(y)
    if n < min_n:
        return {"n_matches": n, "t_full": 1.0, "helps": False,
                "t_apply": 1.0, "loo_brier_raw": None, "loo_brier_calibrated": None}
    t_full = _fit_t(p, y)
    raw_b = cal_b = 0.0
    for i in range(n):
        mask = np.arange(n) != i
        t_i = _fit_t(p[mask], y[mask])
        raw_b += brier(p[i], y[i])
        cal_b += brier(temper(p[i : i + 1], t_i)[0], y[i])
    raw_b /= n
    cal_b /= n
    helps = cal_b < raw_b - 1e-4
    shrink = min(1.0, n / SHRINK_FULL_AT)
    t_apply = (1.0 + (t_full - 1.0) * shrink) if helps else 1.0
    return {"n_matches": n, "t_full": round(t_full, 4), "helps": helps,
            "t_apply": round(t_apply, 4), "loo_brier_raw": round(raw_b, 4),
            "loo_brier_calibrated": round(cal_b, 4)}


def apply_to_hda(p_home: float, p_draw: float, p_away: float, t_apply: float):
    """Temper one (home, draw, away) triple. t_apply=1.0 returns it unchanged."""
    if abs(t_apply - 1.0) < 1e-6:
        return p_home, p_draw, p_away
    q = temper(np.array([[p_home, p_draw, p_away]]), t_apply)[0]
    return float(q[0]), float(q[1]), float(q[2])

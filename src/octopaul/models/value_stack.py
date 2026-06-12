"""Squad-market-value feature + a small stacking head over Dixon-Coles.

Two pieces, both deliberately minimal:

1. squad_log_values — for (team, date) queries, an approximate log squad
   value: log of the sum of the top-N market values among players linked to
   the team, where each player's value is their LAST Transfermarkt valuation
   dated on/before the query date, and the player counts as "active" only if
   that valuation is recent (within `active_days`). Valuations dated after
   the query date are structurally invisible (backward as-of join), which is
   the no-leakage guarantee tested in tests/test_value_stack.py.

   Honest limitations of the membership side: the salimt
   national_performances table is a CAREER-level player->national-team link
   with no per-season dates (the `debut` column is entirely null in this
   snapshot), so "squad at date D" is approximated as "players ever capped
   for the team who were active in the valuation record around D". That set
   can include players first capped after D (mild membership look-ahead; for
   a top-18 value sum they are usually cheap at D) and misses uncapped
   call-ups. It is a talent-pool value, not the announced 26-man squad.

2. ValueStack / fit_value_stack — a 3-parameter multinomial-logit head on
   top of Dixon-Coles probabilities:

       z_home = a * ln(pH) + b * d
       z_draw = a * ln(pD) + c
       z_away = a * ln(pA) - b * d
       (pH', pD', pA') = softmax(z)

   with d = log_value_home - log_value_away. At (a, b, c) = (1, 0, 0) the
   softmax inverts the log exactly, so the stack reduces to the raw DC
   probabilities; b = 0 with any a > 0 preserves the DC outcome ranking.
   The value term enters home/away antisymmetrically, so a missing value
   feature is encoded as d = 0 (zero contribution), not as fake information.
   Fitting `with_value=False` freezes b = 0 and yields the calibration-only
   placebo: if the placebo matches the full stack out of sample, any gain
   came from recalibrating DC, not from market value.

   Degenerate-safe: too few training rows, a single outcome class, or a
   failed/non-finite optimization all fall back to the identity stack
   (a, b, c) = (1, 0, 0) with `fallback=True`, i.e. exactly Dixon-Coles.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.optimize import minimize

TOP_N = 18
ACTIVE_DAYS = 540  # ~1.5y: TM updates active players ~2x/year; stale = inactive
MIN_PLAYERS = 15  # fewer active valued players than this -> coverage too thin
MIN_TRAIN = 50
_P_FLOOR = 1e-12


# ---------------------------------------------------------------------------
# squad value feature
# ---------------------------------------------------------------------------


def squad_log_values(
    link: pl.DataFrame,
    valuations: pl.DataFrame,
    queries: pl.DataFrame,
    *,
    top_n: int = TOP_N,
    active_days: int = ACTIVE_DAYS,
    min_players: int = MIN_PLAYERS,
) -> pl.DataFrame:
    """Approximate log squad market value for each (team, date) query.

    `link` carries (team, player_id), `valuations` carries
    (player_id, date, market_value_in_eur) with `date` a pl.Date, `queries`
    carries (team, date). Returns one row per query with n_active (players
    whose last valuation on/before the query date falls within
    `active_days` of it) and log_value = ln(sum of top_n active values),
    null when n_active < min_players. Only valuations dated on/before each
    query date can influence the result (backward as-of join).
    """
    queries = queries.unique(subset=["team", "date"])
    vals = valuations.select("player_id", "date", "market_value_in_eur").sort(
        "player_id", "date"
    )
    exploded = (
        queries.join(link.select("team", "player_id"), on="team", how="inner")
        .sort("player_id", "date")
        .join_asof(
            vals,
            on="date",
            by="player_id",
            strategy="backward",
            suffix="_val",
            coalesce=False,
            # both sides are explicitly sorted by (player_id, date) above;
            # polars cannot verify group-wise sortedness and would warn
            check_sortedness=False,
        )
        .filter(
            pl.col("market_value_in_eur").is_not_null()
            & ((pl.col("date") - pl.col("date_val")).dt.total_days() <= active_days)
        )
    )
    agg = exploded.group_by("team", "date").agg(
        pl.len().alias("n_active"),
        pl.col("market_value_in_eur").top_k(top_n).sum().alias("value_eur"),
    )
    return (
        queries.join(agg, on=["team", "date"], how="left")
        .with_columns(
            pl.col("n_active").fill_null(0),
            pl.when(pl.col("n_active") >= min_players)
            .then(pl.col("value_eur").cast(pl.Float64).log())
            .otherwise(None)
            .alias("log_value"),
        )
        .select("team", "date", "n_active", "log_value")
    )


# ---------------------------------------------------------------------------
# stacking head
# ---------------------------------------------------------------------------


@dataclass
class ValueStack:
    dc_weight: float  # a: weight on ln(DC probs)
    value_coef: float  # b: weight on log-value difference (home - away)
    draw_intercept: float  # c: additive draw recalibration
    n_train: int
    nll: float = float("nan")
    fallback: bool = False
    with_value: bool = True

    def predict(
        self, dc_probs: tuple[float, float, float], log_value_diff: float
    ) -> tuple[float, float, float]:
        """Stacked (pH, pD, pA). Pass log_value_diff=0.0 when the value
        feature is unavailable for either team (zero contribution)."""
        p = np.clip(np.asarray(dc_probs, dtype=np.float64), _P_FLOOR, 1.0)
        z = self.dc_weight * np.log(p)
        z[0] += self.value_coef * log_value_diff
        z[1] += self.draw_intercept
        z[2] -= self.value_coef * log_value_diff
        z -= z.max()
        e = np.exp(z)
        out = e / e.sum()
        return float(out[0]), float(out[1]), float(out[2])

    def summary(self) -> str:
        return (
            f"ValueStack(a={self.dc_weight:+.4f}, b={self.value_coef:+.4f}, "
            f"c={self.draw_intercept:+.4f}, n_train={self.n_train}, "
            f"nll/n={self.nll / max(self.n_train, 1):.4f}, "
            f"fallback={self.fallback}, with_value={self.with_value})"
        )


def _identity_stack(n_train: int, with_value: bool) -> ValueStack:
    return ValueStack(
        dc_weight=1.0,
        value_coef=0.0,
        draw_intercept=0.0,
        n_train=n_train,
        fallback=True,
        with_value=with_value,
    )


def fit_value_stack(
    dc_probs: np.ndarray,
    log_value_diff: np.ndarray,
    outcome_idx: np.ndarray,
    *,
    with_value: bool = True,
) -> ValueStack:
    """Maximum-likelihood fit of the 3-parameter stack (2 with
    with_value=False, the calibration-only placebo). Returns the identity
    fallback (= raw Dixon-Coles) on degenerate input or failed optimization
    rather than raising — a backtest should degrade to DC, not crash.
    """
    p = np.clip(np.asarray(dc_probs, dtype=np.float64), _P_FLOOR, 1.0)
    d = np.asarray(log_value_diff, dtype=np.float64)
    y = np.asarray(outcome_idx, dtype=np.intp)
    n = len(y)
    if (
        n < MIN_TRAIN
        or p.shape != (n, 3)
        or d.shape != (n,)
        or not np.isfinite(p).all()
        or not np.isfinite(d).all()
        or len(np.unique(y)) < 2
    ):
        return _identity_stack(n, with_value)

    lnp = np.log(p)
    rows = np.arange(n)

    def nll_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        a, b, c = (theta[0], theta[1], theta[2]) if with_value else (theta[0], 0.0, theta[1])
        z = a * lnp + np.column_stack([b * d, np.full(n, c), -b * d])
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        q = e / e.sum(axis=1, keepdims=True)
        nll = -np.log(np.clip(q[rows, y], _P_FLOOR, 1.0)).sum()
        r = q.copy()
        r[rows, y] -= 1.0  # dNLL/dz
        g_a = (r * lnp).sum()
        g_b = (r[:, 0] * d - r[:, 2] * d).sum()
        g_c = r[:, 1].sum()
        grad = np.array([g_a, g_b, g_c]) if with_value else np.array([g_a, g_c])
        return float(nll), grad

    theta0 = np.array([1.0, 0.0, 0.0]) if with_value else np.array([1.0, 0.0])
    res = minimize(nll_grad, theta0, jac=True, method="L-BFGS-B")
    if not res.success or not np.isfinite(res.fun):
        return _identity_stack(n, with_value)

    if with_value:
        a, b, c = res.x
    else:
        (a, c), b = res.x, 0.0
    return ValueStack(
        dc_weight=float(a),
        value_coef=float(b),
        draw_intercept=float(c),
        n_train=n,
        nll=float(res.fun),
        with_value=with_value,
    )

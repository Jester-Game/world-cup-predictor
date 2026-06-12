"""Three-way outcome head on top of Elo ratings (the B0 baseline).

Elo's expected score is a two-outcome quantity; it says nothing about how
often a given rating gap produces a draw. This module fits a multinomial
(softmax) logistic regression mapping a single feature

    x = (elo_home - elo_away + HOME_ADVANTAGE * (not neutral)) / 400

to P(home win), P(draw), P(away win). Away win is the reference class, so
the model has 4 free parameters: intercept and slope for the home-win and
draw logits. Implemented with numpy + scipy.optimize (no sklearn).

Training: a single chronological Elo pass over ALL played matches up to
`through` (full history seeds the ratings), but only matches from
TRAIN_START (2000-01-01) onward contribute (pre-match rating, outcome)
pairs to the regression — early-history ratings are too far from
converged to be useful features. The Elo ratings as of the cutoff are
kept on the fitted model (`.ratings`) so callers do not need a second
pass via compute_elo.

Honest caveats:
- One feature only. No team-specific draw propensity, no rest days, no
  competition effect on draw rates. This is deliberately the dumbest
  defensible baseline for ablation purposes.
- The draw probability of a softmax in a scalar feature is unimodal in x;
  that matches football intuition (draws peak between evenly rated sides)
  but is an assumption, not a finding.
- Monotonicity of P(home) (increasing) and P(away) (decreasing) in the
  rating difference is checked after fitting on a grid of +/-1200 Elo
  points and the fit raises RuntimeError if violated.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import numpy as np
import polars as pl
from scipy.optimize import minimize

from octopaul.ingest.results import played
from octopaul.models.elo import (
    HOME_ADVANTAGE,
    INITIAL_RATING,
    expected_score,
    goal_multiplier,
    k_factor,
)

TRAIN_START = dt.date(2000, 1, 1)
_SCALE = 400.0
_CHECK_GRID = np.linspace(-1200.0, 1200.0, 49)


@dataclass
class EloOutcomeModel:
    """Softmax outcome model. `coef` rows are (home, draw) vs away-win
    reference; columns are (intercept, slope on scaled elo diff)."""

    coef: np.ndarray
    n_train: int
    nll: float
    ratings: dict[str, float] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.coef = np.asarray(self.coef, dtype=np.float64).reshape(2, 2)

    def probs(
        self, elo_home: float, elo_away: float, neutral: bool
    ) -> tuple[float, float, float]:
        """P(home win), P(draw), P(away win) for a single match."""
        x = (elo_home - elo_away + (0.0 if neutral else HOME_ADVANTAGE)) / _SCALE
        z = np.array(
            [
                self.coef[0, 0] + self.coef[0, 1] * x,
                self.coef[1, 0] + self.coef[1, 1] * x,
                0.0,
            ]
        )
        z -= z.max()
        e = np.exp(z)
        p = e / e.sum()
        return float(p[0]), float(p[1]), float(p[2])


def _nll_and_grad(theta: np.ndarray, X: np.ndarray, Y: np.ndarray):
    """Mean multinomial NLL and gradient. X is (n, 2) = [1, x]; Y is (n, 3)
    one-hot over (home, draw, away)."""
    n = len(X)
    W = theta.reshape(2, 2)
    z = np.concatenate([X @ W.T, np.zeros((n, 1))], axis=1)
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    P = e / e.sum(axis=1, keepdims=True)
    nll = float(-np.sum(Y * np.log(np.clip(P, 1e-12, None))) / n)
    grad = ((P[:, :2] - Y[:, :2]).T @ X) / n
    return nll, grad.ravel()


def fit_elo_outcome(
    results: pl.DataFrame | None = None,
    through: str | dt.date | None = None,
) -> EloOutcomeModel:
    """Fit the softmax head on internationals through `through`.

    Runs the eloratings.net update rule (same constants as
    octopaul.models.elo.compute_elo) over the full played history, harvests
    (pre-match elo diff, outcome) pairs for matches on/after TRAIN_START,
    and maximizes the multinomial likelihood.
    """
    if isinstance(through, str):
        through = dt.date.fromisoformat(through)
    df = played(results)
    if through is not None:
        df = df.filter(pl.col("date") <= through)
    df = df.sort("date", maintain_order=True)

    ratings: dict[str, float] = {}
    xs: list[float] = []
    labels: list[int] = []

    rows = df.select(
        "date", "home_team", "away_team", "home_score", "away_score", "tournament", "neutral"
    ).iter_rows()
    for date, home, away, hs, as_, tournament, neutral in rows:
        r_home = ratings.get(home, INITIAL_RATING)
        r_away = ratings.get(away, INITIAL_RATING)
        if date >= TRAIN_START:
            xs.append(
                (r_home - r_away + (0.0 if neutral else HOME_ADVANTAGE)) / _SCALE
            )
            labels.append(0 if hs > as_ else 2 if hs < as_ else 1)
        we = expected_score(r_home, r_away, neutral)
        w = 1.0 if hs > as_ else 0.0 if hs < as_ else 0.5
        delta = k_factor(tournament) * goal_multiplier(hs - as_) * (w - we)
        ratings[home] = r_home + delta
        ratings[away] = r_away - delta

    if len(set(labels)) < 3:
        raise ValueError(
            f"training window has only outcome classes {sorted(set(labels))}; "
            "need home wins, draws and away wins to fit a 3-way model"
        )

    x = np.asarray(xs, dtype=np.float64)
    X = np.column_stack([np.ones_like(x), x])
    Y = np.zeros((len(x), 3))
    Y[np.arange(len(x)), labels] = 1.0

    res = minimize(
        _nll_and_grad,
        np.zeros(4),
        args=(X, Y),
        jac=True,
        method="BFGS",
        options={"maxiter": 500},
    )
    if not res.success:
        raise RuntimeError(f"elo outcome fit did not converge: {res.message}")

    model = EloOutcomeModel(
        coef=res.x, n_train=len(x), nll=float(res.fun), ratings=ratings
    )
    _check_model(model)
    return model


def _check_model(model: EloOutcomeModel) -> None:
    """Probabilities sum to 1 and are monotone in the elo difference."""
    p = np.array([model.probs(INITIAL_RATING + d, INITIAL_RATING, True) for d in _CHECK_GRID])
    if not np.allclose(p.sum(axis=1), 1.0, atol=1e-9):
        raise RuntimeError("elo outcome probabilities do not sum to 1")
    if not (np.all(np.diff(p[:, 0]) > 0) and np.all(np.diff(p[:, 2]) < 0)):
        raise RuntimeError(
            "fitted elo outcome model is not monotone in elo_diff "
            "(P(home) must rise and P(away) fall as the gap grows)"
        )

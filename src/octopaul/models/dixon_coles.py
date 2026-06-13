"""Time-decayed Dixon-Coles (1997) goal model for international football.

Goals are modeled as conditionally independent Poissons with the classic
low-score correction. With home team i, away team j and h = 1 iff the match
is not on neutral ground:

    lambda_home = exp(mu + att_i - def_j + home_adv * h)
    lambda_away = exp(mu + att_j - def_i)

The Dixon-Coles tau correction (exact 1997 definitions) reweights only the
four scorelines (0,0), (1,0), (0,1), (1,1):

    tau(0,0) = 1 - lambda_h * lambda_a * rho
    tau(0,1) = 1 + lambda_h * rho
    tau(1,0) = 1 + lambda_a * rho
    tau(1,1) = 1 - rho

Modeling choices / approximations, stated honestly:
- Time decay: each match is weighted w = exp(-xi * days_before_cutoff) with
  xi = 0.0018 per day by default, i.e. a half-life of ln(2)/0.0018 ~ 385
  days. Roughly: last year's form counts double versus form from two years
  ago, and a match from 2015 still carries ~0.1% weight. This sits between
  Dixon-Coles' own club-football decay and the slower decay appropriate for
  sparse international schedules (~10 matches/team/year).
- Training window: played matches with date >= 2015-01-01 (and <= `through`
  if given). Teams with fewer than 15 appearances in the window are dropped,
  along with every match involving them; the counts of excluded teams and
  matches are exposed on the fitted model rather than silently discarded.
  Appearance counts are taken once, before exclusion, so a kept team may end
  up with slightly fewer than 15 usable matches after the join.
- Identifiability: enforced by reparameterization — the last team's attack
  (resp. defense) equals minus the sum of the others, so mean(att) =
  mean(def) = 0 exactly.
- The constant log(x!) + log(y!) is dropped from the log-likelihood, so nll
  values are comparable across models on the same data but are not absolute.
- tau is floored at 1e-10 inside the log (with zero gradient when floored)
  to guard against transient invalid (lambda, rho) combinations during
  optimization; the optimum is interior in practice.
- Optimization: scipy L-BFGS-B with an analytic gradient over a fully
  vectorized numpy likelihood; converges in seconds, not minutes. Final
  weighted nll and iteration count are stored on the model (.nll, .n_iter).
- Sign convention: because def enters lambda with a MINUS sign, higher def
  means a better defense, so overall team strength is att + def (exposed as
  DCModel.strength). Ranking by att - def would reward leaky defenses.
- Known data quirk: martj42 includes non-FIFA sides (Island Games pools:
  Hitra, Jersey, Shetland, ...) that pass the 15-match filter but play in a
  nearly disconnected subgraph, so their absolute levels are weakly
  identified relative to the FIFA mainland. They are kept (per spec) and are
  harmless for World Cup teams, which all live in the main component.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize

from octopaul.config import PROCESSED
from octopaul.ingest import results as results_mod

TRAIN_START = dt.date(2015, 1, 1)
MIN_MATCHES = 15
DEFAULT_XI = 0.0018
_TAU_FLOOR = 1e-10
_DEFAULT_PATH = PROCESSED / "dixon_coles.json"


@dataclass
class DCModel:
    teams: list[str]
    att: np.ndarray
    deff: np.ndarray
    home_adv: float
    rho: float
    mu: float
    n_train: int
    xi: float = DEFAULT_XI
    nll: float = math.nan
    n_iter: int = 0
    n_excluded_matches: int = 0
    n_excluded_teams: int = 0
    _index: dict[str, int] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.att = np.asarray(self.att, dtype=np.float64)
        self.deff = np.asarray(self.deff, dtype=np.float64)
        self._index = {t: k for k, t in enumerate(self.teams)}

    @property
    def strength(self) -> np.ndarray:
        """Overall team strength: att + def (see sign convention in module
        docstring)."""
        return self.att + self.deff

    def _idx(self, team: str) -> int:
        try:
            return self._index[team]
        except KeyError:
            raise KeyError(
                f"team {team!r} not in fitted Dixon-Coles model "
                f"({len(self.teams)} teams; check spelling against "
                "results.csv team names)"
            ) from None

    def rates(self, home: str, away: str, neutral: bool) -> tuple[float, float]:
        i, j = self._idx(home), self._idx(away)
        h = 0.0 if neutral else 1.0
        lam_h = math.exp(self.mu + self.att[i] - self.deff[j] + self.home_adv * h)
        lam_a = math.exp(self.mu + self.att[j] - self.deff[i])
        return lam_h, lam_a

    def score_matrix(
        self,
        home: str,
        away: str,
        neutral: bool,
        max_goals: int = 10,
        lam_delta: tuple[float, float] = (0.0, 0.0),
    ) -> np.ndarray:
        """DC scoreline matrix. lam_delta additively shifts the (home, away)
        goal rates after fitting — used to inject the altitude adjustment for
        high-elevation venues. Default (0, 0) leaves the model untouched."""
        lam_h, lam_a = self.rates(home, away, neutral)
        lam_h = max(0.02, lam_h + lam_delta[0])
        lam_a = max(0.02, lam_a + lam_delta[1])
        goals = np.arange(max_goals + 1)
        log_fact = np.cumsum(np.log(np.maximum(goals, 1)))
        p_h = np.exp(goals * math.log(lam_h) - lam_h - log_fact)
        p_a = np.exp(goals * math.log(lam_a) - lam_a - log_fact)
        m = np.outer(p_h, p_a)
        m[0, 0] *= 1 - lam_h * lam_a * self.rho
        m[0, 1] *= 1 + lam_h * self.rho
        m[1, 0] *= 1 + lam_a * self.rho
        m[1, 1] *= 1 - self.rho
        np.clip(m, 0.0, None, out=m)
        return m / m.sum()

    def outcome_probs(
        self,
        home: str,
        away: str,
        neutral: bool,
        lam_delta: tuple[float, float] = (0.0, 0.0),
    ) -> tuple[float, float, float]:
        m = self.score_matrix(home, away, neutral, lam_delta=lam_delta)
        p_home = float(np.tril(m, -1).sum())
        p_draw = float(np.trace(m))
        p_away = float(np.triu(m, 1).sum())
        return p_home, p_draw, p_away

    def save(self, path: str | Path | None = None) -> Path:
        path = Path(path) if path is not None else _DEFAULT_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "teams": self.teams,
            "att": self.att.tolist(),
            "deff": self.deff.tolist(),
            "home_adv": self.home_adv,
            "rho": self.rho,
            "mu": self.mu,
            "n_train": self.n_train,
            "xi": self.xi,
            "nll": self.nll,
            "n_iter": self.n_iter,
            "n_excluded_matches": self.n_excluded_matches,
            "n_excluded_teams": self.n_excluded_teams,
        }
        path.write_text(json.dumps(payload))
        return path

    @classmethod
    def load(cls, path: str | Path | None = None) -> "DCModel":
        path = Path(path) if path is not None else _DEFAULT_PATH
        payload = json.loads(path.read_text())
        return cls(**payload)


def _prepare(
    results: pl.DataFrame | None = None,
    through: str | dt.date | None = None,
    xi: float = DEFAULT_XI,
) -> dict:
    """Build training arrays. Returns teams, index arrays, scores, weights,
    and exclusion counts."""
    if isinstance(through, str):
        through = dt.date.fromisoformat(through)
    df = results_mod.played(results).filter(pl.col("date") >= TRAIN_START)
    if through is not None:
        df = df.filter(pl.col("date") <= through)
    if df.height == 0:
        raise ValueError("no played matches in training window")
    cutoff = through if through is not None else df["date"].max()

    counts = (
        pl.concat([df["home_team"].rename("team"), df["away_team"].rename("team")])
        .value_counts()
        .filter(pl.col("count") >= MIN_MATCHES)
    )
    teams = sorted(counts["team"].to_list())
    n_all_teams = pl.concat(
        [df["home_team"].rename("team"), df["away_team"].rename("team")]
    ).n_unique()
    kept = df.filter(
        pl.col("home_team").is_in(teams) & pl.col("away_team").is_in(teams)
    )

    index = {t: k for k, t in enumerate(teams)}
    days = (
        kept.select((pl.lit(cutoff) - pl.col("date")).dt.total_days())
        .to_series()
        .to_numpy()
        .astype(np.float64)
    )
    return {
        "teams": teams,
        "hi": np.array([index[t] for t in kept["home_team"]], dtype=np.intp),
        "ai": np.array([index[t] for t in kept["away_team"]], dtype=np.intp),
        "x": kept["home_score"].to_numpy().astype(np.float64),
        "y": kept["away_score"].to_numpy().astype(np.float64),
        "h": (~kept["neutral"]).cast(pl.Float64).to_numpy(),
        "w": np.exp(-xi * days),
        "n_excluded_matches": df.height - kept.height,
        "n_excluded_teams": n_all_teams - len(teams),
    }


def _unpack(theta: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    att_free = theta[: n - 1]
    def_free = theta[n - 1 : 2 * n - 2]
    att = np.append(att_free, -att_free.sum())
    deff = np.append(def_free, -def_free.sum())
    home_adv, rho, mu = theta[-3], theta[-2], theta[-1]
    return att, deff, home_adv, rho, mu


def _tau_masks(x: np.ndarray, y: np.ndarray):
    return (
        (x == 0) & (y == 0),
        (x == 0) & (y == 1),
        (x == 1) & (y == 0),
        (x == 1) & (y == 1),
    )


def weighted_nll(
    att: np.ndarray,
    deff: np.ndarray,
    home_adv: float,
    rho: float,
    mu: float,
    *,
    hi: np.ndarray,
    ai: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    h: np.ndarray,
    w: np.ndarray,
) -> float:
    """Weighted negative log-likelihood (log-factorial constant dropped)."""
    lam_h = np.exp(mu + att[hi] - deff[ai] + home_adv * h)
    lam_a = np.exp(mu + att[ai] - deff[hi])
    ll = x * np.log(lam_h) - lam_h + y * np.log(lam_a) - lam_a
    m00, m01, m10, m11 = _tau_masks(x, y)
    tau = np.ones_like(lam_h)
    tau[m00] = 1 - lam_h[m00] * lam_a[m00] * rho
    tau[m01] = 1 + lam_h[m01] * rho
    tau[m10] = 1 + lam_a[m10] * rho
    tau[m11] = 1 - rho
    ll += np.log(np.maximum(tau, _TAU_FLOOR))
    return float(-(w * ll).sum())


def _nll_and_grad(theta: np.ndarray, n: int, hi, ai, x, y, h, w):
    att, deff, home_adv, rho, mu = _unpack(theta, n)
    lam_h = np.exp(mu + att[hi] - deff[ai] + home_adv * h)
    lam_a = np.exp(mu + att[ai] - deff[hi])

    m00, m01, m10, m11 = _tau_masks(x, y)
    tau = np.ones_like(lam_h)
    tau[m00] = 1 - lam_h[m00] * lam_a[m00] * rho
    tau[m01] = 1 + lam_h[m01] * rho
    tau[m10] = 1 + lam_a[m10] * rho
    tau[m11] = 1 - rho
    tau_c = np.maximum(tau, _TAU_FLOOR)
    inv = np.where(tau > _TAU_FLOOR, 1.0 / tau_c, 0.0)

    ll = x * np.log(lam_h) - lam_h + y * np.log(lam_a) - lam_a + np.log(tau_c)
    nll = -(w * ll).sum()

    t_lh = np.zeros_like(lam_h)
    t_la = np.zeros_like(lam_h)
    t_rho = np.zeros_like(lam_h)
    t_lh[m00] = -lam_a[m00] * rho * inv[m00]
    t_la[m00] = -lam_h[m00] * rho * inv[m00]
    t_rho[m00] = -lam_h[m00] * lam_a[m00] * inv[m00]
    t_lh[m01] = rho * inv[m01]
    t_rho[m01] = lam_h[m01] * inv[m01]
    t_la[m10] = rho * inv[m10]
    t_rho[m10] = lam_a[m10] * inv[m10]
    t_rho[m11] = -inv[m11]

    gh = w * (x - lam_h + lam_h * t_lh)
    ga = w * (y - lam_a + lam_a * t_la)

    g_att = np.bincount(hi, gh, n) + np.bincount(ai, ga, n)
    g_def = -np.bincount(ai, gh, n) - np.bincount(hi, ga, n)
    grad = np.concatenate(
        [
            g_att[:-1] - g_att[-1],
            g_def[:-1] - g_def[-1],
            [(gh * h).sum(), (w * t_rho).sum(), (gh + ga).sum()],
        ]
    )
    return nll, -grad


def fit(
    results: pl.DataFrame | None = None,
    through: str | dt.date | None = None,
    xi: float = DEFAULT_XI,
) -> DCModel:
    data = _prepare(results, through, xi)
    teams = data["teams"]
    n = len(teams)
    args = (n, data["hi"], data["ai"], data["x"], data["y"], data["h"], data["w"])

    theta0 = np.zeros(2 * n + 1)
    theta0[-3] = 0.3
    theta0[-2] = -0.05
    theta0[-1] = math.log(max(data["y"].mean(), 0.1))
    bounds = [(None, None)] * (2 * n - 2) + [(-2.0, 2.0), (-0.5, 0.45), (-3.0, 3.0)]

    res = minimize(
        _nll_and_grad,
        theta0,
        args=args,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 5000, "maxfun": 20000},
    )
    if not res.success:
        raise RuntimeError(f"Dixon-Coles fit did not converge: {res.message}")

    att, deff, home_adv, rho, mu = _unpack(res.x, n)
    return DCModel(
        teams=teams,
        att=att,
        deff=deff,
        home_adv=float(home_adv),
        rho=float(rho),
        mu=float(mu),
        n_train=len(data["x"]),
        xi=xi,
        nll=float(res.fun),
        n_iter=int(res.nit),
        n_excluded_matches=data["n_excluded_matches"],
        n_excluded_teams=data["n_excluded_teams"],
    )

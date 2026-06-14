"""EventSimModel: a continuous-time, discrete-event match simulator.

One match is forward-simulated minute-by-minute as a piecewise-constant-rate
(Gillespie / piecewise-exponential) process. Goals are the only events that move
the scoreline; rates are re-evaluated whenever the state changes. Monte-Carlo over
M paths gives (pH, pD, pA), so the model is a drop-in probs(home, away, neutral)
callable for octopaul.eval.ablation.

NESTING (the falsification gate). The instantaneous home-goal hazard is

    lambda_home(t) = base_home * g(d) * eta_home

  base_home = exp(mu + att_i - def_j + home_adv*h) / 90   -- DC's own per-minute
              rate, taken verbatim from a fitted DCModel (no new team params),
  g(d)      = state multiplier indexed by current goal diff (5 buckets, g[level]=1),
  eta_home  ~ Gamma(phi, 1/phi), drawn once per match, shared across the match,
              independent per team (the overdispersion frailty; mean 1, var 1/phi).

When phi = inf (eta == 1) and g == 1 everywhere, the per-minute hazard is a
constant base rate and the goal count over 90 (or 120) minutes is
Binomial(N, base/N)-distributed in the discrete sim, which -> Poisson(base*minutes)
as the step count N grows. That Poisson marginal IS Dixon-Coles (Wolfram-verified
Binomial(N, lam/N) -> Poisson to ~1e-6). So the E0 configuration of this model
reproduces DC up to MC noise -- the harness checks this as the sign-off that the
engine is built correctly.

OVERDISPERSION (E1). Turning on the Gamma frailty mixes the Poisson rate into the
NegBinomial marginal with var/mean = 1 + base/phi (Wolfram-verified), moving mass
into the upset tail. This is the recommended mechanism.

STATE DEPENDENCE (E2). Turning on g(d) makes the home and away counts coupled and
state-dependent. On the only available calibration data the sign is reversed vs the
"park the bus" thesis, so E2 is retained purely as an ablation rung.

EXTRA TIME / SHOOTOUTS. Knockout matches simulate to 120'. Per the project's
outcome rules (scripts/backtest.py) a match still level after extra time is a DRAW
(the shootout is not modelled and counts as a draw), so no penalty mechanism is
needed: the tally of the 120' scoreline already yields the correct outcome label.

Determinism. Each call seeds a numpy Generator from (base_seed, home, away) so the
same fixture always gives the same probabilities, and so the ablation rungs E0..E2
can share common random numbers (CRN) -- the seed is independent of which dynamic
terms are on, making paired differences measure the mechanism, not MC jitter.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from octopaul.engine.calibration import DIFF_BUCKETS, LEVEL_BUCKET, diff_bucket
from octopaul.models.dixon_coles import DCModel

# Discretization: minutes per simulated step. The thinning sim is exact in the
# continuous limit; on a fine grid the per-step goal prob is base*dt << 1 and the
# Poisson nesting holds to MC tolerance. dt = 1 minute over 90' gives N=90 steps,
# base/N ~ 0.015, more than fine enough (Binomial(90, .015) vs Poisson err < 1e-3).
_DT = 1.0
_REGULATION_MIN = 90.0
_EXTRA_TIME_MIN = 120.0
# Hazards are floored to avoid log/exp blowups; goals re-evaluate g each step.
_MIN_RATE = 1e-9


@dataclass(frozen=True)
class StateMultipliers:
    """Goal-difference state multipliers g(d), in DIFF_BUCKETS order, g[level]=1.

    `disabled()` returns the all-ones (DC-nesting) configuration.
    """

    g: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.g) != len(DIFF_BUCKETS):
            raise ValueError(
                f"expected {len(DIFF_BUCKETS)} multipliers, got {len(self.g)}"
            )
        if abs(self.g[LEVEL_BUCKET] - 1.0) > 1e-9:
            raise ValueError("g(level) must equal 1.0 (the normalization anchor)")

    @classmethod
    def disabled(cls) -> "StateMultipliers":
        return cls(tuple(1.0 for _ in DIFF_BUCKETS))

    @property
    def is_disabled(self) -> bool:
        return all(abs(x - 1.0) < 1e-12 for x in self.g)


@dataclass(frozen=True)
class EngineParams:
    """All dynamic parameters layered on top of a frozen DCModel.

    phi   : Gamma frailty shape; math.inf disables overdispersion (eta == 1).
    state : g(d) multipliers; disabled() recovers DC.
    n_paths : Monte-Carlo paths per match.
    extra_time : if True, simulate knockouts to 120'.
    """

    phi: float = math.inf
    state: StateMultipliers = field(default_factory=StateMultipliers.disabled)
    n_paths: int = 20_000
    extra_time: bool = False

    @property
    def frailty_on(self) -> bool:
        return math.isfinite(self.phi)


def _seed_for(base_seed: int, home: str, away: str) -> int:
    """Deterministic per-fixture seed, independent of which mechanisms are on."""
    h = hash((base_seed, home, away)) & 0xFFFFFFFF
    return int(h)


def _simulate_counts(
    base_h: float,
    base_a: float,
    g: np.ndarray,
    phi: float,
    minutes: float,
    n_paths: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized piecewise-exponential sim over all paths simultaneously.

    Returns (home_goals, away_goals) arrays of length n_paths. Each minute step is
    one increment of a non-homogeneous Poisson process: the per-team goal count in
    the step is Poisson(rate * dt) with rate = base * g(current diff) * eta. Drawing
    a Poisson increment (rather than a Bernoulli) keeps the marginal an exact
    Poisson(base*minutes) when g and eta are constant -- no one-goal-per-minute cap,
    so the DC nesting holds even for high-scoring fixtures. eta is drawn once per
    path (the match-level frailty).
    """
    n_steps = int(round(minutes / _DT))

    if math.isfinite(phi):
        # eta ~ Gamma(shape=phi, scale=1/phi): mean 1, var 1/phi. Independent teams.
        eta_h = rng.gamma(shape=phi, scale=1.0 / phi, size=n_paths)
        eta_a = rng.gamma(shape=phi, scale=1.0 / phi, size=n_paths)
    else:
        eta_h = np.ones(n_paths)
        eta_a = np.ones(n_paths)

    bh = np.maximum(base_h * eta_h, _MIN_RATE)
    ba = np.maximum(base_a * eta_a, _MIN_RATE)

    gh = np.zeros(n_paths, dtype=np.int64)  # home goals so far
    ga = np.zeros(n_paths, dtype=np.int64)  # away goals so far

    g_disabled = bool(np.all(g == 1.0))
    if g_disabled:
        # State-independent: the whole-match count is one Poisson draw per team
        # (sum of independent per-minute Poissons), exact and fast.
        gh = rng.poisson(bh * minutes)
        ga = rng.poisson(ba * minutes)
        return gh.astype(np.int64), ga.astype(np.int64)

    for _ in range(n_steps):
        d = gh - ga  # home-perspective goal diff per path
        # Bucket each path; home uses g(d), away uses g(-d).
        rate_h = bh * g[_bucket_vec(d)]
        rate_a = ba * g[_bucket_vec(-d)]
        # Poisson increment over this minute (no one-goal-per-step cap).
        gh += rng.poisson(rate_h * _DT)
        ga += rng.poisson(rate_a * _DT)

    return gh, ga


_BUCKET_LOOKUP = np.array([diff_bucket(d) for d in range(-50, 51)], dtype=np.int64)
_BUCKET_OFFSET = 50


def _bucket_vec(d: np.ndarray) -> np.ndarray:
    """Vectorized diff -> bucket index, clipping extreme blowout diffs."""
    idx = np.clip(d + _BUCKET_OFFSET, 0, len(_BUCKET_LOOKUP) - 1)
    return _BUCKET_LOOKUP[idx]


@dataclass
class EventSimModel:
    """Frozen DC base rates + dynamic engine params -> Monte-Carlo 1X2 probs.

    The DCModel supplies team strengths and the home advantage; the engine adds
    only the frailty phi and state multipliers g(d). Use `.probs(home, away,
    neutral)` as the ablation callable, or `.score_distribution(...)` for the full
    simulated scoreline tally.
    """

    dc: DCModel
    params: EngineParams = field(default_factory=EngineParams)
    base_seed: int = 0

    def base_rates(self, home: str, away: str, neutral: bool) -> tuple[float, float]:
        """DC's per-MATCH rates converted to per-minute base hazards."""
        lam_h, lam_a = self.dc.rates(home, away, neutral)
        return lam_h / _REGULATION_MIN, lam_a / _REGULATION_MIN

    def _minutes(self, knockout: bool) -> float:
        return _EXTRA_TIME_MIN if (knockout and self.params.extra_time) else _REGULATION_MIN

    def score_distribution(
        self, home: str, away: str, neutral: bool, knockout: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        """Simulated (home_goals, away_goals) arrays over n_paths paths."""
        base_h, base_a = self.base_rates(home, away, neutral)
        g = np.asarray(self.params.state.g, dtype=np.float64)
        rng = np.random.default_rng(_seed_for(self.base_seed, home, away))
        return _simulate_counts(
            base_h,
            base_a,
            g,
            self.params.phi,
            self._minutes(knockout),
            self.params.n_paths,
            rng,
        )

    def probs(
        self, home: str, away: str, neutral: bool, knockout: bool = False
    ) -> tuple[float, float, float]:
        """(pH, pD, pA) from the simulated scoreline tally.

        The signature is (home, away, neutral) so it plugs straight into the
        ablation harness; `knockout` is an extra keyword the backtest can pass to
        switch on extra time. A 120'-level match is a draw, matching the project's
        outcome rules (no shootout modelling needed)."""
        gh, ga = self.score_distribution(home, away, neutral, knockout=knockout)
        n = len(gh)
        p_home = float(np.count_nonzero(gh > ga)) / n
        p_away = float(np.count_nonzero(gh < ga)) / n
        p_draw = 1.0 - p_home - p_away
        return p_home, p_draw, p_away

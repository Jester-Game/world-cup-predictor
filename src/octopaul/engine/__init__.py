"""Continuous-time, discrete-event match-simulation engine for octopaul.

The thesis (Wolfram-verified, see module docstrings) is that a *constant*-rate
event simulator is just Dixon-Coles in disguise: Binomial(N, lambda/N) -> Poisson
as N -> inf, so any fixed per-possession scoring rate reproduces DC's marginal to
~1e-6 and cannot beat it. DC has two structural blind spots this engine targets:

1. OVERDISPERSION. DC forces var = mean per team-match (Poisson). The martj42
   results data (2015+, n=21,982 team-matches) has var/mean = 1.65. A match-level
   Gamma(phi, 1/phi) frailty mixes the Poisson rate into a NegBinomial marginal
   with var/mean = 1 + lambda/phi (Wolfram-verified), moving mass into exactly the
   upset tail DC cannot reach. This is the defensible edge.

2. GAME-STATE DEPENDENCE (the "park the bus" thesis). DC's two goal counts are
   independent and static. The engine *can* express state-dependent rates g(d),
   but on the only calibration data available (StatsBomb WC2018+2022) the headline
   sign is FALSIFIED: leaders score *faster* per minute, not slower, and the
   signal is a match-time confound. E2 (state multipliers) is therefore retained
   only as an honest ablation rung whose verdict the harness adjudicates; the
   recommended model is the overdispersion-only E1.

Public API:
    EventSimModel  -- the simulator; .probs(home, away, neutral) -> (pH, pD, pA),
                      a drop-in callable for octopaul.eval.ablation.
"""

from octopaul.engine.event_sim import (
    EngineParams,
    EventSimModel,
    StateMultipliers,
)

__all__ = ["EventSimModel", "EngineParams", "StateMultipliers"]

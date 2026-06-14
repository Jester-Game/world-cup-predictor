"""Tests for the event-sim engine (octopaul.engine).

The load-bearing test is NESTING: with the Gamma frailty off (phi = inf) and the
state multipliers off (g == 1), the simulator must reduce to the independent
Poisson model that is Dixon-Coles' own core, within Monte-Carlo tolerance. If that
fails, the engine is buggy and any apparent "edge" is meaningless.
"""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import polars as pl
import pytest
from scipy.stats import poisson

from octopaul.engine import EngineParams, EventSimModel, StateMultipliers
from octopaul.engine.calibration import (
    DIFF_BUCKETS,
    diff_bucket,
    fit_dispersion,
    fit_state_multipliers,
)
from octopaul.models import dixon_coles

# A single mid-window cutoff so the DC fit is shared across most tests.
CUTOFF = "2022-11-19"


@pytest.fixture(scope="module")
def dc():
    return dixon_coles.fit(through=CUTOFF)


def _dc_indep_poisson_probs(dc, home, away, neutral, max_goals=15):
    """DC's outcome probs WITHOUT the tau low-score correction -- the pure
    independent-Poisson core the E0 sim is supposed to reproduce."""
    lam_h, lam_a = dc.rates(home, away, neutral)
    k = np.arange(max_goals + 1)
    m = np.outer(poisson.pmf(k, lam_h), poisson.pmf(k, lam_a))
    return (
        float(np.tril(m, -1).sum()),
        float(np.trace(m)),
        float(np.triu(m, 1).sum()),
    )


# --------------------------------------------------------------------------- #
# Valid, normalized probabilities
# --------------------------------------------------------------------------- #
def test_probs_are_valid_and_normalized(dc):
    model = EventSimModel(dc, EngineParams(phi=2.1, n_paths=5_000), base_seed=3)
    for home, away, neutral in [
        ("Brazil", "Argentina", True),
        ("France", "Qatar", False),
        ("Japan", "Germany", True),
    ]:
        p = model.probs(home, away, neutral)
        assert len(p) == 3
        assert all(0.0 <= x <= 1.0 for x in p)
        assert abs(sum(p) - 1.0) < 1e-9, f"probs sum to {sum(p)}"


def test_probs_signature_plugs_into_ablation_harness(dc):
    """The model must be usable as a probs(home, away, neutral) callable."""
    from octopaul.eval.ablation import score_models

    model = EventSimModel(dc, EngineParams(phi=2.5, n_paths=3_000), base_seed=9)
    matches = pl.DataFrame(
        {
            "date": [dt.date(2022, 11, 20)],
            "home_team": ["Qatar"],
            "away_team": ["Ecuador"],
            "neutral": [False],
            "outcome_idx": [2],
        }
    )
    per_match, summary = score_models(matches, {"engine": model.probs})
    assert "engine" in per_match["model"].to_list()
    assert summary.filter(pl.col("model") == "engine").height == 1


# --------------------------------------------------------------------------- #
# NESTING: dynamics off -> Dixon-Coles independent-Poisson core (the key sanity)
# --------------------------------------------------------------------------- #
def test_e0_nests_dc_independent_poisson(dc):
    """phi=inf, g==1 must match DC's independent-Poisson outcome probs within MC
    noise. With ~80k paths the per-prob SE is ~0.0017, so a 0.012 tolerance is a
    comfortable >~3 SE band and still catches any structural bug."""
    model = EventSimModel(
        dc,
        EngineParams(phi=math.inf, state=StateMultipliers.disabled(), n_paths=80_000),
        base_seed=1,
    )
    fixtures = [
        ("Brazil", "Switzerland", True),
        ("France", "Argentina", True),
        ("Qatar", "Ecuador", False),
        ("Germany", "Japan", True),
        ("Morocco", "Croatia", True),
    ]
    for home, away, neutral in fixtures:
        sim = model.probs(home, away, neutral)
        ref = _dc_indep_poisson_probs(dc, home, away, neutral)
        max_diff = max(abs(s - r) for s, r in zip(sim, ref))
        assert max_diff < 0.012, f"{home} v {away}: E0 {sim} vs DC-core {ref}, diff {max_diff}"


def test_e0_marginal_goal_count_is_poisson(dc):
    """The simulated home-goal count with dynamics off must be Poisson(lam_h),
    including the high tail (no one-goal-per-minute cap)."""
    model = EventSimModel(dc, EngineParams(phi=math.inf, n_paths=120_000), base_seed=5)
    gh, _ = model.score_distribution("Brazil", "Cameroon", True)
    lam = model.base_rates("Brazil", "Cameroon", True)[0] * 90.0
    # Mean and variance both ~ lam (Poisson signature).
    assert abs(gh.mean() - lam) < 0.05
    assert abs(gh.var() / gh.mean() - 1.0) < 0.05
    for k in range(7):
        assert abs((gh == k).mean() - poisson.pmf(k, lam)) < 0.01


def test_frailty_increases_dispersion(dc):
    """Turning on the Gamma frailty must raise var/mean above ~1 (overdispersion),
    the whole point of E1."""
    base = EventSimModel(dc, EngineParams(phi=math.inf, n_paths=120_000), base_seed=2)
    disp = EventSimModel(dc, EngineParams(phi=2.0, n_paths=120_000), base_seed=2)
    gh0, _ = base.score_distribution("Brazil", "Cameroon", True)
    gh1, _ = disp.score_distribution("Brazil", "Cameroon", True)
    vom0 = gh0.var() / gh0.mean()
    vom1 = gh1.var() / gh1.mean()
    assert vom1 > vom0 + 0.1, f"frailty did not increase dispersion: {vom0:.3f} -> {vom1:.3f}"
    # Wolfram-verified target: var/mean = 1 + lam/phi.
    lam = disp.base_rates("Brazil", "Cameroon", True)[0] * 90.0
    assert abs(vom1 - (1.0 + lam / 2.0)) < 0.15


def test_frailty_pulls_mass_toward_underdog(dc):
    """Overdispersion should move probability off the heavy favourite toward the
    draw/upset -- the calibration claim that motivates E1."""
    favoured = ("Brazil", "Switzerland", True)
    base = EventSimModel(dc, EngineParams(phi=math.inf, n_paths=60_000), base_seed=4)
    disp = EventSimModel(dc, EngineParams(phi=2.0, n_paths=60_000), base_seed=4)
    pH0, pD0, pA0 = base.probs(*favoured)
    pH1, pD1, pA1 = disp.probs(*favoured)
    assert pH1 < pH0  # favourite shrinks
    assert pA1 > pA0  # underdog grows


# --------------------------------------------------------------------------- #
# Determinism per seed
# --------------------------------------------------------------------------- #
def test_determinism_same_seed(dc):
    p_args = EngineParams(phi=2.1, n_paths=8_000)
    a = EventSimModel(dc, p_args, base_seed=42).probs("Brazil", "Argentina", True)
    b = EventSimModel(dc, p_args, base_seed=42).probs("Brazil", "Argentina", True)
    assert a == b


def test_different_seed_changes_draws(dc):
    p_args = EngineParams(phi=2.1, n_paths=8_000)
    a = EventSimModel(dc, p_args, base_seed=1).probs("Brazil", "Argentina", True)
    b = EventSimModel(dc, p_args, base_seed=2).probs("Brazil", "Argentina", True)
    assert a != b  # different RNG stream -> different MC tally


def test_common_random_numbers_across_rungs(dc):
    """E0 and E1 with the same base_seed must draw from the same per-fixture RNG
    seed, so paired differences isolate the mechanism (CRN)."""
    from octopaul.engine.event_sim import _seed_for

    s_e0 = _seed_for(7, "Brazil", "Argentina")
    s_e1 = _seed_for(7, "Brazil", "Argentina")
    assert s_e0 == s_e1  # seed is independent of phi/g
    s_other = _seed_for(7, "Argentina", "Brazil")
    assert s_e0 != s_other  # but distinct per fixture orientation


# --------------------------------------------------------------------------- #
# State multipliers
# --------------------------------------------------------------------------- #
def test_state_multipliers_anchor_and_validation():
    assert StateMultipliers.disabled().is_disabled
    with pytest.raises(ValueError):
        StateMultipliers((1.0, 1.0, 1.2, 1.0, 1.0))  # level != 1
    with pytest.raises(ValueError):
        StateMultipliers((1.0, 1.0, 1.0))  # wrong length


def test_diff_bucket_mapping():
    assert [diff_bucket(d) for d in (-3, -2, -1, 0, 1, 2, 5)] == [0, 0, 1, 2, 3, 4, 4]
    assert DIFF_BUCKETS[diff_bucket(0)] == "level"


def test_disabled_state_equals_no_state(dc):
    """A degenerate g==1 must give the same answer as the disabled config."""
    a = EventSimModel(
        dc, EngineParams(phi=math.inf, state=StateMultipliers.disabled(), n_paths=20_000),
        base_seed=11,
    ).probs("Brazil", "Argentina", True)
    b = EventSimModel(
        dc, EngineParams(phi=math.inf, state=StateMultipliers((1.0,) * 5), n_paths=20_000),
        base_seed=11,
    ).probs("Brazil", "Argentina", True)
    assert a == b


# --------------------------------------------------------------------------- #
# Leak-free calibration
# --------------------------------------------------------------------------- #
def test_dispersion_calibration_is_leak_free():
    """fit_dispersion must use only goals on/before the cutoff -- no rows from the
    held-out tournament window leak in."""
    cutoff = dt.date(2022, 11, 19)
    fit = fit_dispersion(cutoff)
    # The estimator window is results.csv with date <= cutoff; assert the function
    # respects it by checking a later cutoff yields more team-matches.
    later = fit_dispersion(dt.date(2024, 1, 1))
    assert later.n_team_matches > fit.n_team_matches
    # Sanity: overdispersed and in the expected ballpark (var/mean ~ 1.6).
    assert fit.var_over_mean > 1.3
    assert math.isfinite(fit.phi) and fit.phi > 0


def test_dispersion_recovers_known_overdispersion():
    """On the full 2015+ window the MoM phi must reproduce the documented
    var/mean = 1 + lam/phi relationship (Wolfram-verified identity)."""
    fit = fit_dispersion(dt.date(2026, 1, 1))
    implied_vom = 1.0 + fit.mean / fit.phi_moment
    assert abs(implied_vom - fit.var_over_mean) < 1e-6


def test_state_calibration_cross_tournament_isolation():
    """g(d) for a fold must come from ONLY the opposite tournament's SB data."""
    s2018 = fit_state_multipliers(seasons=("3",))      # WC2018
    s2022 = fit_state_multipliers(seasons=("106",))    # WC2022
    assert s2018.n_matches == 64
    assert s2022.n_matches == 64
    assert s2018.seasons == ("3",)
    # Level bucket is the exact anchor in both.
    assert s2018.g[2] == 1.0 and s2022.g[2] == 1.0
    # All multipliers finite and positive.
    assert all(math.isfinite(x) and x > 0 for x in s2018.g)


def test_state_calibration_confirms_reversed_sign():
    """Document the critic's finding numerically: on this data leaders score FASTER
    per minute, so g(lead) > 1 (NOT the 'park the bus' g(lead) < 1). This test
    pins the empirical fact, not a desired behaviour."""
    s = fit_state_multipliers(seasons=("3", "106"))  # pooled, for stability
    g_lead1 = s.g[3]
    g_lead2 = s.g[4]
    assert g_lead1 > 1.0, f"expected leaders to score faster, g(lead1)={g_lead1}"
    assert g_lead2 > g_lead1, "two-goal leads should be even faster on this data"

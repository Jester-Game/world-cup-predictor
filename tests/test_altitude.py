"""Altitude adjustment: climb-only formula + DC lambda-delta integration."""

import numpy as np

from octopaul.features.venue import altitude_goal_delta


def test_sea_level_venue_is_zero():
    # No climb for either team -> no adjustment at all.
    assert altitude_goal_delta(50, 50, 50) == (0.0, 0.0)
    assert altitude_goal_delta(2240, 50, 50) == (0.0, 0.0)  # descending is NOT penalised


def test_lowland_visitor_at_altitude_penalised():
    # Home adapted (lives at 2240), away climbs from sea level -> favours home.
    dh, da = altitude_goal_delta(2240, 50, 2240)
    assert dh > 0 and da < 0
    assert dh == -da  # symmetric split
    # magnitude ~ 0.084 * 2.19 / 2
    assert abs(dh - 0.084 * 2.19 / 2) < 1e-6


def test_altitude_adapted_visitor_gains():
    # Away team (Bogota 2640) barely climbs to a 2240 venue; home (sea level)
    # climbs the full 2.19 km -> favours the away (adapted) side.
    dh, da = altitude_goal_delta(50, 2640, 2240)
    assert da > 0 and dh < 0


def test_dc_lambda_delta_shifts_outcome(tmp_path):
    from octopaul.models import dixon_coles

    dc = dixon_coles.fit()
    teams = dc.teams[:2]
    base = dc.outcome_probs(teams[0], teams[1], neutral=True)
    adj = dc.outcome_probs(teams[0], teams[1], neutral=True, lam_delta=(0.3, -0.3))
    assert adj[0] > base[0]  # boosting home rate raises home win prob
    # zero delta is identical to no delta
    assert dc.outcome_probs(teams[0], teams[1], neutral=True, lam_delta=(0.0, 0.0)) == base
    m0 = dc.score_matrix(teams[0], teams[1], neutral=True)
    m1 = dc.score_matrix(teams[0], teams[1], neutral=True, lam_delta=(0.0, 0.0))
    assert np.array_equal(m0, m1)

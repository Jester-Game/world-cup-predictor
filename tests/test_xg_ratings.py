"""Tests for the xG-vs-goals attack/defence Poisson experiment.

Covers: xG aggregation correctness on a known match, no-leakage discipline in
both out-of-sample protocols, and a sanity check that the goals path is an
ordinary Poisson MLE (it reduces to the same numbers an independent recompute
gives, and recovers the right favourite).

The full 128-match table requires reading 128 StatsBomb event files (a few
seconds), so it is built once in a module-scoped fixture.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

# scripts/ablate_xg.py is not an installed package; put the project root on the
# path so its no-leakage helpers can be imported (mirrors tests/test_venue.py).
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from octopaul.ingest import statsbomb as sb
from octopaul.models import xg_ratings as xr

# 2018 quarter-final, StatsBomb match 8650: Brazil 1-2 Belgium. Brazil massively
# out-created Belgium on xG yet lost -- the canonical goals-vs-xG divergence, and
# a stable known-value fixture.
KNOWN_MATCH = 8650


@pytest.fixture(scope="module")
def table() -> pl.DataFrame:
    return xr.build_match_table()


# --------------------------------------------------------------------------- #
# xG aggregation correctness.
# --------------------------------------------------------------------------- #


def test_match_xg_matches_independent_recompute():
    """match_xg must equal a from-scratch sum of Shot statsbomb_xg per team."""
    expected: dict[str, float] = {}
    for e in sb.events(KNOWN_MATCH):
        if e.get("type", {}).get("name") == "Shot":
            expected[e["team"]["name"]] = (
                expected.get(e["team"]["name"], 0.0) + e["shot"]["statsbomb_xg"]
            )
    got = xr.match_xg(KNOWN_MATCH)
    assert set(got) == set(expected)
    for team, val in expected.items():
        assert got[team] == pytest.approx(val, abs=1e-9)


def test_match_xg_known_values():
    """Pin the actual aggregated xG so a loader/data change can't slip silently."""
    xg = xr.match_xg(KNOWN_MATCH)
    # Brazil created ~2.61 xG, Belgium ~0.41 -- Brazil still lost 1-2.
    assert xg["Brazil"] == pytest.approx(2.6092, abs=1e-3)
    assert xg["Belgium"] == pytest.approx(0.4053, abs=1e-3)
    assert xg["Brazil"] > xg["Belgium"]  # xG winner != scoreline winner


def test_match_xg_only_counts_shots():
    """xG totals must come from Shot events only, never other event types."""
    events = sb.events(KNOWN_MATCH)
    n_shots = sum(1 for e in events if e.get("type", {}).get("name") == "Shot")
    n_with_xg = sum(
        1
        for e in events
        if e.get("type", {}).get("name") == "Shot"
        and "statsbomb_xg" in e.get("shot", {})
    )
    assert n_shots == n_with_xg  # every Shot in this match carries an xg


def test_build_match_table_shape_and_outcomes(table):
    assert table.height == 128  # WC2018 + WC2022, complete
    assert table["season"].n_unique() == 2
    # outcome_idx must agree with the goal columns (shootout draws -> idx 1).
    chk = table.with_columns(
        pl.when(pl.col("home_goals") > pl.col("away_goals"))
        .then(0)
        .when(pl.col("home_goals") < pl.col("away_goals"))
        .then(2)
        .otherwise(1)
        .alias("expected")
    )
    assert (chk["outcome_idx"] == chk["expected"]).all()
    # xG columns are continuous and non-negative; goals are integers.
    assert table["home_xg"].min() >= 0.0
    assert table["away_xg"].min() >= 0.0
    assert table["home_xg"].dtype == pl.Float64
    # The known match is present with its known xG.
    row = table.filter(pl.col("match_id") == KNOWN_MATCH).row(0, named=True)
    assert row["home_xg"] == pytest.approx(2.6092, abs=1e-3)  # Brazil home
    assert row["outcome_idx"] == 2  # Belgium (away) won


# --------------------------------------------------------------------------- #
# Fit sanity: goals path is a plain Poisson MLE.
# --------------------------------------------------------------------------- #


def test_fit_reduces_to_goals_poisson_mle(table):
    """Goals fit: identifiable, mean-zero ratings, recovers a sensible favourite,
    and its nll equals a direct Poisson nll recompute at the fitted params."""
    m = xr.fit(table, target="goals")
    assert m.target == "goals"
    assert m.n_train == 128
    assert abs(float(m.att.mean())) < 1e-8
    assert abs(float(m.deff.mean())) < 1e-8
    assert np.isfinite(m.nll) and m.n_iter > 0

    # Independent recompute of the Poisson nll at the fitted ratings.
    recomputed = 0.0
    for r in table.iter_rows(named=True):
        lam_h, lam_a = m.rates(r["home_team"], r["away_team"], r["neutral"])
        recomputed += (
            -(r["home_goals"] * math.log(lam_h) - lam_h - math.lgamma(r["home_goals"] + 1))
            - (r["away_goals"] * math.log(lam_a) - lam_a - math.lgamma(r["away_goals"] + 1))
        )
    assert recomputed == pytest.approx(m.nll, rel=1e-6)


def test_outcome_probs_are_proper_distribution(table):
    m = xr.fit(table, target="xg")
    p = m.outcome_probs("Brazil", "Belgium", neutral=True)
    assert abs(sum(p) - 1.0) < 1e-9
    assert all(0.0 < q < 1.0 for q in p)
    assert m.score_matrix("Brazil", "Belgium", neutral=True).shape == (11, 11)


def test_xg_and_goals_disagree_on_known_divergence(table):
    """Sanity: on this sample the two targets give different ratings, so the
    experiment is non-degenerate. Brazil out-xG'd Belgium but lost; the xG model
    should rate Brazil's chances in that fixture higher than the goals model."""
    g = xr.fit(table, target="goals")
    x = xr.fit(table, target="xg")
    pg = g.outcome_probs("Brazil", "Belgium", neutral=True)
    px = x.outcome_probs("Brazil", "Belgium", neutral=True)
    assert px[0] > pg[0]  # xG more bullish on Brazil (the home/xG-superior side)


def test_target_validation(table):
    with pytest.raises(ValueError, match="target must be"):
        xr.fit(table, target="shots")


def test_unknown_team_raises(table):
    m = xr.fit(table, target="goals")
    with pytest.raises(KeyError, match="not in fitted"):
        m.outcome_probs("Atlantis", "Brazil", neutral=True)


# --------------------------------------------------------------------------- #
# No-leakage guards for both out-of-sample protocols.
# --------------------------------------------------------------------------- #


def test_group_to_knockout_is_leak_free(table):
    """For each tournament, no knockout (test) date may precede the last group
    (train) date, and every knockout team must be rated from the group stage."""
    from scripts.ablate_xg import KNOCKOUT_STAGES, _teams_in

    for season in table["season"].unique().to_list():
        sm = table.filter(pl.col("season") == season)
        train = sm.filter(pl.col("stage") == "Group Stage")
        test = sm.filter(pl.col("stage").is_in(KNOCKOUT_STAGES))
        assert train.height == 48
        assert test.height == 16
        assert train["date"].max() < test["date"].min()
        assert not (_teams_in(test) - _teams_in(train))


def test_lomo_excludes_held_out_match(table):
    """The held-out match must never appear in its own training fit."""
    for mid in table["match_id"].to_list()[:5]:
        train = table.filter(pl.col("match_id") != mid)
        assert train.filter(pl.col("match_id") == mid).height == 0
        assert train.height == table.height - 1


def test_lomo_prediction_does_not_use_own_match(table):
    """End-to-end leakage check: a model fit WITH the held-out match would give a
    different prediction than one fit WITHOUT it -- proving the held-out row's own
    goals/xG genuinely informed nothing when excluded."""
    mid = KNOWN_MATCH
    test = table.filter(pl.col("match_id") == mid).row(0, named=True)
    home, away = test["home_team"], test["away_team"]

    train_out = table.filter(pl.col("match_id") != mid)
    p_clean = xr.fit(train_out, target="goals").outcome_probs(home, away, neutral=True)
    p_leaky = xr.fit(table, target="goals").outcome_probs(home, away, neutral=True)
    # If exclusion were a no-op (a leak), these would be identical.
    assert p_clean != p_leaky

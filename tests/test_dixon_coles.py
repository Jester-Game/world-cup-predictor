"""Dixon-Coles model tests. Fitting on the full dataset takes <5 s thanks to
the analytic gradient, so the module-scoped fixture fits the real thing once.

The independent-Poisson comparison zeroes rho on otherwise identical fitted
parameters (the nested rho=0 model), rather than refitting; this isolates the
contribution of the low-score correction itself.
"""

import numpy as np
import pytest

from octopaul.models import dixon_coles as dc


@pytest.fixture(scope="module")
def model() -> dc.DCModel:
    return dc.fit()


def test_score_matrix_sums_to_one(model):
    m = model.score_matrix("Brazil", "Argentina", neutral=True)
    assert m.shape == (11, 11)
    assert m.min() >= 0.0
    assert abs(m.sum() - 1.0) < 1e-9


def test_outcome_probs_sum_to_one(model):
    p = model.outcome_probs("France", "Germany", neutral=False)
    assert abs(sum(p) - 1.0) < 1e-9
    assert all(0.0 < q < 1.0 for q in p)


def test_rho_in_range(model):
    assert -1.0 < model.rho < 0.5


def test_beats_independent_poisson(model):
    data = dc._prepare()
    arrays = {k: data[k] for k in ("hi", "ai", "x", "y", "h", "w")}
    full = dc.weighted_nll(
        model.att, model.deff, model.home_adv, model.rho, model.mu, **arrays
    )
    indep = dc.weighted_nll(
        model.att, model.deff, model.home_adv, 0.0, model.mu, **arrays
    )
    assert full < indep


def test_strong_beats_weak_on_neutral(model):
    strong = model.teams[int(np.argmax(model.strength))]
    weak = model.teams[int(np.argmin(model.strength))]
    p_home, _, _ = model.outcome_probs(strong, weak, neutral=True)
    assert p_home > 0.7


def test_unknown_team_raises_keyerror(model):
    with pytest.raises(KeyError, match="not in fitted"):
        model.score_matrix("Atlantis", "Brazil", neutral=True)
    with pytest.raises(KeyError, match="not in fitted"):
        model.outcome_probs("Brazil", "Atlantis", neutral=True)


def test_identifiability_and_fit_metadata(model):
    assert abs(model.att.mean()) < 1e-8
    assert abs(model.deff.mean()) < 1e-8
    assert model.n_train > 10_000
    assert model.n_excluded_teams > 0
    assert model.n_excluded_matches > 0
    assert 0.0 < model.home_adv < 1.0
    assert np.isfinite(model.nll)
    assert model.n_iter > 0


def test_save_load_roundtrip(model, tmp_path):
    path = model.save(tmp_path / "dc.json")
    loaded = dc.DCModel.load(path)
    assert loaded.teams == model.teams
    np.testing.assert_allclose(loaded.att, model.att)
    np.testing.assert_allclose(loaded.deff, model.deff)
    assert loaded.rho == model.rho
    assert loaded.outcome_probs("France", "Germany", neutral=True) == (
        model.outcome_probs("France", "Germany", neutral=True)
    )

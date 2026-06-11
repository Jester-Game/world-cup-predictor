"""names.py mapping + run_predictions.py simulation invariants."""

import importlib.util
from pathlib import Path

import polars as pl
import pytest

from octopaul.tournament import names

POWERHOUSES = {
    "Spain", "Argentina", "France", "England", "Brazil",
    "Portugal", "Germany", "Netherlands", "Colombia",
}


def _load_script():
    path = Path(__file__).parents[1] / "scripts" / "run_predictions.py"
    spec = importlib.util.spec_from_file_location("run_predictions", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_wc_team_map_resolves_all_48():
    mapping = names.wc_team_map()
    assert len(mapping) == 48
    assert mapping["USA"] == "United States"
    assert mapping["Bosnia & Herzegovina"] == "Bosnia and Herzegovina"
    assert mapping["Brazil"] == "Brazil"


def test_wc_team_map_raises_listing_unresolved():
    fake = pl.DataFrame({"team": ["Brazil", "Atlantis", "Wakanda"]})
    with pytest.raises(ValueError, match=r"Atlantis.*Wakanda"):
        names.wc_team_map(schedule_teams=fake)


def test_group_teams_structure():
    groups = names.group_teams()
    assert sorted(groups) == list("ABCDEFGHIJKL")
    all_teams = [t for ts in groups.values() for t in ts]
    assert len(all_teams) == 48 and len(set(all_teams)) == 48
    assert "United States" in groups["D"]


@pytest.fixture(scope="module")
def sim_run():
    rp = _load_script()
    inputs = rp.load_inputs()
    counts = rp.simulate(inputs, 500, seed=7)
    return rp, inputs, counts, 500


def test_simulation_probability_invariants(sim_run):
    rp, _, counts, n = sim_run
    probs = rp.tournament_probs(counts, n)
    rp.sanity_check(probs)
    assert probs.height == 48
    assert abs(probs["p_champion"].sum() - 1.0) < 1e-9
    assert probs["team"][0] in POWERHOUSES
    hosts = probs.filter(pl.col("team").is_in(["United States", "Mexico", "Canada"]))
    assert hosts["p_advance_r32"].min() > 0.3


def test_simulation_deterministic_per_seed(sim_run):
    rp, inputs, counts, n = sim_run
    again = rp.simulate(inputs, n, seed=7)
    assert again == counts
    other = rp.simulate(inputs, n, seed=8)
    assert other != counts


def test_sanity_check_rejects_violations(sim_run):
    rp, _, counts, n = sim_run
    probs = rp.tournament_probs(counts, n)
    broken = probs.with_columns(pl.lit(1.5).alias("p_champion"))
    with pytest.raises(ValueError):
        rp.sanity_check(broken)
    non_monotone = probs.with_columns(pl.col("p_champion").alias("p_sf") * 0)
    with pytest.raises(ValueError):
        rp.sanity_check(non_monotone)


def test_upcoming_match_probs(sim_run):
    rp, inputs, _, _ = sim_run
    up = rp.upcoming_match_probs(inputs)
    assert up.height > 0
    assert up.columns == [
        "date", "home", "away", "dc_p_home", "dc_p_draw", "dc_p_away", "elo_p_home_win"
    ]
    sums = up.select(
        (pl.col("dc_p_home") + pl.col("dc_p_draw") + pl.col("dc_p_away"))
    ).to_series()
    assert ((sums - 1.0).abs() < 1e-9).all()
    span = (up["date"].max() - up["date"].min()).days
    assert span <= 2

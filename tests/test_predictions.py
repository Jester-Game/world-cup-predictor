"""names.py mapping + run_predictions.py simulation invariants."""

import importlib.util
import re
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from octopaul.tournament import names

SCORELINES_RE = re.compile(r"^\d+-\d+:\d+\.\d%(\|\d+-\d+:\d+\.\d%){2}$")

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


def test_to_martj42_external_feed_variants():
    """ESPN / FIFA-official spellings resolve to martj42 names."""
    assert names.to_martj42("Czechia") == "Czech Republic"
    assert names.to_martj42("USA") == "United States"
    assert names.to_martj42("Türkiye") == "Turkey"
    assert names.to_martj42("Korea Republic") == "South Korea"
    assert names.to_martj42("Côte d'Ivoire") == "Ivory Coast"
    assert names.to_martj42("IR Iran") == "Iran"
    assert names.to_martj42("Cabo Verde") == "Cape Verde"
    assert names.to_martj42("Congo DR") == "DR Congo"
    # already-martj42 names pass through untouched
    assert names.to_martj42("South Korea") == "South Korea"
    assert names.to_martj42("Scotland") == "Scotland"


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


def test_every_world_cup_team_has_a_flag():
    """No entry should render without a flag."""
    for team in (t for ts in names.group_teams().values() for t in ts):
        assert names.flag(team), f"missing flag for {team}"
        assert names.flagged(team).endswith(team)


def test_flag_specific_cases():
    assert names.flag("France") == "\U0001F1EB\U0001F1F7"  # regional indicators F R
    assert names.flag("United States") == "\U0001F1FA\U0001F1F8"
    assert names.flag("England").startswith("\U0001F3F4")  # subdivision tag flag
    assert names.flag("Scotland").startswith("\U0001F3F4")
    assert names.flag("Nowhere") == ""
    assert names.flagged("Nowhere") == "Nowhere"  # no flag, bare name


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
    # Different seeds must disagree while any randomness remains. Once every
    # group game is played and every knockout winner is pinned, the simulation
    # is fully determined and seeds legitimately agree.
    undecided = any(f["hg"] is None for f in inputs["group_fixtures"]) or any(
        pair not in inputs["ko_winners_by_pair"] for pair in inputs["ko_no_by_pair"]
    )
    other = rp.simulate(inputs, n, seed=8)
    if undecided:
        assert other != counts
    else:
        assert other == counts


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
    assert up.columns == [
        "date", "home", "away", "dc_p_home", "dc_p_draw", "dc_p_away",
        "p_adv_home", "p_adv_away", "elo_expected_score", "top_scorelines", "p_over_2_5",
    ]
    if up.height == 0:
        # Tournament over: nothing left to forecast, empty frame with the
        # right schema is the correct answer.
        assert all(f["hg"] is not None for f in inputs["group_fixtures"])
        assert all(p in inputs["ko_winners_by_pair"] for p in inputs["ko_no_by_pair"])
        return
    sums = up.select(
        (pl.col("dc_p_home") + pl.col("dc_p_draw") + pl.col("dc_p_away"))
    ).to_series()
    assert ((sums - 1.0).abs() < 1e-9).all()
    # Knockout advance probabilities, where present, fold the draw in and sum to 1.
    adv = up.filter(pl.col("p_adv_home").is_not_null())
    if adv.height:
        adv_sums = (adv["p_adv_home"] + adv["p_adv_away"] - 1.0).abs()
        assert (adv_sums < 1e-9).all()
        assert adv["p_adv_home"].min() >= 0.0 and adv["p_adv_home"].max() <= 1.0
    # Group stage covers a 72h window; knockouts post the full determined slate
    # (one round spans ~4 days, plus at most the next round's settled slots).
    span = (up["date"].max() - up["date"].min()).days
    assert span <= 8
    assert all(SCORELINES_RE.match(s) for s in up["top_scorelines"].to_list())
    assert up["p_over_2_5"].min() >= 0.0 and up["p_over_2_5"].max() <= 1.0


def test_top_scorelines_format_and_order():
    rp = _load_script()
    m = np.full((11, 11), 1e-6)
    m[1, 0], m[2, 0], m[1, 1] = 0.154, 0.151, 0.101
    out = rp.top_scorelines(m)
    assert out == "1-0:15.4%|2-0:15.1%|1-1:10.1%"
    assert SCORELINES_RE.match(out)


def test_top_scorelines_deterministic_tiebreak():
    rp = _load_script()
    m = np.zeros((11, 11))
    m[0, 1] = m[1, 0] = m[2, 2] = 0.2  # exact ties -> flattened order
    assert rp.top_scorelines(m) == "0-1:20.0%|1-0:20.0%|2-2:20.0%"


def test_p_over_2_5():
    rp = _load_script()
    m = np.zeros((11, 11))
    m[0, 0], m[1, 1], m[2, 1], m[3, 2] = 0.4, 0.3, 0.2, 0.1  # totals 0,2,3,5
    assert abs(rp.p_over(m, 2.5) - 0.3) < 1e-12

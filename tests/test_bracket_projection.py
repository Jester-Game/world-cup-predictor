"""Bracket projection: per-slot occupancy frequencies from the simulation."""

import importlib.util
from collections import Counter
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "run_predictions", Path(__file__).parents[1] / "scripts" / "run_predictions.py"
)
rp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rp)


def test_round_names_map_correctly():
    assert rp._round_name(73) == "Round of 32"
    assert rp._round_name(88) == "Round of 32"
    assert rp._round_name(96) == "Round of 16"
    assert rp._round_name(100) == "Quarter-final"
    assert rp._round_name(102) == "Semi-final"
    assert rp._round_name(104) == "Final"


def test_project_bracket_shape_and_probabilities():
    slot_app = {
        73: [Counter({"South Korea": 55, "Mexico": 25, "Czechia": 20}),
             Counter({"Canada": 46, "Switzerland": 54})],
        104: [Counter({"Argentina": 30}), Counter({"Spain": 20, "Brazil": 50})],
    }
    proj = rp.project_bracket(slot_app, n_sims=100, top=3)
    assert [p["match"] for p in proj] == [73, 104]
    m73 = proj[0]
    assert m73["round"] == "Round of 32"
    assert m73["side_a"][0] == {"team": "South Korea", "p": 0.55}
    # probabilities are frequencies / n_sims, in [0, 1]
    for slot in proj:
        for side in (slot["side_a"], slot["side_b"]):
            assert all(0.0 <= o["p"] <= 1.0 for o in side)
    # top=3 cap respected; sorted by frequency descending
    assert len(m73["side_a"]) == 3
    assert m73["side_a"][0]["p"] >= m73["side_a"][1]["p"]


def test_simulate_slot_tracking_is_optional_and_consistent():
    """Passing slot_app must not change the returned stage counts."""
    inputs = rp.load_inputs()
    from collections import Counter as C

    template = rp.bracket.knockout_template()
    slot_app = {no: [C(), C()] for no in template if no != 103}
    counts_a = rp.simulate(inputs, 800, 7)
    counts_b = rp.simulate(inputs, 800, 7, slot_app=slot_app)
    assert counts_a == counts_b  # deterministic; tracking is side-effect-free
    # every R32 slot saw exactly n_sims occupants per side
    total_side_a = sum(slot_app[73][0].values())
    assert total_side_a == 800

"""Tournament structure tests — the highest-stakes correctness module.

Covers: schedule ground-truth assertions, FIFA tiebreaker unit cases (incl.
3-way head-to-head), the full C(12,8)=495 third-place allocation space on both
the official Annexe C path and the backtracking fallback, and a 500-iteration
property test over random group outcomes driving the bracket to the final.
"""

from collections import Counter
from itertools import combinations

import numpy as np
import polars as pl
import pytest

from octopaul.ingest.schedule import load_groups, load_matches
from octopaul.tournament import bracket
from octopaul.tournament.bracket import (
    GROUPS,
    ThirdSlot,
    advance,
    allocate_thirds,
    knockout_template,
    participants,
    rank_third_place,
    resolve_r32,
    third_place_slots,
)
from octopaul.tournament.groups import group_table, rank_key, settle_group


def _record(team, points=0, gd=0, gf=0):
    ga = gf - gd
    return bracket.TeamRecord(team, 3, 0, 0, 0, gf, ga, gd, points)


# --- schedule ground truth -------------------------------------------------


def test_schedule_is_104_matches_with_expected_rounds():
    m = load_matches()
    assert m.height == 104
    rounds = m["round"].to_list()
    assert all(r.startswith("Matchday") for r in rounds[:72])
    assert rounds[72:88] == ["Round of 32"] * 16
    assert rounds[88:96] == ["Round of 16"] * 8
    assert rounds[96:100] == ["Quarter-final"] * 4
    assert rounds[100:102] == ["Semi-final"] * 2
    assert rounds[102] == "Match for third place"
    assert rounds[103] == "Final"
    groups = m["group"].to_list()
    assert all(g is not None for g in groups[:72])
    assert all(g is None for g in groups[72:])


def test_each_group_has_six_matches_full_round_robin():
    m = load_matches().head(72)
    for group, sub in m.group_by("group"):
        pairs = {frozenset(p) for p in zip(sub["team1"], sub["team2"])}
        teams = set(sub["team1"]) | set(sub["team2"])
        assert sub.height == 6, group
        assert len(pairs) == 6, group
        assert len(teams) == 4, group
    assert m["group"].n_unique() == 12


def test_r32_seeds_cover_all_winners_and_runners_up_once():
    labels = [lab for no in range(73, 89) for lab in knockout_template()[no]]
    winners = [lab for lab in labels if lab[0] == "1"]
    seconds = [lab for lab in labels if lab[0] == "2"]
    thirds = [lab for lab in labels if lab[0] == "3"]
    assert sorted(winners) == [f"1{g}" for g in GROUPS]
    assert sorted(seconds) == [f"2{g}" for g in GROUPS]
    assert len(thirds) == 8


def test_third_place_slots_match_schedule():
    slots = third_place_slots()
    assert [s.match_no for s in slots] == [74, 77, 79, 80, 81, 82, 85, 87]
    assert sorted(s.seed_group for s in slots) == list("ABDEGIKL")
    for s in slots:
        assert len(s.allowed) == 5
        assert s.allowed <= set(GROUPS)
    assert sum((Counter(s.allowed) for s in slots), Counter()).total() == 40


def test_knockout_references_chain_to_final():
    template = knockout_template()
    refs = Counter()
    for no in range(89, 105):
        for lab in template[no]:
            assert lab[0] in "WL"
            refs[(lab[0], int(lab[1:]))] += 1
    assert all(refs[("W", no)] == 1 for no in range(73, 101))
    assert refs[("W", 101)] == 1 and refs[("W", 102)] == 1
    assert refs[("L", 101)] == 1 and refs[("L", 102)] == 1
    assert template[103] == ("L101", "L102")
    assert template[104] == ("W101", "W102")


# --- tiebreakers -----------------------------------------------------------

RNG = lambda seed=0: np.random.default_rng(seed)  # noqa: E731


def test_points_then_gd_then_gf():
    results = [
        ("A", "B", 2, 0),
        ("A", "C", 2, 0),
        ("A", "D", 0, 1),
        ("B", "C", 3, 1),
        ("B", "D", 1, 0),
        ("C", "D", 4, 0),
    ]
    ranked = settle_group(results, ["A", "B", "C", "D"], RNG())
    table = group_table(results, ["A", "B", "C", "D"])
    assert [rank_key(r) for r in ranked] == sorted(
        (rank_key(r) for r in table.values()), reverse=True
    )
    assert [r.team for r in ranked] == ["A", "B", "C", "D"]  # A 6pts +3, B 6pts +1, C 3pts 0, D 3pts -4


def test_gd_breaks_equal_points():
    results = [
        ("A", "B", 1, 0),
        ("B", "A", 3, 0),  # generic: pairs may repeat, settle is order-agnostic
    ]
    ranked = settle_group(results, ["A", "B"], RNG())
    assert [r.team for r in ranked] == ["B", "A"]


def test_gf_breaks_equal_points_and_gd():
    results = [
        ("A", "C", 3, 2),
        ("B", "D", 1, 0),
        ("A", "D", 0, 0),
        ("B", "C", 0, 0),
        ("A", "B", 0, 0),
        ("C", "D", 0, 0),
    ]
    ranked = settle_group(results, ["A", "B", "C", "D"], RNG())
    assert [r.team for r in ranked][:2] == ["A", "B"]  # both 5 pts +1, GF 3 vs 1


def test_head_to_head_breaks_two_way_tie():
    # A and B both finish 6 pts, GF 4, GA 3: head-to-head (A beat B) decides.
    results = [
        ("A", "B", 1, 0),
        ("D", "A", 2, 1),
        ("A", "C", 2, 1),
        ("B", "D", 2, 1),
        ("B", "C", 2, 1),
        ("C", "D", 0, 0),
    ]
    ranked = settle_group(results, ["A", "B", "C", "D"], RNG())
    assert [r.team for r in ranked] == ["A", "B", "D", "C"]


def test_three_way_head_to_head_gd_decides():
    # A, B, C all 6 pts, +2 GD, 5 GF overall; head-to-head GD: A +1, B 0, C -1.
    results = [
        ("A", "B", 3, 1),
        ("B", "C", 2, 0),
        ("C", "A", 1, 0),
        ("A", "D", 2, 1),
        ("B", "D", 2, 0),
        ("C", "D", 4, 1),
    ]
    ranked = settle_group(results, ["A", "B", "C", "D"], RNG())
    assert [r.team for r in ranked] == ["A", "B", "C", "D"]


def test_h2h_outranks_overall_gd_on_equal_points():
    # W 6 pts +9 overall GD vs X 6 pts +1, but X beat W: Article 13 step 1
    # ranks X above W regardless of overall goal difference.
    results = [
        ("X", "W", 1, 0),
        ("W", "Y", 5, 0),
        ("W", "Z", 5, 0),
        ("X", "Y", 1, 0),
        ("Z", "X", 1, 0),
        ("Y", "Z", 0, 0),
    ]
    ranked = settle_group(results, ["W", "X", "Y", "Z"], RNG())
    assert [r.team for r in ranked] == ["X", "W", "Z", "Y"]


def test_h2h_reapplied_to_narrowing_subset():
    # A, B, C all 6 pts. H2H among the trio leaves every team on 3 pts, GD 0;
    # GF drops A (1) below B and C (2 each). Step 2 re-applies h2h to {B, C}
    # only: B beat C, so B finishes above C even though C's overall GD (+4)
    # dwarfs B's (+1).
    results = [
        ("A", "B", 1, 0),
        ("B", "C", 2, 1),
        ("C", "A", 1, 0),
        ("A", "D", 2, 0),
        ("B", "D", 1, 0),
        ("C", "D", 4, 0),
    ]
    ranked = settle_group(results, ["A", "B", "C", "D"], RNG())
    assert [r.team for r in ranked] == ["B", "C", "A", "D"]


def test_h2h_deadlock_falls_to_overall_gd():
    # Perfect h2h cycle among A, B, C (re-application cannot separate); the
    # regulations then fall to overall goal difference: A +3, B +2, C +1.
    results = [
        ("A", "B", 1, 0),
        ("B", "C", 1, 0),
        ("C", "A", 1, 0),
        ("A", "D", 3, 0),
        ("B", "D", 2, 0),
        ("C", "D", 1, 0),
    ]
    ranked = settle_group(results, ["A", "B", "C", "D"], RNG())
    assert [r.team for r in ranked] == ["A", "B", "C", "D"]


def test_three_way_cycle_falls_to_rng():
    # Perfect cycle: identical overall AND head-to-head stats for A, B, C.
    results = [
        ("A", "B", 1, 0),
        ("B", "C", 1, 0),
        ("C", "A", 1, 0),
        ("A", "D", 2, 0),
        ("B", "D", 2, 0),
        ("C", "D", 2, 0),
    ]
    teams = ["A", "B", "C", "D"]
    first = [r.team for r in settle_group(results, teams, RNG(7))]
    again = [r.team for r in settle_group(results, teams, RNG(7))]
    assert first == again
    assert sorted(first[:3]) == ["A", "B", "C"] and first[3] == "D"
    orders = {tuple(r.team for r in settle_group(results, teams, RNG(s))) for s in range(20)}
    assert len(orders) > 1


def test_all_draws_is_reproducible_permutation():
    results = [(a, b, 0, 0) for a, b in combinations("ABCD", 2)]
    teams = list("ABCD")
    ranked = [r.team for r in settle_group(results, teams, RNG(3))]
    assert sorted(ranked) == teams
    assert ranked == [r.team for r in settle_group(results, teams, RNG(3))]


def test_settle_group_rejects_bad_input():
    with pytest.raises(ValueError):
        settle_group([("A", "X", 1, 0)], ["A", "B"], RNG())
    with pytest.raises(ValueError):
        settle_group([("A", "B", -1, 0)], ["A", "B"], RNG())
    with pytest.raises(ValueError):
        settle_group([], ["A", "A"], RNG())
    with pytest.raises(ValueError):
        settle_group([("A", "A", 1, 0)], ["A", "B"], RNG())


# --- third-place ranking ---------------------------------------------------


def test_rank_third_place_orders_by_points_gd_gf():
    thirds = [
        ("A", _record("a", 4, 1, 3)),
        ("B", _record("b", 6, -1, 2)),
        ("C", _record("c", 4, 1, 4)),
        ("D", _record("d", 4, 2, 1)),
    ]
    ranked = rank_third_place(thirds, RNG())
    assert [g for g, _ in ranked] == ["B", "D", "C", "A"]


def test_rank_third_place_ties_use_rng_deterministically():
    thirds = [(g, _record(g.lower(), 3, 0, 2)) for g in GROUPS]
    first = [g for g, _ in rank_third_place(thirds, RNG(11))]
    assert first == [g for g, _ in rank_third_place(thirds, RNG(11))]
    assert sorted(first) == list(GROUPS)
    orders = {tuple(g for g, _ in rank_third_place(thirds, RNG(s))) for s in range(10)}
    assert len(orders) > 1


def test_rank_third_place_rejects_duplicate_group():
    thirds = [("A", _record("a")), ("A", _record("b"))]
    with pytest.raises(ValueError):
        rank_third_place(thirds, RNG())


# --- third-place allocation: all 495 combinations --------------------------


def _assert_valid_allocation(alloc, qualified, slots):
    assert sorted(alloc) == [s.match_no for s in sorted(slots)]
    assert sorted(alloc.values()) == sorted(qualified)
    by_no = {s.match_no: s for s in slots}
    for match_no, group in alloc.items():
        assert group in by_no[match_no].allowed, (match_no, group)


def test_official_annex_c_covers_all_495_combinations():
    combos = list(combinations(GROUPS, 8))
    assert len(combos) == 495
    for combo in combos:
        alloc = allocate_thirds(set(combo))
        _assert_valid_allocation(alloc, combo, third_place_slots())


def test_backtracking_fallback_covers_all_495_combinations():
    shuffled_slots = tuple(reversed(third_place_slots()))  # != official order
    assert shuffled_slots != third_place_slots()
    for combo in combinations(GROUPS, 8):
        alloc = allocate_thirds(set(combo), r32_slots=shuffled_slots)
        _assert_valid_allocation(alloc, combo, shuffled_slots)


def test_allocate_thirds_rejects_bad_input():
    with pytest.raises(ValueError):
        allocate_thirds(set("ABCDEFG"))  # 7 groups for 8 slots
    with pytest.raises(ValueError):
        allocate_thirds(list("AABCDEFG"))
    with pytest.raises(ValueError):
        allocate_thirds(set("AZ"), r32_slots=())
    infeasible = (
        ThirdSlot(1, "E", frozenset("A")),
        ThirdSlot(2, "I", frozenset("A")),
    )
    with pytest.raises(ValueError):
        allocate_thirds(["A", "B"], r32_slots=infeasible)


# --- full pipeline property test -------------------------------------------


def _simulate_groups(group_teams, rng):
    standings = {}
    for group, teams in group_teams.items():
        results = [
            (a, b, int(rng.integers(0, 5)), int(rng.integers(0, 5)))
            for a, b in combinations(teams, 2)
        ]
        standings[group] = settle_group(results, teams, rng)
    return standings


def _group_teams():
    g = load_groups()
    return {
        grp: g.filter(pl.col("group") == f"Group {grp}")["team"].to_list()
        for grp in GROUPS
    }


def test_property_500_random_tournaments_resolve_completely():
    group_teams = _group_teams()
    all_teams = {t for teams in group_teams.values() for t in teams}
    slots_by_no = {s.match_no: s for s in third_place_slots()}
    rng = np.random.default_rng(2026)

    for _ in range(500):
        standings = _simulate_groups(group_teams, rng)
        for ranking in standings.values():
            # Only points are guaranteed monotone: within a points tie the
            # official head-to-head criteria may reorder against overall GD/GF.
            pts = [r.points for r in ranking]
            assert pts == sorted(pts, reverse=True)

        r32 = resolve_r32(standings, rng)
        assert [no for no, _, _ in r32] == list(range(73, 89))
        teams32 = [t for _, t1, t2 in r32 for t in (t1, t2)]
        assert len(teams32) == 32 and len(set(teams32)) == 32

        winners = {standings[g][0].team for g in GROUPS}
        seconds = {standings[g][1].team for g in GROUPS}
        third_by_team = {standings[g][2].team: g for g in GROUPS}
        n_thirds = 0
        for no, t1, t2 in r32:
            assert t1 in winners or t1 in seconds
            if no in slots_by_no:
                assert third_by_team[t2] in slots_by_no[no].allowed
                n_thirds += 1
            else:
                assert t2 in winners or t2 in seconds
        assert n_thirds == 8

        r32_teams = {no: (t1, t2) for no, t1, t2 in r32}
        results: dict[int, str] = {}
        for no in range(73, 105):
            t1, t2 = participants(no, r32_teams, results)
            results = advance(results, no, t1 if rng.random() < 0.5 else t2, r32_teams)
        assert len(results) == 32
        assert results[104] in all_teams
        sf_losers = {
            t
            for sf in (101, 102)
            for t in participants(sf, r32_teams, results)
            if t != results[sf]
        }
        assert set(participants(103, r32_teams, results)) == sf_losers
        assert set(participants(104, r32_teams, results)) == {results[101], results[102]}


def test_resolve_r32_is_deterministic_per_seed():
    group_teams = _group_teams()
    sim = _simulate_groups(group_teams, np.random.default_rng(42))
    a = resolve_r32(sim, np.random.default_rng(1))
    b = resolve_r32(sim, np.random.default_rng(1))
    assert a == b


def test_resolve_r32_rejects_malformed_standings():
    group_teams = _group_teams()
    standings = _simulate_groups(group_teams, np.random.default_rng(0))
    with pytest.raises(ValueError):
        resolve_r32({k: v for k, v in standings.items() if k != "L"}, RNG())
    short = dict(standings)
    short["A"] = short["A"][:2]
    with pytest.raises(ValueError):
        resolve_r32(short, RNG())


# --- knockout chain errors --------------------------------------------------


def test_advance_validates_winner_and_replay():
    r32_teams = {no: (f"t{no}a", f"t{no}b") for no in range(73, 89)}
    results = advance({}, 73, "t73a", r32_teams)
    with pytest.raises(ValueError):
        advance(results, 73, "t73b", r32_teams)
    with pytest.raises(ValueError):
        advance(results, 74, "t73a", r32_teams)
    with pytest.raises(ValueError):
        participants(89, r32_teams, results)  # match 77 undecided
    with pytest.raises(ValueError):
        participants(72, r32_teams, results)

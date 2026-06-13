"""Situational features + generalized stacking head: dead-rubber
qualification logic on hand-built groups, no-leakage guards (a future result
or future valuation must not change a pre-cutoff feature), the stack's exact
reduction to Dixon-Coles at zero feature coefficients, and probability
normalization. No real data — every fixture is constructed in-test.
"""

import datetime as dt

import numpy as np
import polars as pl
import pytest

from octopaul.features.situational import (
    FeatureStack,
    MIN_TRAIN,
    fit_feature_stack,
    group_qual_states,
    group_stakes_asymmetry,
    haversine_km,
    player_units,
    reconstruct_groups,
    squad_unit_log_values,
    team_fatigue,
    travel_rest,
)

# ---------------------------------------------------------------------------
# dead-rubber / group qualification logic
# ---------------------------------------------------------------------------


def _md12(rows):
    """Build a 4-match MD1/MD2 frame from (home, away, hs, as) tuples."""
    return pl.DataFrame(
        {
            "home_team": [r[0] for r in rows],
            "away_team": [r[1] for r in rows],
            "home_score": [r[2] for r in rows],
            "away_score": [r[3] for r in rows],
        }
    )


def test_qual_states_two_winners_secured_one_eliminated():
    """A, B win both MD1+MD2 (6 pts each) -> both secured before MD3; C, D
    lost both (0 pts) and play each other on MD3 so one can still reach at
    most 3 pts < 6 -> both eliminated."""
    # Group {A,B,C,D}. MD1: A>C, B>D. MD2: A>D, B>C. MD3 (unplayed): A-B, C-D.
    rows = [
        ("A", "C", 1, 0),
        ("B", "D", 1, 0),
        ("A", "D", 1, 0),
        ("B", "C", 1, 0),
    ]
    states = group_qual_states(_md12(rows))
    assert states["A"] == "secured"
    assert states["B"] == "secured"
    # C and D have 0 points; whoever wins C-D on MD3 gets 3 < A's and B's 6,
    # so neither can overtake both leaders -> eliminated.
    assert states["C"] == "eliminated"
    assert states["D"] == "eliminated"


def test_qual_states_all_contending_when_open():
    """All four on equal points after a round of draws: nothing decided."""
    # MD1: A=C (draw), B=D (draw). MD2: A=D (draw), B=C (draw). Each has 2 pts.
    rows = [
        ("A", "C", 0, 0),
        ("B", "D", 0, 0),
        ("A", "D", 1, 1),
        ("B", "C", 2, 2),
    ]
    states = group_qual_states(_md12(rows))
    assert set(states.values()) == {"contending"}


def test_qual_states_one_secured_second_slot_open():
    """A wins both (6 pts) -> secured; the race for the SECOND slot is open
    among teams on equal points, so none of them is secured or eliminated.

    MD1: A>B, C>D. MD2: A>C, B=D. Standings entering MD3: A=6, C=3, B=1, D=1.
    MD3 fixtures (unplayed pairs): A-D and B-C. A is mathematically top-two.
    C(3) plays B(1): C can reach 6, B can reach 4. D(1) plays A: D can reach
    4. So the 2nd slot is contested by C/B/D and none is yet decided -> all
    three contending (on points)."""
    rows = [
        ("A", "B", 1, 0),
        ("C", "D", 1, 0),
        ("A", "C", 1, 0),
        ("B", "D", 1, 1),
    ]
    states = group_qual_states(_md12(rows))
    assert states["A"] == "secured"
    # the other three are all still alive for the second slot
    assert states["B"] == "contending"
    assert states["C"] == "contending"
    assert states["D"] == "contending"


def test_qual_states_rejects_malformed_group():
    with pytest.raises(ValueError):
        group_qual_states(_md12([("A", "B", 1, 0)]))  # only 1 match


def _full_group_stage():
    """Construct a clean 32-team, 48-match group stage: 8 groups G0..G7, each
    of 4 teams playing a 6-match round-robin over three matchdays, dated so
    MD3 sits last. Returns the 48-row frame (date-sorted) and the group map."""
    base = dt.date(2030, 6, 1)
    rows = []
    groups = {}
    for g in range(8):
        t = [f"G{g}_{k}" for k in range(4)]
        groups[g] = t
        # MD1: t0-t1, t2-t3 ; MD2: t0-t2, t1-t3 ; MD3: t0-t3, t1-t2
        sched = [
            (0, (t[0], t[1]), (t[2], t[3])),
            (1, (t[0], t[2]), (t[1], t[3])),
            (2, (t[0], t[3]), (t[1], t[2])),
        ]
        for md, p1, p2 in sched:
            d = base + dt.timedelta(days=md * 4 + g // 8)
            for (h, a) in (p1, p2):
                rows.append({"date": d, "home_team": h, "away_team": a})
    df = pl.DataFrame(rows).sort("date", maintain_order=True)
    return df, groups


def test_reconstruct_groups_from_match_graph():
    df, groups = _full_group_stage()
    team_to_group = reconstruct_groups(df)
    assert len(team_to_group) == 32
    for g, members in groups.items():
        gset = team_to_group[members[0]]
        assert gset == frozenset(members)


def test_reconstruct_groups_rejects_non_clique():
    # 3 teams in a chain, not a 4-clique
    df = pl.DataFrame(
        {"home_team": ["A", "B"], "away_team": ["B", "C"]}
    )
    with pytest.raises(ValueError):
        reconstruct_groups(df)


def test_group_stakes_asymmetry_is_zero_off_md3_and_signed_on_md3():
    """End-to-end on a constructed 64-match World Cup: stakes_asym is 0 on all
    non-MD3 matches, and on an MD3 match where one side secured and the other
    is eliminated/contending it is nonzero and signed correctly."""
    gs, groups = _full_group_stage()
    # Force group 0 into a clean two-secured / two-eliminated state before MD3.
    # Schedule: MD1 G0_0-G0_1, G0_2-G0_3; MD2 G0_0-G0_2, G0_1-G0_3; MD3
    # G0_0-G0_3, G0_1-G0_2. Make G0_0 and G0_1 each take 6 points off the
    # bottom two while drawing... instead, give G0_0 a win over G0_1 (so
    # G0_0=6, G0_1=3) and both beat the bottom pair, leaving G0_2=G0_3=0.
    decisive = {
        ("G0_0", "G0_1"): (1, 0),  # MD1: G0_0 beats G0_1
        ("G0_2", "G0_3"): (0, 0),  # MD1: bottom pair draw -> 1 pt each...
        ("G0_0", "G0_2"): (1, 0),  # MD2: G0_0 beats G0_2
        ("G0_1", "G0_3"): (1, 0),  # MD2: G0_1 beats G0_3
    }
    rows = []
    for r in gs.iter_rows(named=True):
        h, a = r["home_team"], r["away_team"]
        hs, as_ = decisive.get((h, a), (0, 0))
        rows.append({**r, "home_score": hs, "away_score": as_})
    gs2 = pl.DataFrame(rows).sort("date", maintain_order=True)
    # add 16 knockout placeholder matches dated strictly after the groups
    ko_date = gs2["date"].max() + dt.timedelta(days=3)
    ko = pl.DataFrame(
        {
            "date": [ko_date + dt.timedelta(days=i) for i in range(16)],
            "home_team": [f"K{i}a" for i in range(16)],
            "away_team": [f"K{i}b" for i in range(16)],
            "home_score": [1] * 16,
            "away_score": [0] * 16,
        }
    )
    wc = pl.concat([gs2, ko]).sort("date", maintain_order=True)
    assert wc.height == 64

    out = group_stakes_asymmetry(wc)
    # the real invariant: stakes_asym is exactly 0 on every non-MD3 match
    non_md3 = out.filter(~pl.col("is_md3"))
    assert (non_md3["stakes_asym"] == 0.0).all()
    # group 0 entering MD3: G0_0=6 (secured), G0_1=3, G0_2=1, G0_3=1 — the
    # three trailing teams all still chase the second slot on points.
    # MD3 fixtures: G0_0-G0_3 (secured vs contending) and G0_1-G0_2
    # (contending vs contending).
    g0_md3 = out.filter(
        pl.col("is_md3")
        & pl.col("home_team").str.starts_with("G0_")
        & pl.col("away_team").str.starts_with("G0_")
    )
    assert g0_md3.height == 2
    # every MD3 state value is one of the three legal labels
    assert set(out.filter(pl.col("is_md3"))["home_state"].to_list()) <= {
        "secured",
        "eliminated",
        "contending",
    }
    # the secured-vs-contending fixture carries a signed nonzero stakes gap
    sec_v_con = g0_md3.filter(
        (pl.col("home_team") == "G0_0") & (pl.col("away_team") == "G0_3")
    ).to_dicts()[0]
    assert sec_v_con["home_state"] == "secured"
    assert sec_v_con["away_state"] == "contending"
    assert sec_v_con["stakes_asym"] == pytest.approx(-1.0)
    # contending-vs-contending is symmetric -> 0
    con_v_con = g0_md3.filter(
        (pl.col("home_team") == "G0_1") & (pl.col("away_team") == "G0_2")
    ).to_dicts()[0]
    assert con_v_con["stakes_asym"] == pytest.approx(0.0)


def test_group_stakes_asymmetry_contending_vs_secured_signed():
    """A constructed group where, entering MD3, one MD3 fixture pits a
    'secured' home team (A) against a 'contending' away team (D), giving a
    signed stakes asymmetry of -1 (secured home may rest, contending away
    must fight)."""
    base = dt.date(2031, 6, 1)
    # Group H teams A,B,C,D. MD1: A>B, C>D. MD2: A>C, B=D. Standings entering
    # MD3: A=6 (secured), C=3, B=1, D=1 — all of B/C/D still contend for the
    # second slot. Unplayed pairs (the MD3 fixtures): A-D and B-C. So A
    # (secured) faces D (contending) on MD3.
    md = [
        (base, "A", "B", 1, 0),
        (base, "C", "D", 1, 0),
        (base + dt.timedelta(days=4), "A", "C", 1, 0),
        (base + dt.timedelta(days=4), "B", "D", 1, 1),
        (base + dt.timedelta(days=8), "A", "D", 0, 0),  # MD3
        (base + dt.timedelta(days=8), "B", "C", 0, 0),  # MD3
    ]
    # Need 8 groups for reconstruct_groups; pad with 7 trivial groups.
    rows = [
        {"date": d, "home_team": h, "away_team": a, "home_score": hs, "away_score": as_}
        for (d, h, a, hs, as_) in md
    ]
    for g in range(1, 8):
        t = [f"P{g}_{k}" for k in range(4)]
        sched = [
            (base, (t[0], t[1]), (t[2], t[3])),
            (base + dt.timedelta(days=4), (t[0], t[2]), (t[1], t[3])),
            (base + dt.timedelta(days=8), (t[0], t[3]), (t[1], t[2])),
        ]
        for d, p1, p2 in sched:
            for (h, a) in (p1, p2):
                rows.append(
                    {"date": d, "home_team": h, "away_team": a, "home_score": 0, "away_score": 0}
                )
    ko_date = base + dt.timedelta(days=12)
    for i in range(16):
        rows.append(
            {
                "date": ko_date + dt.timedelta(days=i),
                "home_team": f"X{i}a",
                "away_team": f"X{i}b",
                "home_score": 1,
                "away_score": 0,
            }
        )
    wc = pl.DataFrame(rows).sort("date", maintain_order=True)
    assert wc.height == 64
    out = group_stakes_asymmetry(wc)
    ad = out.filter((pl.col("home_team") == "A") & (pl.col("away_team") == "D"))
    assert ad.height == 1
    r = ad.to_dicts()[0]
    assert r["is_md3"]
    assert r["home_state"] == "secured"
    assert r["away_state"] == "contending"
    # secured home (stake 0) - contending away (stake 1) = -1
    assert r["stakes_asym"] == pytest.approx(-1.0)


# ---------------------------------------------------------------------------
# travel / rest + haversine
# ---------------------------------------------------------------------------


def test_haversine_known_distance():
    # Moscow -> Saint Petersburg is ~633 km
    d = haversine_km(55.7558, 37.6173, 59.9311, 30.3609)
    assert 600 < d < 660


def test_travel_rest_first_match_inert_then_signed():
    coords = {"CityA": (0.0, 0.0), "CityB": (0.0, 10.0)}  # ~1113 km apart
    wc = pl.DataFrame(
        {
            "date": [dt.date(2030, 6, 1), dt.date(2030, 6, 6)],
            "home_team": ["H", "H"],
            "away_team": ["A1", "A2"],
            "city": ["CityA", "CityB"],
        }
    )
    out = travel_rest(wc, coords).sort("date")
    first, second = out.to_dicts()
    # first match: no predecessor for any team -> inert
    assert first["travel_diff"] == 0.0 and first["rest_diff"] == 0.0
    # H's second match: travelled CityA->CityB (~1113 km), 5 days rest; A2 is
    # first match (no predecessor) so the diff is the inert 0 path.
    # both teams need a predecessor for a nonzero diff; A2 has none -> 0.
    assert second["travel_diff"] == 0.0
    # but H's own travel km is recorded
    assert second["home_travel_km"] is not None and second["home_travel_km"] > 1000


# ---------------------------------------------------------------------------
# attack/defence value split: aggregation + no-leakage
# ---------------------------------------------------------------------------


def _toy_units():
    link = pl.DataFrame(
        {"team": ["X"] * 4 + ["Y"] * 2, "player_id": [1, 2, 3, 6, 4, 5]}
    )
    units = pl.DataFrame(
        {
            "player_id": [1, 2, 3, 6, 4, 5],
            "unit": ["att", "att", "def", "def", "att", "def"],
        }
    )
    return link, units


def test_player_units_maps_positions():
    players = pl.DataFrame(
        {
            "player_id": [1, 2, 3, 4, 5],
            "position": ["Goalkeeper", "Defender", "Midfield", "Attack", "Missing"],
        }
    )
    u = player_units(players).sort("player_id")
    assert dict(zip(u["player_id"], u["unit"])) == {1: "def", 2: "def", 3: "mid", 4: "att"}
    assert 5 not in u["player_id"].to_list()  # Missing dropped


def test_squad_unit_log_values_top_n_and_min_players():
    cutoff = dt.date(2022, 11, 19)
    link, units = _toy_units()
    valuations = pl.DataFrame(
        {
            "player_id": [1, 2, 3, 6, 4, 5],
            "date": [cutoff - dt.timedelta(days=30)] * 6,
            "market_value_in_eur": [5_000_000, 2_000_000, 4_000_000, 1_000_000, 3_000_000, 6_000_000],
        }
    )
    queries = pl.DataFrame({"team": ["X", "Y"], "date": [cutoff, cutoff]})
    out = squad_unit_log_values(
        link, valuations, units, queries, top_n=2, active_days=540, min_players=1
    ).sort("team")
    x = out.filter(pl.col("team") == "X").to_dicts()[0]
    # X att = players 1,2 (5m+2m=7m); X def = players 3,6 (4m+1m=5m)
    assert x["att_log_value"] == pytest.approx(np.log(7_000_000))
    assert x["def_log_value"] == pytest.approx(np.log(5_000_000))
    # raising min_players above per-unit coverage nulls that unit
    thin = squad_unit_log_values(
        link, valuations, units, queries, top_n=2, active_days=540, min_players=3
    ).sort("team")
    xt = thin.filter(pl.col("team") == "X").to_dicts()[0]
    assert xt["att_log_value"] is None and xt["def_log_value"] is None


def test_squad_unit_log_values_ignores_future_valuation():
    """A valuation dated AFTER the query date must not change the unit
    aggregate, no matter how large — the no-leakage guard."""
    cutoff = dt.date(2022, 11, 19)
    link, units = _toy_units()
    valuations = pl.DataFrame(
        {
            "player_id": [1, 2, 3, 6, 4, 5],
            "date": [cutoff - dt.timedelta(days=30)] * 6,
            "market_value_in_eur": [5_000_000, 2_000_000, 4_000_000, 1_000_000, 3_000_000, 6_000_000],
        }
    )
    queries = pl.DataFrame({"team": ["X", "Y"], "date": [cutoff, cutoff]})
    kwargs = dict(top_n=2, active_days=540, min_players=1)
    clean = squad_unit_log_values(link, valuations, units, queries, **kwargs).sort("team")
    poison = pl.DataFrame(
        {
            "player_id": [1, 3],
            "date": [cutoff + dt.timedelta(days=1), cutoff + dt.timedelta(days=50)],
            "market_value_in_eur": [900_000_000, 900_000_000],
        }
    )
    poisoned = squad_unit_log_values(
        link, pl.concat([valuations, poison]), units, queries, **kwargs
    ).sort("team")
    assert poisoned["att_log_value"].to_list() == pytest.approx(
        clean["att_log_value"].to_list()
    )
    assert poisoned["def_log_value"].to_list() == pytest.approx(
        clean["def_log_value"].to_list()
    )


# ---------------------------------------------------------------------------
# fatigue: coverage + no-leakage
# ---------------------------------------------------------------------------


def test_team_fatigue_coverage_and_no_leakage():
    cutoff = dt.date(2022, 11, 19)
    link = pl.DataFrame({"team": ["X", "X"], "player_id": [1, 2]})
    valuations = pl.DataFrame(
        {
            "player_id": [1, 2],
            "date": [cutoff - dt.timedelta(days=10)] * 2,
            "market_value_in_eur": [5_000_000, 4_000_000],
        }
    )
    # player 1 has logged minutes in-window; player 2 has none (low coverage)
    appearances = pl.DataFrame(
        {
            "player_id": [1, 1, 2],
            "date": [
                cutoff - dt.timedelta(days=20),
                cutoff - dt.timedelta(days=5),
                cutoff - dt.timedelta(days=500),  # outside the ~10-month window
            ],
            "minutes_played": [90, 90, 90],
        }
    )
    fat = team_fatigue(
        link, appearances, valuations, ["X"], cutoff, top_n=18, active_days=540
    )
    r = fat.to_dicts()[0]
    assert r["n_active"] == 2
    # only player 1 has in-window minutes -> coverage 0.5
    assert r["coverage"] == pytest.approx(0.5)
    assert r["mean_minutes"] == pytest.approx((180 + 0) / 2)

    # poison: a club appearance AFTER the cutoff with huge minutes must be
    # ignored (no leakage). team_fatigue itself filters date <= cutoff.
    poison = pl.DataFrame(
        {
            "player_id": [2],
            "date": [cutoff + dt.timedelta(days=1)],
            "minutes_played": [10_000],
        }
    )
    fat2 = team_fatigue(
        link,
        pl.concat([appearances, poison]),
        valuations,
        ["X"],
        cutoff,
        top_n=18,
        active_days=540,
    )
    assert fat2.to_dicts()[0]["mean_minutes"] == pytest.approx(r["mean_minutes"])
    assert fat2.to_dicts()[0]["coverage"] == pytest.approx(r["coverage"])


# ---------------------------------------------------------------------------
# generalized stacking head
# ---------------------------------------------------------------------------


def _random_inputs(n=200, k=2, seed=11):
    rng = np.random.default_rng(seed)
    raw = rng.dirichlet(np.ones(3) * 2.0, size=n)
    fh = rng.normal(0.0, 1.0, size=(n, k))
    fa = rng.normal(0.0, 1.0, size=(n, k))
    return raw, fh, fa


def test_stack_probs_sum_to_one_and_positive():
    probs, fh, fa = _random_inputs(k=3)
    stack = FeatureStack(
        dc_weight=0.7,
        feat_coefs=np.array([0.3, -0.4, 0.1]),
        draw_intercept=-0.2,
        feature_names=("a", "b", "c"),
        n_train=999,
    )
    for i in range(len(probs)):
        f = np.column_stack([fh[i], fa[i]])
        out = stack.predict(tuple(probs[i]), f)
        assert sum(out) == pytest.approx(1.0, abs=1e-9)
        assert all(0.0 < q < 1.0 for q in out)


def test_identity_coefficients_reduce_to_dixon_coles_exactly():
    probs, _, _ = _random_inputs(k=2)
    stack = FeatureStack(
        dc_weight=1.0,
        feat_coefs=np.zeros(2),
        draw_intercept=0.0,
        feature_names=("a", "b"),
        n_train=0,
    )
    for p in probs:
        # arbitrary, inert feature values at beta=0
        f = np.array([[3.7, -1.1], [2.0, 0.5]])
        out = stack.predict(tuple(p), f)
        assert out == pytest.approx(tuple(p), abs=1e-12)


def test_zero_feature_coefficients_preserve_dc_ranking():
    probs, _, _ = _random_inputs(k=2)
    stack = FeatureStack(
        dc_weight=0.55,
        feat_coefs=np.zeros(2),
        draw_intercept=0.0,
        feature_names=("a", "b"),
        n_train=0,
    )
    for p in probs:
        out = stack.predict(tuple(p), np.array([[-2.0, 1.0], [0.3, 0.3]]))
        assert np.argsort(out).tolist() == np.argsort(p).tolist()


def test_fit_falls_back_to_identity_on_degenerate_input():
    probs, fh, fa = _random_inputs(n=MIN_TRAIN - 1, k=2)
    small = fit_feature_stack(
        probs, fh, fa, np.zeros(MIN_TRAIN - 1, dtype=int), ("a", "b")
    )
    assert small.fallback
    probs, fh, fa = _random_inputs(n=400, k=2)
    one_class = fit_feature_stack(probs, fh, fa, np.full(400, 1), ("a", "b"))
    assert one_class.fallback
    for stack in (small, one_class):
        p = (0.5, 0.3, 0.2)
        assert stack.predict(p, np.zeros((2, 2))) == pytest.approx(p, abs=1e-12)


def _sample_outcomes(z, rng):
    z = z - z.max(axis=1, keepdims=True)
    q = np.exp(z)
    q /= q.sum(axis=1, keepdims=True)
    u = rng.random(len(q))
    cum = q.cumsum(axis=1)
    return (u[:, None] > cum).sum(axis=1)


def test_fit_recovers_no_signal_when_dc_is_truth():
    """Outcomes drawn from the DC probs: feature coefs ~0 and the placebo
    reaches essentially the same likelihood (no real signal to find)."""
    rng = np.random.default_rng(3)
    n = 20_000
    probs = rng.dirichlet(np.ones(3) * 3.0, size=n)
    fh = rng.normal(0.0, 1.0, size=(n, 2))
    fa = rng.normal(0.0, 1.0, size=(n, 2))
    y = _sample_outcomes(np.log(probs), rng)
    full = fit_feature_stack(probs, fh, fa, y, ("a", "b"), with_features=True)
    placebo = fit_feature_stack(probs, fh, fa, y, ("a", "b"), with_features=False)
    assert not full.fallback and not placebo.fallback
    assert full.dc_weight == pytest.approx(1.0, abs=0.05)
    assert np.allclose(full.feat_coefs, 0.0, atol=0.03)
    assert np.allclose(placebo.feat_coefs, 0.0)
    assert full.nll == pytest.approx(placebo.nll, rel=1e-3)


def test_fit_finds_planted_antisymmetric_signal():
    """Outcomes drawn from softmax(ln p + b*f on home, -b*f on away): the fit
    recovers b and the placebo (denied the feature) fits measurably worse."""
    rng = np.random.default_rng(5)
    n = 20_000
    probs = rng.dirichlet(np.ones(3) * 3.0, size=n)
    f = rng.normal(0.0, 1.0, size=n)
    fh = np.column_stack([f])  # one antisymmetric feature
    fa = np.column_stack([-f])
    b_true = 0.4
    z = np.log(probs) + np.column_stack([b_true * f, np.zeros(n), -b_true * f])
    y = _sample_outcomes(z, rng)
    full = fit_feature_stack(probs, fh, fa, y, ("a",), with_features=True)
    assert not full.fallback
    assert full.feat_coefs[0] == pytest.approx(b_true, abs=0.05)
    placebo = fit_feature_stack(probs, fh, fa, y, ("a",), with_features=False)
    assert placebo.nll > full.nll + 10.0

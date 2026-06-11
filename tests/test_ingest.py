"""Smoke tests for L0 loaders — fast invariants only, heavy scans excluded."""

from octopaul.ingest import results, schedule, squads, statsbomb


def test_results_load_and_split():
    res = results.load_results()
    assert res.height > 49_000
    assert results.played(res).height + res["home_score"].null_count() == res.height


def test_schedule_has_104_matches():
    assert schedule.load_matches().height == 104


def test_twelve_groups_of_four():
    g = schedule.load_groups()
    assert g["group"].n_unique() == 12
    assert g.height == 48


def test_squads_cover_all_teams():
    sq = squads.load_squads()
    assert sq["team"].n_unique() == 48
    assert sq.height >= 48 * 23


def test_statsbomb_modern_wcs_complete():
    sb = statsbomb.load_matches()
    assert sb.height == 128
    assert set(sb["season"].unique().to_list()) == {"2018", "2022"}

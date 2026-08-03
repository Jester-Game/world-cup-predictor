"""Smoke tests for the two data sources the model actually reads."""

from worldcup.ingest import results, schedule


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

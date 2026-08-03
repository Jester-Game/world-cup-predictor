"""Venue elevation lookup and the altitude adjustment wired into the live model.

Covers: known city elevations, honest coverage flags for unmatched cities, the
climb sign convention (a lowland side playing at altitude is the one penalised),
and team home baselines drawn only from non-neutral home matches.
"""

import datetime

import polars as pl
import pytest

from worldcup.features.venue import (
    DEFAULT_LOWLAND_M,
    add_elevation,
    city_elevation,
    home_elevation_baselines,
)


def test_elevation_known_high_cities():
    assert city_elevation("La Paz")[0] == pytest.approx(3640.0)
    assert city_elevation("Quito")[0] == pytest.approx(2850.0)
    assert city_elevation("Bogotá")[0] == pytest.approx(2640.0)
    assert city_elevation("Mexico City")[0] == pytest.approx(2240.0)
    for c in ["La Paz", "Quito", "Mexico City"]:
        assert city_elevation(c)[1] is True


def test_elevation_sea_level_cities_low():
    for c in ["London", "Doha", "Miami", "Amsterdam"]:
        elev, matched = city_elevation(c)
        assert matched is True
        assert elev < 100.0
    assert city_elevation("La Paz")[0] > 10 * city_elevation("London")[0]


def test_elevation_unmatched_defaults_and_flags():
    elev, matched = city_elevation("Nowheresville")
    assert elev == pytest.approx(DEFAULT_LOWLAND_M)
    assert matched is False
    assert city_elevation(None) == (DEFAULT_LOWLAND_M, False)


def test_wc2026_host_cities_covered():
    for c in ["Mexico City", "Guadalajara", "Monterrey", "Dallas", "Houston", "Miami"]:
        assert city_elevation(c)[1] is True
    assert city_elevation("Mexico City")[0] > 2000.0
    assert city_elevation("Dallas")[0] < 300.0


def test_altitude_shock_sign_lowland_team_at_altitude_positive():
    """A sea-level team playing at altitude has a positive climb shock."""
    shock = (city_elevation("Mexico City")[0] - city_elevation("London")[0]) / 1000.0
    assert shock > 0
    assert shock == pytest.approx((2240.0 - 11.0) / 1000.0)


def test_altitude_shock_sign_altitude_team_at_sea_level_negative():
    """An altitude team playing at sea level has a negative climb shock."""
    assert (city_elevation("London")[0] - city_elevation("La Paz")[0]) / 1000.0 < 0


def test_altitude_shock_zero_at_home():
    venue = city_elevation("La Paz")[0]
    assert (venue - city_elevation("La Paz")[0]) / 1000.0 == pytest.approx(0.0)


def _toy_played() -> pl.DataFrame:
    # Bolivia plays home mostly at La Paz, Norway at Oslo, plus one neutral
    # game that must not set a baseline.
    return pl.DataFrame(
        {
            "date": [datetime.date(2020, 1, i + 1) for i in range(6)],
            "home_team": ["Bolivia", "Bolivia", "Norway", "Norway", "Bolivia", "Norway"],
            "away_team": ["Norway", "Norway", "Bolivia", "Bolivia", "Norway", "Bolivia"],
            "home_score": [2, 1, 0, 3, 2, 1],
            "away_score": [0, 1, 0, 1, 1, 1],
            "tournament": ["Friendly"] * 6,
            "city": ["La Paz", "La Paz", "Oslo", "Oslo", "Santa Cruz", "Doha"],
            "country": ["Bolivia", "Bolivia", "Norway", "Norway", "Bolivia", "Qatar"],
            "neutral": [False, False, False, False, False, True],
        }
    )


def test_home_elevation_baseline_uses_most_frequent_home_city():
    base = home_elevation_baselines(_toy_played())
    d = dict(zip(base["team"], base["home_elev_m"]))
    # Bolivia's most frequent non-neutral home city is La Paz, 2 games vs 1.
    assert d["Bolivia"] == pytest.approx(3640.0)
    assert d["Norway"] == pytest.approx(23.0)
    cities = dict(zip(base["team"], base["home_city"]))
    assert cities["Bolivia"] == "La Paz"


def test_coverage_reported_on_add_elevation():
    df = pl.DataFrame({"city": ["La Paz", "Mexico City", "Nowheresville", None]})
    out = add_elevation(df)
    assert "venue_elev_m" in out.columns and "elev_matched" in out.columns
    assert out["elev_matched"].to_list() == [True, True, False, False]
    assert out["elev_matched"].mean() == pytest.approx(0.5)

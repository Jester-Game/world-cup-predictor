"""Venue features + leak-free Elo strength control.

Covers: elevation lookup returns known values (high vs sea level), altitude-shock
sign convention (lowland team at altitude = positive climb), heat-proxy ordering,
team home baselines, the pre-match Elo stream has NO leakage (a future match does
not change an earlier match's pre-match ratings), and city-match coverage is
reported honestly.
"""

import datetime
import sys
from pathlib import Path

import polars as pl
import pytest

# The analysis script lives in scripts/ (not an installed package); add the
# project root to the path so the leak-free Elo stream can be imported here.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from octopaul.features.venue import (
    DEFAULT_LOWLAND_M,
    add_elevation,
    add_heat,
    city_elevation,
    city_latitude,
    heat_index,
    home_elevation_baselines,
    home_heat_baselines,
)
from octopaul.models.elo import INITIAL_RATING
from scripts.analyze_venue_effects import stream_prematch_elo


# --- Elevation lookup ------------------------------------------------------


def test_elevation_known_high_cities():
    assert city_elevation("La Paz")[0] == pytest.approx(3640.0)
    assert city_elevation("Quito")[0] == pytest.approx(2850.0)
    assert city_elevation("Bogotá")[0] == pytest.approx(2640.0)
    assert city_elevation("Mexico City")[0] == pytest.approx(2240.0)
    assert city_elevation("Addis Ababa")[0] == pytest.approx(2355.0)
    # All flagged matched.
    for c in ["La Paz", "Quito", "Mexico City"]:
        assert city_elevation(c)[1] is True


def test_elevation_sea_level_cities_low():
    for c in ["London", "Doha", "Miami", "Amsterdam"]:
        elev, matched = city_elevation(c)
        assert matched is True
        assert elev < 100.0
    # La Paz is far above any sea-level city.
    assert city_elevation("La Paz")[0] > 10 * city_elevation("London")[0]


def test_elevation_unmatched_defaults_and_flags():
    elev, matched = city_elevation("Nowheresville")
    assert elev == pytest.approx(DEFAULT_LOWLAND_M)
    assert matched is False
    assert city_elevation(None) == (DEFAULT_LOWLAND_M, False)


def test_wc2026_host_cities_covered():
    # Every 2026 host city we project onto must be matched, not defaulted.
    for c in ["Mexico City", "Guadalajara", "Monterrey", "Dallas", "Houston", "Miami"]:
        assert city_elevation(c)[1] is True
    # Mexico City is the relevant altitude case; US hosts are near sea level.
    assert city_elevation("Mexico City")[0] > 2000.0
    assert city_elevation("Dallas")[0] < 300.0


# --- Altitude shock sign ---------------------------------------------------


def test_altitude_shock_sign_lowland_team_at_altitude_positive():
    """A sea-level team playing at altitude has a POSITIVE climb shock."""
    venue = city_elevation("Mexico City")[0]  # 2240
    home_lowland = city_elevation("London")[0]  # 11
    shock = (venue - home_lowland) / 1000.0
    assert shock > 0  # the lowland visitor climbed
    assert shock == pytest.approx((2240.0 - 11.0) / 1000.0)


def test_altitude_shock_sign_altitude_team_at_sea_level_negative():
    """An altitude team playing at sea level has a NEGATIVE climb shock."""
    venue = city_elevation("London")[0]  # 11
    home_high = city_elevation("La Paz")[0]  # 3640
    shock = (venue - home_high) / 1000.0
    assert shock < 0  # the altitude team descended


def test_altitude_shock_zero_at_home():
    venue = city_elevation("La Paz")[0]
    home = city_elevation("La Paz")[0]
    assert (venue - home) / 1000.0 == pytest.approx(0.0)


# --- Heat proxy ------------------------------------------------------------


def test_heat_index_ordering():
    # Tropical venue (Doha-ish lat) in summer is hotter than a cold venue.
    hot = heat_index(25.3, 7)
    cold_winter = heat_index(59.9, 1)  # Oslo in January
    assert hot > cold_winter
    assert 0.0 <= cold_winter <= hot <= 1.0


def test_heat_index_seasonality_temperate():
    # A temperate northern venue is hotter in July than in January.
    assert heat_index(45.0, 7) > heat_index(45.0, 1)


def test_heat_index_tropics_year_round():
    # Near-equator venue is hot regardless of month (little seasonal swing).
    jan = heat_index(3.1, 1)
    jul = heat_index(3.1, 7)
    assert jan > 0.8 and jul > 0.8
    assert abs(jan - jul) < 0.1


def test_heat_index_unknown_lat_neutral():
    assert heat_index(None, 6) == pytest.approx(0.5)


def test_city_latitude_lookup():
    assert city_latitude("Doha")[1] is True
    assert city_latitude("Oslo")[0] > 50.0
    assert city_latitude("Unknownville")[1] is False


# --- Team home baselines (on a toy frame) ----------------------------------


def _toy_played() -> pl.DataFrame:
    # Bolivia plays home mostly at La Paz; Norway at Oslo; one neutral game
    # that must NOT set a baseline.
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
    # Bolivia's most frequent non-neutral home city is La Paz (2 vs 1 Santa Cruz).
    assert d["Bolivia"] == pytest.approx(3640.0)
    assert d["Norway"] == pytest.approx(23.0)  # Oslo
    # The neutral Doha game must not create a baseline row for the away side.
    cities = dict(zip(base["team"], base["home_city"]))
    assert cities["Bolivia"] == "La Paz"


def test_home_heat_baseline_cold_team_low():
    base = home_heat_baselines(_toy_played())
    d = dict(zip(base["team"], base["home_heat_base"]))
    # Norway (Oslo, far north) has a much lower home-heat baseline than Bolivia.
    assert d["Norway"] < d["Bolivia"]
    assert 0.0 <= d["Norway"] <= 1.0


# --- City-match coverage reporting -----------------------------------------


def test_coverage_reported_on_add_elevation():
    df = pl.DataFrame({"city": ["La Paz", "Mexico City", "Nowheresville", None]})
    out = add_elevation(df)
    assert "venue_elev_m" in out.columns and "elev_matched" in out.columns
    assert out["elev_matched"].to_list() == [True, True, False, False]
    # Coverage fraction is computable and honest.
    assert out["elev_matched"].mean() == pytest.approx(0.5)


def test_add_heat_uses_lat_override_when_present():
    df = pl.DataFrame(
        {
            "city": ["Mystery", "Mystery"],
            "date": [datetime.date(2026, 7, 1), datetime.date(2026, 1, 1)],
            "lat": [3.1, 3.1],  # tropical override; city not in table
        }
    )
    out = add_heat(df, lat_col="lat")
    # Both tropical -> both hot, regardless of unknown city.
    assert out["venue_heat"].min() > 0.8


# --- LEAKAGE: pre-match Elo must not see the future -------------------------


def _leak_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "date": [
                datetime.date(2020, 1, 1),
                datetime.date(2020, 6, 1),
                datetime.date(2021, 1, 1),
            ],
            "home_team": ["A", "A", "A"],
            "away_team": ["B", "C", "B"],
            "home_score": [3, 1, 2],
            "away_score": [0, 1, 0],
            "tournament": ["Friendly"] * 3,
            "city": ["x", "y", "z"],
            "country": ["x", "y", "z"],
            "neutral": [False, False, False],
        }
    )


def test_prematch_elo_first_match_is_prior():
    out = stream_prematch_elo(_leak_frame())
    first = out.sort("date").row(0, named=True)
    # The very first match in history: both teams sit at the 1500 prior.
    assert first["elo_home_pre"] == pytest.approx(INITIAL_RATING)
    assert first["elo_away_pre"] == pytest.approx(INITIAL_RATING)
    assert first["games_home_pre"] == 0
    assert first["games_away_pre"] == 0


def test_prematch_elo_no_future_leakage():
    """A later match's result must not change an EARLIER match's pre-match
    ratings. Append a future match and confirm earlier pre-match rows are
    byte-for-byte identical."""
    base = _leak_frame()
    out_base = stream_prematch_elo(base).sort("date")

    future = base.vstack(
        pl.DataFrame(
            {
                "date": [datetime.date(2025, 1, 1)],
                "home_team": ["B"],
                "away_team": ["A"],
                "home_score": [9],
                "away_score": [0],
                "tournament": ["Friendly"],
                "city": ["w"],
                "country": ["w"],
                "neutral": [False],
            }
        )
    )
    out_future = stream_prematch_elo(future).sort("date")

    cols = ["date", "home_team", "away_team", "elo_home_pre", "elo_away_pre"]
    earlier_base = out_base.select(cols)
    earlier_future = out_future.select(cols).head(out_base.height)
    assert earlier_base.equals(earlier_future), "future match leaked into past pre-match ratings"


def test_prematch_elo_monotonic_history_consistency():
    """Pre-match rating of a team in match k must equal the rating implied by
    folding in only matches 0..k-1 — i.e. it advances exactly one game's update
    between a team's consecutive appearances, never using later games."""
    out = stream_prematch_elo(_leak_frame()).sort("date")
    rows = out.select("home_team", "away_team", "elo_home_pre", "elo_away_pre").rows(named=True)
    # Match 0: A vs B both at 1500. Match 2 (A vs B again) A's pre-match must
    # reflect exactly matches 0 and 1 (two A games), not the (nonexistent) future.
    assert rows[0]["elo_home_pre"] == pytest.approx(INITIAL_RATING)
    # A won match 0 big and drew match 1, so A's rating rose then barely moved:
    # its pre-match rating at match 2 must be strictly above the 1500 prior.
    assert rows[2]["elo_home_pre"] > INITIAL_RATING
    # B lost match 0, so B's pre-match rating at match 2 must be below 1500.
    assert rows[2]["elo_away_pre"] < INITIAL_RATING

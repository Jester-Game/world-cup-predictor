"""Venue environment features: altitude and heat, for international matches.

Tests whether physical venue conditions, thin air at altitude and tropical or
desert heat, move outcomes beyond what Elo explains, and whether that projects
onto WC2026 venues: Azteca at 2,240 m, hot June games in Dallas, Houston and
Monterrey.

Two caveats:
  * Elevation is a hand-curated lookup of approximate city elevations in metres.
    Misses fall back to a lowland default flagged `matched=False`, so coverage
    is explicit, not silently imputed.
  * Heat is a coarse proxy with no per-match weather: venue latitude band crossed
    with month-of-year. Captures gross climate mismatch, not a day's temperature.

All lookups are static reference data, so the features are leak-free. The
`home_*_baselines` use each team's historical home venues; the leakage
discipline of only matches strictly before the scored match lives in the
analysis script.
"""

from __future__ import annotations

import math

import polars as pl

# --- Elevation reference table ---------------------------------------------
# Approximate city elevations in metres, matched against martj42 `city` strings
# including accented spellings. Priority: high-altitude venues and WC2026 hosts.

DEFAULT_LOWLAND_M = 50.0
"""Elevation for any city not in the table. A small positive default is more
honest than 0 and keeps unmatched cities from masquerading as a zero shock."""

# High-altitude football cities.
_ELEVATION_HIGH: dict[str, float] = {
    "El Alto": 4150.0,  # Bolivia, higher than La Paz, some Bolivia games here
    "La Paz": 3640.0,  # Bolivia home, canonical altitude fortress
    "Potosí": 4060.0,
    "Oruro": 3710.0,
    "Cusco": 3400.0,  # martj42 spelling
    "Cuzco": 3400.0,
    "Quito": 2850.0,  # Ecuador home
    "Bogotá": 2640.0,  # Colombia, accented martj42 spelling
    "Bogota": 2640.0,
    "Toluca": 2660.0,  # Mexico, higher than Mexico City
    "Addis Ababa": 2355.0,  # Ethiopia home
    "Sana'a": 2250.0,  # Yemen
    "Mexico City": 2240.0,  # Estadio Azteca, WC2026 altitude case
    "Sucre": 2810.0,  # Bolivia constitutional capital
    "Cochabamba": 2560.0,  # Bolivia
    "Ambato": 2580.0,  # Ecuador
    "Riobamba": 2750.0,  # Ecuador
    "Arequipa": 2335.0,  # Peru
    "Asmara": 2325.0,  # Eritrea
    "Guatemala City": 1500.0,
    "Tegucigalpa": 990.0,  # Honduras
    "Pereira": 1410.0,
    "Manizales": 2160.0,
    "Tunja": 2820.0,
    "Pretoria": 1340.0,
    "Johannesburg": 1750.0,  # South Africa, frequent home venue
    "Nairobi": 1795.0,  # Kenya home
    "Kampala": 1190.0,
    "Almaty": 790.0,
    "Bishkek": 800.0,
    "Denver": 1610.0,
    "Calgary": 1045.0,
    "San José": 1170.0,  # Costa Rica home, 281/284 martj42 are CRC
    "San Jose": 1170.0,
    "Guadalajara": 1500.0,  # WC2026 host, Estadio Akron
    "Monterrey": 540.0,  # WC2026 host, Estadio BBVA
}

# WC2026 host cities, listed explicitly for total tournament coverage.
# Mexican hosts already appear above.
_ELEVATION_WC2026: dict[str, float] = {
    "Vancouver": 5.0,
    "Seattle": 55.0,
    "San Francisco": 25.0,
    "Santa Clara": 25.0,
    "Los Angeles": 90.0,
    "Inglewood": 30.0,
    "Houston": 25.0,
    "Dallas": 130.0,
    "Arlington": 185.0,
    "Kansas City": 270.0,
    "Atlanta": 320.0,
    "Miami": 2.0,
    "Toronto": 80.0,
    "Boston": 40.0,
    "Foxborough": 90.0,
    "Philadelphia": 12.0,
    "New York": 10.0,
    "East Rutherford": 5.0,
}

# Common lowland international cities, so the bulk of the data is matched rather
# than defaulted. For coverage transparency, not precision.
_ELEVATION_LOWLAND: dict[str, float] = {
    "London": 11.0,
    "Paris": 35.0,
    "Madrid": 667.0,  # elevated
    "Rome": 21.0,
    "Berlin": 34.0,
    "Vienna": 170.0,
    "Budapest": 102.0,
    "Bucharest": 70.0,
    "Moscow": 156.0,
    "Brussels": 13.0,
    "Amsterdam": 2.0,
    "Lisbon": 2.0,
    "Buenos Aires": 25.0,
    "Montevideo": 43.0,
    "Rio de Janeiro": 5.0,
    "São Paulo": 760.0,  # elevated
    "Santiago": 520.0,
    "Lima": 150.0,
    "Asunción": 140.0,
    "Caracas": 900.0,
    "Guayaquil": 4.0,  # Ecuador's sea-level alternative home
    "Santa Cruz": 416.0,  # Bolivia lowland alternative home
    "Kuala Lumpur": 56.0,
    "Bangkok": 1.5,
    "Doha": 10.0,
    "Abu Dhabi": 5.0,
    "Muscat": 15.0,
    "Kingston": 9.0,
    "Port of Spain": 12.0,
    "Cairo": 23.0,
    "Tunis": 4.0,
    "Casablanca": 27.0,
    "Accra": 61.0,
    "Lagos": 41.0,
    "Dakar": 22.0,
    "Tokyo": 40.0,
    "Seoul": 38.0,
    "Oslo": 23.0,
    "Kristiania": 23.0,  # historical name for Oslo
    "Stockholm": 28.0,
    "Copenhagen": 24.0,
    "Helsinki": 17.0,
    "Reykjavík": 61.0,
    "Reykjavik": 61.0,
}

ELEVATION_M: dict[str, float] = {
    **_ELEVATION_LOWLAND,
    **_ELEVATION_WC2026,
    **_ELEVATION_HIGH,
}
"""City -> approximate elevation in metres. High-altitude entries win key
collisions by merge order, relevant only for the Mexican host cities."""


def city_elevation(city: str | None) -> tuple[float, bool]:
    """Look up a city's elevation in metres, returning ``(elevation_m, matched)``.

    ``matched`` is False when the lowland default was used.
    """
    if city is None:
        return DEFAULT_LOWLAND_M, False
    if city in ELEVATION_M:
        return ELEVATION_M[city], True
    return DEFAULT_LOWLAND_M, False


def add_elevation(df: pl.DataFrame, city_col: str = "city") -> pl.DataFrame:
    """Add ``venue_elev_m`` and ``elev_matched`` columns from ``city_col``."""
    elev = []
    matched = []
    for city in df[city_col].to_list():
        e, m = city_elevation(city)
        elev.append(e)
        matched.append(m)
    return df.with_columns(
        pl.Series("venue_elev_m", elev, dtype=pl.Float64),
        pl.Series("elev_matched", matched, dtype=pl.Boolean),
    )


# --- Heat proxy ------------------------------------------------------------
# No per-match weather, so heat is a climate-stress index in [0, 1] from
# latitude band crossed with month-of-year. Coarse by design: separates a Nordic
# side in tropical June from two temperate sides in a temperate month.

_TROPIC_LAT = 23.5
_TEMPERATE_LAT = 55.0


def heat_index(lat: float | None, month: int) -> float:
    """Coarse venue heat-stress proxy in [0, 1] for a latitude and month.

    Tropics, |lat| <= 23.5, score high year-round; temperate latitudes only in
    their summer; high latitudes, |lat| >= 55, never. ``None`` returns 0.5. A
    climate-zone heuristic for gross mismatch, not a temperature.
    """
    if lat is None:
        return 0.5
    abs_lat = abs(lat)

    # peak heat by latitude band
    if abs_lat <= _TROPIC_LAT:
        peak = 1.0
    elif abs_lat >= _TEMPERATE_LAT:
        peak = 0.25
    else:
        frac = (abs_lat - _TROPIC_LAT) / (_TEMPERATE_LAT - _TROPIC_LAT)
        peak = 1.0 - 0.75 * frac

    # seasonal factor: 1.0 at mid-summer, ~0 at mid-winter; N peaks July, S Jan
    peak_month = 7.0 if lat >= 0 else 1.0
    season = 0.5 * (1.0 + math.cos(2.0 * math.pi * (month - peak_month) / 12.0))

    # blend: closer to the tropics, the less season matters
    tropic_weight = max(0.0, 1.0 - abs_lat / _TEMPERATE_LAT)
    seasonal_component = tropic_weight + (1.0 - tropic_weight) * season
    return round(peak * seasonal_component, 4)


# Approximate latitudes for the historical city table, so heat can be computed
# for martj42 matches like the 2026 venues (which carry lat from stadiums.json).
CITY_LAT: dict[str, float] = {
    # Hot / tropical venues
    "Doha": 25.3,
    "Abu Dhabi": 24.5,
    "Dubai": 25.2,
    "Riyadh": 24.7,
    "Kuala Lumpur": 3.1,
    "Bangkok": 13.8,
    "Singapore": 1.35,
    "Jakarta": -6.2,
    "Lagos": 6.5,
    "Accra": 5.6,
    "Dakar": 14.7,
    "Kingston": 18.0,
    "Port of Spain": 10.7,
    "San José": 9.9,
    "Guatemala City": 14.6,
    "Tegucigalpa": 14.1,
    "Mexico City": 19.4,
    "Guadalajara": 20.7,
    "Monterrey": 25.7,
    "Houston": 29.8,
    "Dallas": 32.8,
    "Miami": 25.8,
    "Cairo": 30.0,
    "Mumbai": 19.1,
    # Temperate venues
    "London": 51.5,
    "Paris": 48.9,
    "Madrid": 40.4,
    "Rome": 41.9,
    "Berlin": 52.5,
    "Buenos Aires": -34.6,
    "Montevideo": -34.9,
    "Santiago": -33.5,
    "Rio de Janeiro": -22.9,
    "São Paulo": -23.5,
    "Lima": -12.0,
    "Quito": -0.2,
    "Bogotá": 4.7,
    "La Paz": -16.5,
    # Cold venues
    "Oslo": 59.9,
    "Kristiania": 59.9,
    "Stockholm": 59.3,
    "Helsinki": 60.2,
    "Reykjavík": 64.1,
    "Reykjavik": 64.1,
    "Moscow": 55.8,
}

DEFAULT_LAT = 45.0
"""Latitude for an unknown city: mid-temperate, so a moderate season-dependent
heat score rather than an extreme one."""


def city_latitude(city: str | None) -> tuple[float, bool]:
    """Approximate latitude for a city. Returns ``(lat, matched)``."""
    if city is None:
        return DEFAULT_LAT, False
    if city in CITY_LAT:
        return CITY_LAT[city], True
    return DEFAULT_LAT, False


def add_heat(
    df: pl.DataFrame,
    city_col: str = "city",
    date_col: str = "date",
    lat_col: str | None = None,
) -> pl.DataFrame:
    """Add a ``venue_heat`` column, the coarse heat index in [0, 1].

    Latitude comes from ``lat_col`` when present and non-null, as the 2026
    stadiums carry real lat, otherwise from the ``CITY_LAT`` table keyed on
    ``city_col``. Month comes from ``date_col``.
    """
    cities = df[city_col].to_list()
    months = [d.month if d is not None else 6 for d in df[date_col].to_list()]
    lats_override = (
        df[lat_col].to_list() if (lat_col is not None and lat_col in df.columns) else None
    )

    heats = []
    for i, city in enumerate(cities):
        lat = None
        if lats_override is not None and lats_override[i] is not None:
            lat = lats_override[i]
        else:
            lat, _ = city_latitude(city)
        heats.append(heat_index(lat, months[i]))
    return df.with_columns(pl.Series("venue_heat", heats, dtype=pl.Float64))


# --- Team home baselines ----------------------------------------------------


# Visiting side's goal-margin penalty per km climbed above home baseline,
# measured in analyze_venue_effects.py, visitor-climb spec, p=2.5e-5.
GOALS_PER_KM = 0.084


def altitude_goal_delta(
    home_elev_m: float,
    away_elev_m: float,
    venue_elev_m: float,
    goals_per_km: float = GOALS_PER_KM,
) -> tuple[float, float]:
    """Additive (delta_lambda_home, delta_lambda_away) for altitude adaptation.

    Climb-only, the only spec the data supports: a team is penalised for how far
    it must climb above its own home elevation, the visitor-climb effect at
    p=2.5e-5; descending is not, the symmetric spec is p=0.057. So (0, 0) at any
    sea-level venue, leaving the non-altitude 2026 matches and the 2018/2022
    backtest unchanged.

    margin = goals_per_km * (away_climb_km - home_climb_km), split evenly.
    """
    home_climb = max(0.0, venue_elev_m - home_elev_m) / 1000.0
    away_climb = max(0.0, venue_elev_m - away_elev_m) / 1000.0
    margin = goals_per_km * (away_climb - home_climb)  # > 0 favours home
    return margin / 2.0, -margin / 2.0


def home_elevation_baselines(played: pl.DataFrame) -> pl.DataFrame:
    """Each team's baseline home elevation = elevation of its most frequent
    non-neutral home city.

    Returns ``team, home_city, home_elev_m, home_games`` over teams with at least
    one non-neutral home match. Visiting altitude shock for an away/neutral match
    is ``venue_elev_m - home_elev_m``.
    """
    home = played.filter(~pl.col("neutral"))
    counts = (
        home.group_by("home_team", "city")
        .len()
        .rename({"home_team": "team", "len": "n"})
    )
    # most-frequent home city per team; ties break on count then city alphabetical
    top = (
        counts.sort(["team", "n", "city"], descending=[False, True, False])
        .group_by("team", maintain_order=True)
        .first()
    )
    elev = [city_elevation(c)[0] for c in top["city"].to_list()]
    return top.with_columns(pl.Series("home_elev_m", elev, dtype=pl.Float64)).rename(
        {"city": "home_city", "n": "home_games"}
    )


def home_heat_baselines(played: pl.DataFrame) -> pl.DataFrame:
    """Each team's baseline home heat = annual-mean heat index of its most
    frequent non-neutral home city's latitude.

    Returns ``team, home_city, home_lat, home_heat_base``. Heat mismatch for a
    match is ``venue_heat - home_heat_base``, positive for a cool-climate team
    playing somewhere hot.
    """
    home = played.filter(~pl.col("neutral"))
    counts = (
        home.group_by("home_team", "city")
        .len()
        .rename({"home_team": "team", "len": "n"})
    )
    top = (
        counts.sort(["team", "n", "city"], descending=[False, True, False])
        .group_by("team", maintain_order=True)
        .first()
    )
    lats = [city_latitude(c)[0] for c in top["city"].to_list()]
    # annual-mean heat = mean over all 12 months
    base = [
        round(sum(heat_index(lat, m) for m in range(1, 13)) / 12.0, 4) for lat in lats
    ]
    return top.with_columns(
        pl.Series("home_lat", lats, dtype=pl.Float64),
        pl.Series("home_heat_base", base, dtype=pl.Float64),
    ).rename({"city": "home_city"}).drop("n")

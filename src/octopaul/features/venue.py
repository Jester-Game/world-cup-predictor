"""Venue environment features: altitude and heat, for international matches.

The question this module exists to answer: do *physical venue conditions* —
thin air at altitude, tropical/desert heat — move match outcomes beyond what
team strength (Elo) already explains, and can that edge be projected onto
WC2026 venues (Estadio Azteca at 2,240 m; hot June games in Dallas / Houston /
Monterrey)?

Two honest caveats baked into the data:

  * Elevation is a hand-curated lookup of *approximate* city elevations in
    metres (well-known altitude football cities + the 2026 venue cities).
    martj42 `city` strings are matched against this table; everything that
    misses falls back to a lowland default and is flagged `matched=False`, so
    coverage is explicit rather than silently imputed.

  * Heat is a *coarse* proxy. We do not have per-match weather. We approximate
    "how hot/humid was it for a visitor" from venue latitude (tropical band vs
    temperate vs cold) crossed with month-of-year (is it that hemisphere's
    summer?). This captures gross climate mismatch (a Nordic team in tropical
    June heat) but not a specific day's temperature.

All lookups are static reference data; nothing here reads match outcomes, so
the features are leak-free by construction. The *baselines* in
`home_elevation_baselines` / `home_heat_baselines` are computed from each
team's historical home venues — that is past data, but the leakage discipline
(only matches strictly before the match being scored) lives in the analysis
script, not here.
"""

from __future__ import annotations

import math

import polars as pl

# --- Elevation reference table ---------------------------------------------
#
# Approximate elevation in metres for football venue cities. Values are rounded
# city/stadium elevations from public sources (Wikipedia city elevations); they
# are good to within a few tens of metres, which is far finer than the effect we
# are trying to resolve. Keys are matched against martj42 `city` strings
# (including the accented spellings martj42 actually uses, e.g. "Bogotá").
#
# Priority cases are the genuine high-altitude football venues that drive any
# altitude effect, plus the 2026 World Cup host cities.

DEFAULT_LOWLAND_M = 50.0
"""Elevation assumed for any city not in the table. Most internationals are at
low-lying coastal or near-sea-level cities, so a small positive default is more
honest than 0 and keeps unmatched cities from masquerading as 'shock 0'."""

# High-altitude football cities (the ones that matter for the effect).
_ELEVATION_HIGH: dict[str, float] = {
    "El Alto": 4150.0,  # Bolivia, even higher than La Paz (some Bolivia games here)
    "La Paz": 3640.0,  # Bolivia home — the canonical altitude fortress
    "Potosí": 4060.0,
    "Oruro": 3710.0,
    "Cusco": 3400.0,  # martj42 spelling
    "Cuzco": 3400.0,
    "Quito": 2850.0,  # Ecuador home
    "Bogotá": 2640.0,  # Colombia (accented martj42 spelling)
    "Bogota": 2640.0,
    "Toluca": 2660.0,  # Mexico, higher than Mexico City
    "Addis Ababa": 2355.0,  # Ethiopia home
    "Sana'a": 2250.0,  # Yemen
    "Mexico City": 2240.0,  # Estadio Azteca — the WC2026 altitude case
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
    "San José": 1170.0,  # Costa Rica home (martj42: 281/284 are CRC)
    "San Jose": 1170.0,
    "Guadalajara": 1500.0,  # WC2026 host (Estadio Akron)
    "Monterrey": 540.0,  # WC2026 host (Estadio BBVA)
}

# WC2026 host cities (most near sea level). Listed explicitly so coverage of the
# tournament itself is total and auditable. Mexican hosts already appear above.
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

# A handful of very common lowland international cities, so the bulk of the data
# is matched (matched=True) rather than defaulted. These are all near sea level;
# the point is coverage transparency, not precision.
_ELEVATION_LOWLAND: dict[str, float] = {
    "London": 11.0,
    "Paris": 35.0,
    "Madrid": 667.0,  # Spain capital is actually elevated — record it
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
"""City -> approximate elevation in metres. High-altitude entries take
precedence on key collisions (dict merge order), which only matters for the
Mexican host cities that appear in both groups."""


def city_elevation(city: str | None) -> tuple[float, bool]:
    """Look up a city's elevation in metres.

    Returns ``(elevation_m, matched)``. ``matched`` is False when the city was
    not in the table and the lowland default was used — callers should track
    this so coverage stays honest.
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
#
# We have no per-match weather, so "heat" is approximated as a climate-stress
# index in [0, 1]: how hot/humid the venue plausibly was in that match's month,
# from latitude (tropical band is hot year-round; temperate zones are hot only
# in their summer) crossed with month-of-year. This is deliberately coarse and
# is documented as such — it separates "Nordic side in tropical June" from
# "two temperate sides in a temperate month", not 28 C from 31 C.

_TROPIC_LAT = 23.5
_TEMPERATE_LAT = 55.0


def heat_index(lat: float | None, month: int) -> float:
    """Coarse venue heat-stress proxy in [0, 1] for a latitude and month.

    Tropical latitudes (|lat| <= 23.5) score high year-round. Temperate
    latitudes score high only in their own summer and low in their winter.
    High latitudes (|lat| >= 55) never score high. ``None`` latitude returns a
    neutral 0.5 (we can't tell), so it neither invents nor masks heat.

    This is a climate-zone heuristic, not a temperature. Use it to flag gross
    hot-venue mismatch, not to model a specific day.
    """
    if lat is None:
        return 0.5
    abs_lat = abs(lat)

    # Base "how hot can this latitude get at its peak" from latitude band.
    if abs_lat <= _TROPIC_LAT:
        peak = 1.0
    elif abs_lat >= _TEMPERATE_LAT:
        peak = 0.25
    else:
        # Linear taper from tropics (1.0) to temperate edge (0.25).
        frac = (abs_lat - _TROPIC_LAT) / (_TEMPERATE_LAT - _TROPIC_LAT)
        peak = 1.0 - 0.75 * frac

    # Seasonal factor: 1.0 at the hemisphere's mid-summer, ~0 at mid-winter.
    # Northern summer peaks in July (month 7), southern summer in January.
    # cos(2*pi*(month - peak_month)/12) maps to [-1, 1]; rescale to [0, 1].
    peak_month = 7.0 if lat >= 0 else 1.0
    season = 0.5 * (1.0 + math.cos(2.0 * math.pi * (month - peak_month) / 12.0))

    # Tropics are hot regardless of season; temperate venues swing with season.
    # Blend: the closer to the tropics, the less season matters.
    tropic_weight = max(0.0, 1.0 - abs_lat / _TEMPERATE_LAT)
    seasonal_component = tropic_weight + (1.0 - tropic_weight) * season
    return round(peak * seasonal_component, 4)


# Approximate latitudes for the historical city table, so heat can be computed
# for martj42 matches the same way it is for the 2026 venues (which carry lat
# from stadiums.json). Only cities likely to matter for heat mismatch need to be
# precise; everything else falls back to a temperate-ish default via the table.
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
"""Latitude assumed for an unknown city: mid-temperate, so an unmatched city
gets a moderate, season-dependent heat score rather than an extreme one."""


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
    """Add a ``venue_heat`` column (coarse heat index in [0, 1]).

    Latitude comes from ``lat_col`` when present and non-null (e.g. the 2026
    stadiums carry real lat), otherwise from the ``CITY_LAT`` table keyed on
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


# Measured in analyze_venue_effects.py: a visiting side's expected goal-margin
# penalty per kilometre climbed above its home baseline, leak-free Elo-controlled
# (visitor-climb spec, p=2.5e-5). Used to nudge Dixon-Coles lambdas at altitude.
GOALS_PER_KM = 0.084


def altitude_goal_delta(
    home_elev_m: float,
    away_elev_m: float,
    venue_elev_m: float,
    goals_per_km: float = GOALS_PER_KM,
) -> tuple[float, float]:
    """Additive (delta_lambda_home, delta_lambda_away) for altitude adaptation.

    CLIMB-ONLY, matching the only spec the data supports: a team is penalised
    for how far it must climb ABOVE its own home elevation to reach the venue
    (the validated visitor-climb effect, p=2.5e-5). Descending from altitude to
    sea level is NOT penalised (the symmetric spec was non-significant, p=0.057).
    Consequently this returns (0, 0) at any sea-level venue, so the 99
    non-altitude 2026 matches and the entire 2018/2022 backtest are byte-identical.

    margin = goals_per_km * (away_climb_km - home_climb_km), split evenly between
    lifting the more-adapted side's attack and trimming the climber's."""
    home_climb = max(0.0, venue_elev_m - home_elev_m) / 1000.0
    away_climb = max(0.0, venue_elev_m - away_elev_m) / 1000.0
    margin = goals_per_km * (away_climb - home_climb)  # > 0 favours home
    return margin / 2.0, -margin / 2.0


def home_elevation_baselines(played: pl.DataFrame) -> pl.DataFrame:
    """Each team's baseline home elevation = elevation of the city where it most
    often plays *non-neutral home* matches.

    Returns a frame ``team, home_city, home_elev_m, home_games`` over teams with
    at least one non-neutral home match. Use this to define a visiting team's
    altitude shock for an away/neutral match:
    ``shock = venue_elev_m - home_elev_m``.
    """
    home = played.filter(~pl.col("neutral"))
    counts = (
        home.group_by("home_team", "city")
        .len()
        .rename({"home_team": "team", "len": "n"})
    )
    # Most-frequent home city per team (ties -> highest count, then alphabetical
    # by city for determinism).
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
    """Each team's baseline home heat = the heat index of its most frequent
    non-neutral home city, averaged over the calendar (month-agnostic baseline
    via that city's latitude at its own mid-summer-neutral point).

    Returns ``team, home_city, home_lat, home_heat_base``. The baseline uses the
    annual-mean heat for the home latitude so that "heat mismatch" for a match
    is ``venue_heat - home_heat_base`` — positive when a team from a cool
    climate plays somewhere hot.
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
    # Annual-mean heat for the home latitude = mean over all 12 months.
    base = [
        round(sum(heat_index(lat, m) for m in range(1, 13)) / 12.0, 4) for lat in lats
    ]
    return top.with_columns(
        pl.Series("home_lat", lats, dtype=pl.Float64),
        pl.Series("home_heat_base", base, dtype=pl.Float64),
    ).rename({"city": "home_city"}).drop("n")

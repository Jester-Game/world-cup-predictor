"""openfootball 2026 schedule: all 104 matches, groups, stadiums, teams.

Knockout rows use placeholder team labels until brackets resolve, and some
fields may be absent — loaders tolerate missing keys and surface nulls
rather than guessing.
"""

import json
import re

import polars as pl

from octopaul.config import SCHEDULE_DIR

_TIME_RE = re.compile(r"(\d{1,2}):(\d{2})\s*UTC([+-]\d+(?:\.\d+)?)?")
# Two formats appear in stadiums.json: 49°16'36"N 123°6'43"W (DMS, seconds may be
# decimal e.g. 48.7") and 37.403°N 121.970°W (decimal degrees).
_DMS_RE = re.compile(r"""^(\d+)°(\d+)'([\d.]+)"([NS])\s+(\d+)°(\d+)'([\d.]+)"([EW])$""")
_DD_RE = re.compile(r"""^([\d.]+)°([NS])\s+([\d.]+)°([EW])$""")


def _read(name: str):
    with open(SCHEDULE_DIR / name, encoding="utf-8") as f:
        return json.load(f)


def _kickoff_utc(date: str | None, time: str | None) -> str | None:
    """'2026-06-11' + '13:00 UTC-6' -> '2026-06-11T19:00Z'. None if unparseable."""
    if not date or not time:
        return None
    m = _TIME_RE.match(time)
    if not m:
        return None
    hh, mm, off = int(m.group(1)), int(m.group(2)), float(m.group(3) or 0)
    utc_minutes = hh * 60 + mm - int(off * 60)
    day_shift, utc_minutes = divmod(utc_minutes, 24 * 60)
    base = pl.Series([date]).str.to_date()[0]
    import datetime as dt

    d = base + dt.timedelta(days=day_shift)
    return f"{d.isoformat()}T{utc_minutes // 60:02d}:{utc_minutes % 60:02d}Z"


def _dms_to_decimal(coords: str | None) -> tuple[float | None, float | None]:
    if not coords:
        return None, None
    coords = coords.strip()
    m = _DMS_RE.match(coords)
    if m:
        lat = int(m.group(1)) + int(m.group(2)) / 60 + float(m.group(3)) / 3600
        lon = int(m.group(5)) + int(m.group(6)) / 60 + float(m.group(7)) / 3600
        lat_hemi, lon_hemi = m.group(4), m.group(8)
    else:
        m = _DD_RE.match(coords)
        if not m:
            return None, None
        lat, lat_hemi = float(m.group(1)), m.group(2)
        lon, lon_hemi = float(m.group(3)), m.group(4)
    if lat_hemi == "S":
        lat = -lat
    if lon_hemi == "W":
        lon = -lon
    return round(lat, 5), round(lon, 5)


def load_matches() -> pl.DataFrame:
    rows = []
    for m in _read("worldcup.json").get("matches", []):
        rows.append(
            {
                "round": m.get("round"),
                "date": m.get("date"),
                "time": m.get("time"),
                "kickoff_utc": _kickoff_utc(m.get("date"), m.get("time")),
                "team1": str(m.get("team1")) if m.get("team1") is not None else None,
                "team2": str(m.get("team2")) if m.get("team2") is not None else None,
                "group": m.get("group"),
                "ground": m.get("ground"),
            }
        )
    return pl.DataFrame(rows).with_columns(pl.col("date").str.to_date())


def load_groups() -> pl.DataFrame:
    rows = [
        {"group": g["name"], "team": t}
        for g in _read("worldcup.groups.json").get("groups", [])
        for t in g.get("teams", [])
    ]
    return pl.DataFrame(rows)


def load_stadiums() -> pl.DataFrame:
    rows = []
    for s in _read("worldcup.stadiums.json").get("stadiums", []):
        lat, lon = _dms_to_decimal(s.get("coords"))
        rows.append(
            {
                "name": s.get("name"),
                "city": s.get("city"),
                "country_code": s.get("cc"),
                "timezone": s.get("timezone"),
                "capacity": s.get("capacity"),
                "lat": lat,
                "lon": lon,
            }
        )
    return pl.DataFrame(rows)


def load_teams() -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "team": t.get("name"),
                "fifa_code": t.get("fifa_code"),
                "group": t.get("group"),
                "confed": t.get("confed"),
            }
            for t in _read("worldcup.teams.json")
        ]
    )

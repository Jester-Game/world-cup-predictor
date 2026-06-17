"""Live results: martj42 refresh, ESPN same-day finals, and a merged view.

All stdlib networking via urllib, all returning polars frames. Merge conventions:
- martj42 wins on conflict. An ESPN final whose unordered team pair already has
  a played martj42 row within +/-1 day is dropped, even on score disagreement.
- Date matching tolerates +/-1 day: martj42 dates are venue-local, ESPN
  timestamps UTC, so late Americas kickoffs roll to the next UTC day.
- An ESPN final matching a null-score fixture row inherits that row's date,
  neutral, city, country, with scores aligned to its home/away orientation. One
  with no fixture row is appended neutral=True unless the home side is a host,
  flagged by a printed warning.
"""

import csv
import datetime as dt
import io
import json
import shutil
import urllib.request

import polars as pl

from octopaul.config import RESULTS_DIR
from octopaul.ingest import results as results_mod
from octopaul.tournament.names import to_martj42

MARTJ42_RAW_BASE = "https://raw.githubusercontent.com/martj42/international_results/master/"
MARTJ42_FILES = ("results.csv", "goalscorers.csv", "shootouts.csv")
ESPN_SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/soccer/fifa.world/scoreboard"
_UA = {"User-Agent": "octopaul/0.1 (World Cup forecasting; stdlib urllib)"}
_HOSTS = ("Mexico", "United States", "Canada")
_DATE_TOL = dt.timedelta(days=1)

ESPN_SCHEMA = {
    "date": pl.Date,
    "home_team": pl.Utf8,
    "away_team": pl.Utf8,
    "home_score": pl.Int64,
    "away_score": pl.Int64,
}


def _download(url: str) -> bytes:
    req = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def _csv_shape(text: str, name: str) -> tuple[list[str], int]:
    """Header and data row count; raises unless every row matches the header width."""
    reader = csv.reader(io.StringIO(text))
    try:
        header = next(reader)
    except StopIteration:
        raise ValueError(f"{name}: empty file, not a CSV") from None
    if len(header) < 2:
        raise ValueError(f"{name}: header has {len(header)} field(s), not a CSV")
    n = 0
    for i, row in enumerate(reader, start=2):
        if len(row) != len(header):
            raise ValueError(
                f"{name}: line {i} has {len(row)} fields, header has {len(header)}"
            )
        n += 1
    if n == 0:
        raise ValueError(f"{name}: no data rows")
    return header, n


def _validate_replacement(new_text: str, old_text: str | None, name: str) -> int:
    """Row count of the replacement; raises if it fails to parse, shrinks, or changes columns."""
    new_header, new_rows = _csv_shape(new_text, name)
    if old_text is not None:
        old_header, old_rows = _csv_shape(old_text, f"{name} (existing)")
        if set(new_header) != set(old_header):
            raise ValueError(
                f"{name}: refusing to overwrite -- column set changed "
                f"from {sorted(old_header)} to {sorted(new_header)}"
            )
        if new_rows < old_rows:
            raise ValueError(
                f"{name}: refusing to overwrite -- downloaded {new_rows} rows "
                f"< existing {old_rows} rows"
            )
    return new_rows


def refresh_martj42() -> dict[str, int]:
    """Refresh the martj42 files in the data room; returns {file: data rows}.

    All downloads are validated before any file is replaced, so a bad download
    never clobbers anything. Each replaced file leaves the prior copy at <name>.bak.
    """
    staged: list[tuple[str, bytes, int]] = []
    for name in MARTJ42_FILES:
        body = _download(MARTJ42_RAW_BASE + name)
        target = RESULTS_DIR / name
        old_text = target.read_text(encoding="utf-8") if target.exists() else None
        rows = _validate_replacement(body.decode("utf-8"), old_text, name)
        staged.append((name, body, rows))

    counts: dict[str, int] = {}
    for name, body, rows in staged:
        target = RESULTS_DIR / name
        if target.exists():
            shutil.copy2(target, target.with_name(target.name + ".bak"))
        target.write_bytes(body)
        counts[name] = rows
    return counts


def _parse_scoreboard(payload: dict, known_teams: set[str] | None) -> pl.DataFrame:
    """FINISHED matches from an ESPN scoreboard payload, in martj42 names.

    A name not in `known_teams` is kept with a warning; None skips the check.
    Scheduled, live, or malformed events are skipped.
    """
    rows = []
    for ev in payload.get("events", []):
        comps = ev.get("competitions") or []
        comp = comps[0] if comps else {}
        stype = (comp.get("status") or {}).get("type") or {}
        if not (stype.get("completed") and stype.get("state") == "post"):
            continue
        sides: dict[str, tuple[str, int]] = {}
        for c in comp.get("competitors", []):
            raw = (c.get("team") or {}).get("displayName")
            score = c.get("score")
            ha = c.get("homeAway")
            if raw is None or score is None or ha not in ("home", "away"):
                continue
            mapped = to_martj42(raw)
            if known_teams is not None and mapped not in known_teams:
                print(
                    f"WARNING: ESPN team {raw!r} -> {mapped!r} is not a known "
                    f"martj42 team name; keeping it unmapped"
                )
            sides[ha] = (mapped, int(score))
        if set(sides) != {"home", "away"}:
            print(f"WARNING: skipping malformed ESPN event {ev.get('name')!r}")
            continue
        date = dt.datetime.fromisoformat(ev["date"].replace("Z", "+00:00")).date()
        rows.append(
            {
                "date": date,
                "home_team": sides["home"][0],
                "away_team": sides["away"][0],
                "home_score": sides["home"][1],
                "away_score": sides["away"][1],
            }
        )
    return pl.DataFrame(rows, schema=ESPN_SCHEMA)


def espn_today(dates: str | None = None) -> pl.DataFrame:
    """FINISHED World Cup matches from ESPN's scoreboard, league fifa.world.

    `dates` is an optional YYYYMMDD filter, defaulting to ESPN's current window.
    Dates are the event's UTC date, which can lead the martj42 venue-local date
    by one day for late Americas kickoffs.
    """
    url = ESPN_SCOREBOARD + (f"?dates={dates}" if dates else "")
    payload = json.loads(_download(url))
    res = results_mod.load_results()
    known = set(res["home_team"].to_list()) | set(res["away_team"].to_list())
    return _parse_scoreboard(payload, known)


def _pair_within(
    df: pl.DataFrame, date: dt.date, t1: str, t2: str, tol: dt.timedelta = _DATE_TOL
) -> pl.DataFrame:
    """Rows of `df` with the unordered team pair {t1, t2} dated within tol."""
    return df.filter(
        (pl.col("date") >= date - tol)
        & (pl.col("date") <= date + tol)
        & (
            ((pl.col("home_team") == t1) & (pl.col("away_team") == t2))
            | ((pl.col("home_team") == t2) & (pl.col("away_team") == t1))
        )
    )


def espn_recent(days: int = 3) -> pl.DataFrame:
    """Finals from the last `days` ESPN scoreboard days, deduplicated.

    The plain scoreboard only shows the current day, so explicit ?dates= queries
    keep finals from rolling off the board before martj42 ingests them. Per-day
    failures warn and continue.
    """
    frames = []
    today = dt.datetime.now(dt.timezone.utc).date()
    for k in range(days):
        d = today - dt.timedelta(days=k)
        try:
            frames.append(espn_today(d.strftime("%Y%m%d")))
        except Exception as e:
            print(f"WARNING: ESPN fetch failed for {d} ({e})")
    if not frames:
        return pl.DataFrame(schema=ESPN_SCHEMA)
    return pl.concat(frames, how="vertical").unique(
        subset=["date", "home_team", "away_team"]
    )


def current_played(
    results: pl.DataFrame | None = None,
    espn_finals: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """results.played() plus ESPN finals martj42 lacks, in the martj42 schema.

    See the module docstring for the merge precedence. Pass synthetic `results`
    / `espn_finals` for offline testing; espn_finals=None fetches live.
    """
    res = results if results is not None else results_mod.load_results()
    base = results_mod.played(res)
    espn = espn_finals if espn_finals is not None else espn_recent()
    if espn.height == 0:
        return base.sort("date")

    fixtures = res.filter(pl.col("home_score").is_null())
    extra_rows: list[dict] = []
    for e in espn.iter_rows(named=True):
        t1, t2 = e["home_team"], e["away_team"]
        if _pair_within(base, e["date"], t1, t2).height:
            continue  # martj42 wins
        fx = _pair_within(fixtures, e["date"], t1, t2)
        if fx.height:
            row = fx.row(0, named=True)
            if row["home_team"] == t1:
                row["home_score"], row["away_score"] = e["home_score"], e["away_score"]
            else:  # ESPN orientation flipped vs the martj42 fixture row
                row["home_score"], row["away_score"] = e["away_score"], e["home_score"]
            extra_rows.append(row)
        else:
            print(
                f"WARNING: ESPN final {t1} v {t2} ({e['date']}) has no martj42 "
                f"fixture row; appending with guessed neutral flag"
            )
            extra_rows.append(
                {
                    "date": e["date"],
                    "home_team": t1,
                    "away_team": t2,
                    "home_score": e["home_score"],
                    "away_score": e["away_score"],
                    "tournament": "FIFA World Cup",
                    "city": None,
                    "country": None,
                    "neutral": t1 not in _HOSTS,
                }
            )
    if not extra_rows:
        return base.sort("date")
    extra = pl.DataFrame(
        [{c: r.get(c) for c in base.columns} for r in extra_rows], schema=base.schema
    )
    return pl.concat([base, extra], how="vertical").sort("date")


def current_results(
    results: pl.DataFrame | None = None,
    espn_finals: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Full martj42-shaped frame with ESPN finals merged in: every played row
    plus the still-unplayed fixture rows.

    Drop-in replacement for results.load_results() that sees same-day finals.
    A failed live fetch degrades to plain load_results() with a warning.
    """
    res = results if results is not None else results_mod.load_results()
    if espn_finals is None:
        try:
            espn_finals = espn_recent()
        except Exception as e:  # network/parse failure: degrade, don't block
            print(f"WARNING: ESPN fetch failed ({e}); using martj42 results only")
            espn_finals = pl.DataFrame(schema=ESPN_SCHEMA)
    played_now = current_played(res, espn_finals)
    fixtures = res.filter(pl.col("home_score").is_null())
    keep = [
        f
        for f in fixtures.iter_rows(named=True)
        if not _pair_within(played_now, f["date"], f["home_team"], f["away_team"]).height
    ]
    if not keep:
        return played_now.sort("date")
    fx = pl.DataFrame(
        [{c: r.get(c) for c in played_now.columns} for r in keep], schema=played_now.schema
    )
    return pl.concat([played_now, fx], how="vertical").sort("date")

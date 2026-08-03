"""Fetch data one tier at a time, so you download only what you plan to use.

  worldcup setup --list          what you have, and what each tier unlocks
  worldcup setup core            7 MB, everything the model itself needs
  worldcup setup statsbomb       380 MB, only for the xG and engine experiments
  worldcup setup transfermarkt   instructions, since Kaggle needs an account

Downloads resume. Files already on disk are skipped, so an interrupted
statsbomb fetch can be restarted without starting over.
"""

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

from worldcup.config import RESULTS_DIR, SCHEDULE_DIR, STATSBOMB_DATA, TM_ARCHIVE

sys.path.insert(0, str(Path(__file__).resolve().parent))

SB_RAW = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
SB_COMPETITION = 43  # FIFA World Cup
SB_SEASONS = {"2018": 3, "2022": 106}
_UA = {"User-Agent": "worldcup/0.1 (learning project; stdlib urllib)"}

TIERS = ("core", "statsbomb", "transfermarkt")


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6


def _tier_path(tier: str) -> Path:
    return {
        "core": RESULTS_DIR,
        "statsbomb": STATSBOMB_DATA,
        "transfermarkt": TM_ARCHIVE,
    }[tier]


def status() -> dict[str, bool]:
    events = STATSBOMB_DATA / "events"
    return {
        "core": (RESULTS_DIR / "results.csv").exists(),
        "statsbomb": events.exists() and any(events.glob("*.json")),
        "transfermarkt": (TM_ARCHIVE / "players.csv").exists(),
    }


def cmd_list() -> int:
    have = status()
    rows = [
        ("core", "7 MB", "every international match since 1872",
         "the model, the backtests, the whole forecasting pipeline"),
        ("statsbomb", "380 MB", "ball-by-ball events, 2018 and 2022 World Cups",
         "the expected-goals and match-engine experiments"),
        ("transfermarkt", "700 MB", "player values, appearances, injuries",
         "the squad-value experiments"),
    ]
    print("Data tiers\n")
    for name, size, what, unlocks in rows:
        on_disk = f", {_dir_size_mb(_tier_path(name)):.0f} MB on disk" if have[name] else ""
        print(f"  {name:<14}{size:>8}  [{'installed' if have[name] else 'not installed'}{on_disk}]")
        print(f"  {'':<14}{'':>8}  {what}")
        print(f"  {'':<14}{'':>8}  unlocks: {unlocks}\n")
    print("Start with: worldcup setup core" if not have["core"]
          else "Core is in place. The other tiers are only for the experiments.")
    return 0


def cmd_core() -> int:
    missing = [
        f for f in ("worldcup.json", "worldcup.groups.json",
                    "worldcup.stadiums.json", "worldcup.teams.json")
        if not (SCHEDULE_DIR / f).exists()
    ]
    if missing:
        print(f"ERROR: the 2026 schedule is missing from the repo: {missing}")
        print(f"Expected in {SCHEDULE_DIR}. Try a fresh clone.")
        return 1

    print(f"Downloading match results into {RESULTS_DIR}")
    print("Source: github.com/martj42/international_results, CC0, about 7 MB\n")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    from worldcup.ingest.live import refresh_martj42

    try:
        counts = refresh_martj42()
    except Exception as exc:
        print(f"ERROR: download failed: {exc}")
        print("Check your connection and try again. Nothing was overwritten.")
        return 1
    for name, rows in counts.items():
        print(f"  {name}: {rows} rows")

    print("\nChecking the data\n")
    from validate_data import main as validate

    if validate() != 0:
        return 1
    print("\nReady. Try one of these:")
    print("  worldcup backtest --year 2018")
    print("  jupyter lab notebooks/")
    return 0


def cmd_statsbomb() -> int:
    """Fetch the two World Cups from StatsBomb open-data, skipping what exists."""
    print(f"Downloading StatsBomb events into {STATSBOMB_DATA}")
    print("Source: github.com/statsbomb/open-data, free to use with attribution")
    print("to StatsBomb. About 380 MB across a few hundred files.\n")

    (STATSBOMB_DATA / "matches" / str(SB_COMPETITION)).mkdir(parents=True, exist_ok=True)
    (STATSBOMB_DATA / "events").mkdir(parents=True, exist_ok=True)
    (STATSBOMB_DATA / "lineups").mkdir(parents=True, exist_ok=True)

    match_ids: list[int] = []
    for label, season_id in SB_SEASONS.items():
        target = STATSBOMB_DATA / "matches" / str(SB_COMPETITION) / f"{season_id}.json"
        if not target.exists():
            try:
                target.write_bytes(_get(f"{SB_RAW}/matches/{SB_COMPETITION}/{season_id}.json"))
            except urllib.error.HTTPError as exc:
                print(f"ERROR: could not fetch the {label} match list: {exc}")
                return 1
        ids = [m["match_id"] for m in json.loads(target.read_text())]
        match_ids += ids
        print(f"  {label}: {len(ids)} matches")

    done = skipped = failed = 0
    for i, mid in enumerate(match_ids, 1):
        for kind in ("events", "lineups"):
            target = STATSBOMB_DATA / kind / f"{mid}.json"
            if target.exists():
                skipped += 1
                continue
            try:
                target.write_bytes(_get(f"{SB_RAW}/{kind}/{mid}.json"))
                done += 1
            except urllib.error.HTTPError as exc:
                print(f"  missing {kind}/{mid}.json ({exc.code})")
                failed += 1
        if i % 20 == 0 or i == len(match_ids):
            print(f"  {i}/{len(match_ids)} matches, {done} fetched, {skipped} already present")

    print(f"\n{done} downloaded, {skipped} skipped, {failed} unavailable")
    print(f"On disk: {_dir_size_mb(STATSBOMB_DATA):.0f} MB")
    if failed:
        print("Re-run to retry the missing files. Everything already fetched is kept.")
    print("\nUnlocked: experiments/ablate_xg.py and experiments/ablate_engine.py")
    return 0


def cmd_transfermarkt() -> int:
    print("Transfermarkt data needs a free Kaggle account, so this one cannot be")
    print("automated. Only the squad-value experiments use it.\n")
    print("  1. Sign in at kaggle.com")
    print("  2. Download kaggle.com/datasets/davidcariboo/player-scores")
    print(f"  3. Unzip the CSVs directly into:\n       {TM_ARCHIVE}\n")
    print("You should end up with players.csv, player_valuations.csv,")
    print("appearances.csv, games.csv and the rest sitting alongside each other.")
    print("\nCheck it worked with: worldcup setup --list")
    print("Unlocked: experiments/ablate_value.py and experiments/ablate_situational.py")
    return 0


def main() -> int:
    args = sys.argv[1:]
    if not args or args[0] in ("--list", "-l", "list"):
        return cmd_list()
    tier = args[0]
    if tier not in TIERS:
        print(f"Unknown tier {tier!r}. Choose from {', '.join(TIERS)}, or --list.")
        return 1
    return {
        "core": cmd_core,
        "statsbomb": cmd_statsbomb,
        "transfermarkt": cmd_transfermarkt,
    }[tier]()


if __name__ == "__main__":
    sys.exit(main())

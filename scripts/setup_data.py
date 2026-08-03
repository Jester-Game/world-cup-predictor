"""One-time setup: fetch the match archive the model trains on.

Downloads martj42's international results (CC0, about 13 MB) into data/raw and
then runs the data gate. The 2026 fixture list ships with the repo, so this is
the only download needed. Safe to re-run: it refreshes to the latest data and
keeps a .bak of anything it replaces.

Run: uv run octopaul setup
"""

import sys
from pathlib import Path

from octopaul.config import RESULTS_DIR, SCHEDULE_DIR

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> int:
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
    print("Source: github.com/martj42/international_results, CC0, about 13 MB\n")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    from octopaul.ingest.live import refresh_martj42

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
    print("\nReady. Try:")
    print("  uv run octopaul backtest --tournament 'FIFA World Cup' --year 2018")
    print("  uv run octopaul show")
    return 0


if __name__ == "__main__":
    sys.exit(main())

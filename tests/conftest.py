"""Skip the experiment tests when their optional data tier is not installed.

Core is all you need for the model, so `pytest` on a fresh clone should be green
rather than red with downloads you were never asked to make. Install a tier and
its tests start running: `worldcup setup statsbomb`.
"""

import pytest

from worldcup.config import STATSBOMB_DATA, TM_ARCHIVE

TIER_PATHS = {
    "statsbomb": STATSBOMB_DATA / "events",
    "transfermarkt": TM_ARCHIVE / "players.csv",
}

# Test module stem -> the tier it needs.
NEEDS_TIER = {
    "test_xg_ratings": "statsbomb",
    "test_engine": "statsbomb",
    "test_situational": "transfermarkt",
    "test_value_stack": "transfermarkt",
}


def _installed(tier: str) -> bool:
    path = TIER_PATHS[tier]
    return any(path.glob("*.json")) if path.is_dir() else path.exists()


def pytest_collection_modifyitems(items):
    for item in items:
        tier = NEEDS_TIER.get(item.path.stem)
        if tier and not _installed(tier):
            item.add_marker(
                pytest.mark.skip(reason=f"needs the {tier} data: worldcup setup {tier}")
            )

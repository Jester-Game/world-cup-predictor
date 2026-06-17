"""Exploratory Monte Carlo -> JSON on stdout. NEVER writes predictions/.

Run as a clean subprocess (the server calls it this way) for on-demand
exploration; the committed record comes only from run_predictions.py.

Usage: python scripts/exploratory_sim.py <sims> [seed]
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_predictions as rp  # noqa: E402


def main() -> int:
    sims = max(500, min(int(sys.argv[1]) if len(sys.argv) > 1 else 5000, 50_000))
    inputs = rp.load_inputs()
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else int(time.time()) % 100_000
    counts = rp.simulate(inputs, sims, seed)
    probs = rp.tournament_probs(counts, sims)
    print(
        json.dumps(
            {
                "sims": sims,
                "seed": seed,
                "data_cutoff": str(inputs["data_cutoff"]),
                "exploratory": True,
                "top": probs.head(16).to_dicts(),
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Capture one odds snapshot: exactly 2 API requests (h2h + outrights), no loops.

Run sparingly — the free tier is 500 requests/month and each invocation spends
2 of them. Prints requests remaining and the top championship favorites with
proportionally de-vigged win probabilities (median across bookmakers).
"""

import numpy as np

from octopaul.eval.metrics import devig_proportional
from octopaul.eval.odds import fetch_h2h, fetch_outrights


def outright_favorites(outrights: list, top_n: int = 10) -> list[tuple[str, float, int]]:
    per_team: dict[str, list[float]] = {}
    for event in outrights:
        for bookmaker in event.get("bookmakers", []):
            for market in bookmaker.get("markets", []):
                if market.get("key") != "outrights":
                    continue
                outcomes = market.get("outcomes", [])
                probs = devig_proportional([o["price"] for o in outcomes])
                for outcome, p in zip(outcomes, probs):
                    per_team.setdefault(outcome["name"], []).append(float(p))
    rows = [(team, float(np.median(ps)), len(ps)) for team, ps in per_team.items()]
    rows.sort(key=lambda r: r[1], reverse=True)
    return rows[:top_n]


def main() -> None:
    h2h, remaining_after_h2h = fetch_h2h()
    outrights, remaining = fetch_outrights()

    print(f"h2h events: {len(h2h)}")
    print(f"outright events: {len(outrights)}")
    print(f"requests remaining after h2h: {remaining_after_h2h}")
    print(f"requests remaining after outrights: {remaining}")

    print("\nChampionship favorites (de-vigged, median across bookmakers):")
    for team, prob, n_books in outright_favorites(outrights):
        print(f"  {team:<15s} {prob:6.2%}  ({n_books} books)")


if __name__ == "__main__":
    main()

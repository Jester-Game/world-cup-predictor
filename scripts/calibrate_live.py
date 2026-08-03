"""Report the live calibration fit on worldcup's scored 2026 predictions.

Fits a temperature on every match played so far and prints whether it helps out
of sample, plus a favorite-bucket reliability table. The same fit is applied
automatically inside run_predictions, gated so it only changes the forecast
when leave-one-out cross-validation proves it lowers held-out Brier.

Run: uv run --no-sync python scripts/calibrate_live.py
"""

import sys

import numpy as np

from worldcup.eval import live_calibration as lc


def main() -> int:
    p, y = lc.load_scored()
    n = len(y)
    if n < 5:
        print(f"only {n} scored matches, too few to calibrate")
        return 0
    info = lc.fit_live()
    print(f"=== live calibration on {n} scored 2026 matches ===")
    state = (
        "overconfident, soften" if info["t_full"] > 1.05
        else "underconfident, sharpen" if info["t_full"] < 0.95
        else "already well calibrated"
    )
    print(f"fitted temperature T = {info['t_full']:.3f}  ({state})")
    print(f"leave-one-out mean Brier: raw {info['loo_brier_raw']:.4f}  vs  "
          f"calibrated {info['loo_brier_calibrated']:.4f}")
    fav_p = p.max(axis=1)
    hit = (p.argmax(axis=1) == y).astype(float)
    print("\nfavorite-bucket reliability (model said X, reality said Y):")
    for lo, hi in [(0.33, 0.5), (0.5, 0.65), (0.65, 0.8), (0.8, 1.01)]:
        m = (fav_p >= lo) & (fav_p < hi)
        if m.sum():
            print(f"  predicted {lo:.2f}-{hi:.2f}: said {fav_p[m].mean():.1%}, "
                  f"won {hit[m].mean():.1%}  (n={int(m.sum())})")
    if info["helps"]:
        print(f"\nGATE OPEN: forecasts apply shrunk T = {info['t_apply']:.3f}")
    else:
        print("\nGATE CLOSED: no validated gain, forecasts stay raw Dixon-Coles")
    return 0


if __name__ == "__main__":
    sys.exit(main())

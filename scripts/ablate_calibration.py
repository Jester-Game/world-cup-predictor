"""Does a CALIBRATION layer on top of Dixon-Coles improve out-of-sample 1X2
predictions? A rigorous, leak-free ablation.

Motivation (live ledger): octopaul is OVERCONFIDENT on favourites and
UNDERWEIGHTS draws — it priced Switzerland at 89.3% (market 80.1%) and the draw
at 8.0% (market 14.1%) vs Qatar and lost the row when it drew; it similarly
underweighted the Canada–Bosnia draw. A clearly-reported NULL is a fully
successful, honest outcome here — the question is whether calibration EARNS
being wired into the live model, not whether we can make it look good.

For each held-out World Cup (2022, 2018) this scores, on exactly the same 64
matches and outcome rules as scripts/backtest.py / scripts/ablate_value.py:

- B1            time-decayed Dixon-Coles at xi = 0.0018 (the backtest baseline)
- C_temp        temperature scaling   p_i' ∝ p_i^(1/T)
- C_shrink      linear shrinkage       p' = (1-a)p + a·r, r = pre-cutoff H/D/A rate
- C_platt       matrix-Platt           softmax(W·ln p + b)  (draw-targeted general map)
- uniform       (1/3, 1/3, 1/3), added by the harness.

CRITICAL leakage discipline. The calibration parameters are fit on DC
probabilities that are themselves OUT-OF-SAMPLE for the fitting matches — yearly
time folds exactly like scripts/ablate_value.py: a fold's DC model is fitted
through the fold cutoff and produces probabilities only for the FOLLOWING year
of internationals. Fitting on in-sample DC probs would let the map memorize. The
shrinkage base rate r is the empirical H/D/A frequency of those same pre-cutoff
fold matches. Every training frame passes assert_no_leakage; the held-out WC is
never touched during fitting. Outcomes use the backtest convention: the
120-minute score decides, so a shootout is a DRAW (martj42 records the score
before shootouts, and this is cross-checked against shootouts.csv).

Beyond the headline paired differences this prints two diagnostics that test the
ledger's claims directly:
- DRAW calibration: bin matches by predicted draw probability, compare predicted
  vs realized draw frequency — is B1 really underweighting draws, or were
  Qatar / Canada just variance?
- FAVOURITE-bucket reliability: among predictions > 0.7 on the top outcome,
  predicted vs realized — is B1 genuinely overconfident on favourites?

Outputs: data/processed/backtests/<tournament>_calibration.csv (per-match,
per-model) plus printed fold summaries, fitted parameters (the overconfidence
verdict T), mean metrics, paired differences with standard errors, and the two
diagnostics — for each tournament and pooled.
"""

import argparse
import datetime as dt
import math

import numpy as np
import polars as pl

from octopaul.config import PROCESSED
from octopaul.eval.ablation import assert_no_leakage, score_models, summarize
from octopaul.ingest import results as results_mod
from octopaul.models import dixon_coles
from octopaul.models.calibration import (
    fit_platt,
    fit_shrinkage,
    fit_temperature,
)

XI = 0.0018
N_GROUP_MATCHES = 48
TRAIN_START_YEARS = 4  # calibration folds reach back at most this far
MIN_DC_WINDOW_DAYS = 365  # drop folds whose DC training window is shorter
OUT_DIR = PROCESSED / "backtests"

B1 = f"B1_dc_xi{XI:.4f}"
DRAW_BINS = ((0.0, 0.18), (0.18, 0.24), (0.24, 0.30), (0.30, 1.0))
FAVOURITE_THRESHOLD = 0.7

# Known first-match dates, used to VERIFY the data-derived cutoff
# (identical to scripts/backtest.py and scripts/ablate_value.py).
TOURNAMENTS = {
    "wc2022": (2022, dt.date(2022, 11, 20)),
    "wc2018": (2018, dt.date(2018, 6, 14)),
}


# ---------------------------------------------------------------------------
# replicated verbatim-in-spirit from scripts/backtest.py so all scripts score
# the SAME matches under the SAME outcome rules (scripts are not a package).
# ---------------------------------------------------------------------------


def build_outcomes(wc: pl.DataFrame, shootouts: pl.DataFrame) -> pl.DataFrame:
    """Attach outcome_idx (0 home / 1 draw / 2 away on the 120' score) and
    stage; cross-check shootout rows really are level in results.csv."""
    so = wc.join(
        shootouts, on=["date", "home_team", "away_team"], how="inner"
    ).filter(pl.col("home_score") != pl.col("away_score"))
    if so.height:
        raise AssertionError(
            "outcome definition violated: shootout match(es) with unequal "
            f"score in results.csv:\n{so}"
        )
    wc = wc.sort("date", maintain_order=True).with_columns(
        pl.when(pl.col("home_score") > pl.col("away_score"))
        .then(0)
        .when(pl.col("home_score") < pl.col("away_score"))
        .then(2)
        .otherwise(1)
        .alias("outcome_idx"),
        pl.when(pl.arange(0, wc.height) < N_GROUP_MATCHES)
        .then(pl.lit("group"))
        .otherwise(pl.lit("knockout"))
        .alias("stage"),
    )
    if wc["date"][N_GROUP_MATCHES - 1] >= wc["date"][N_GROUP_MATCHES]:
        raise AssertionError("group/knockout date boundary is not clean")
    return wc


def outcome_expr() -> pl.Expr:
    return (
        pl.when(pl.col("home_score") > pl.col("away_score"))
        .then(0)
        .when(pl.col("home_score") < pl.col("away_score"))
        .then(2)
        .otherwise(1)
        .alias("outcome_idx")
    )


def paired_diff(
    per_match: pl.DataFrame, model_a: str, model_b: str, metric: str
) -> tuple[float, float, int]:
    """Mean(metric_a - metric_b) paired by match, its standard error, n."""
    keys = ["date", "home_team", "away_team"]
    a = per_match.filter(pl.col("model") == model_a).select(*keys, metric)
    b = per_match.filter(pl.col("model") == model_b).select(*keys, metric)
    d = (
        a.join(b, on=keys, how="inner", suffix="_b")
        .select((pl.col(metric) - pl.col(f"{metric}_b")).alias("d"))["d"]
        .to_numpy()
    )
    n = len(d)
    se = float(d.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
    return float(d.mean()), se, n


# ---------------------------------------------------------------------------
# calibration training: time-folded out-of-sample DC probabilities, pre-cutoff
# only (mirrors ablate_value.build_stack_training).
# ---------------------------------------------------------------------------


def build_calibration_training(
    playable: pl.DataFrame, cutoff: dt.date
) -> pl.DataFrame:
    """One row per pre-cutoff international where a fold's DC model — fitted
    only through the fold cutoff — knows both teams: (p_home, p_draw, p_away,
    outcome_idx). The DC probs are out-of-sample for the row's match.
    """
    fold_cutoffs = []
    for years_back in range(TRAIN_START_YEARS, 0, -1):
        fc = cutoff - dt.timedelta(days=365 * years_back)
        if (fc - dixon_coles.TRAIN_START).days >= MIN_DC_WINDOW_DAYS:
            fold_cutoffs.append(fc)
    if not fold_cutoffs:
        raise AssertionError("no usable calibration-training folds before cutoff")

    frames = []
    for k, fc in enumerate(fold_cutoffs):
        fold_end = fold_cutoffs[k + 1] if k + 1 < len(fold_cutoffs) else cutoff
        train = playable.filter(pl.col("date") <= fc)
        assert_no_leakage(train, fc)
        dc = dixon_coles.fit(results=train, through=fc, xi=XI)
        known = set(dc.teams)
        fold = playable.filter(
            (pl.col("date") > fc)
            & (pl.col("date") <= fold_end)
            & pl.col("home_team").is_in(sorted(known))
            & pl.col("away_team").is_in(sorted(known))
        ).with_columns(outcome_expr())
        assert_no_leakage(fold, cutoff)  # fold is strictly pre-cutoff too

        probs = [
            dc.outcome_probs(r["home_team"], r["away_team"], r["neutral"])
            for r in fold.iter_rows(named=True)
        ]
        frames.append(
            fold.select("date", "home_team", "away_team", "outcome_idx").with_columns(
                pl.Series("p_home", [p[0] for p in probs]),
                pl.Series("p_draw", [p[1] for p in probs]),
                pl.Series("p_away", [p[2] for p in probs]),
            )
        )
        print(
            f"  fold {k + 1}: DC through {fc} (n_train={dc.n_train}), "
            f"scored ({fc}, {fold_end}]: {fold.height} OOS matches"
        )
    return pl.concat(frames)


# ---------------------------------------------------------------------------
# diagnostics
# ---------------------------------------------------------------------------


def draw_calibration_table(per_match: pl.DataFrame, model: str) -> pl.DataFrame:
    """Bin matches by the model's predicted draw probability; compare it to the
    realized draw frequency. Tests the 'draws are underweighted' claim: if
    realized_draw_freq systematically exceeds mean_pred_draw, the model under-
    predicts draws."""
    rows = per_match.filter(pl.col("model") == model)
    pd = rows["p_draw"].to_numpy()
    is_draw = (rows["outcome_idx"].to_numpy() == 1).astype(float)
    out = []
    for lo, hi in DRAW_BINS:
        m = (pd >= lo) & (pd < hi if hi < 1.0 else pd <= hi)
        out.append(
            {
                "draw_p_bucket": f"[{lo:.2f}, {hi:.2f})",
                "n": int(m.sum()),
                "mean_pred_draw": float(pd[m].mean()) if m.any() else float("nan"),
                "realized_draw_freq": float(is_draw[m].mean())
                if m.any()
                else float("nan"),
            }
        )
    overall = {
        "draw_p_bucket": "ALL",
        "n": int(len(pd)),
        "mean_pred_draw": float(pd.mean()),
        "realized_draw_freq": float(is_draw.mean()),
    }
    return pl.DataFrame([*out, overall])


def favourite_reliability(per_match: pl.DataFrame, model: str) -> dict:
    """Among predictions with top-outcome probability > FAVOURITE_THRESHOLD,
    mean predicted vs realized hit rate. Overconfidence ⇒ realized < predicted."""
    rows = per_match.filter(pl.col("model") == model)
    p = rows.select("p_home", "p_draw", "p_away").to_numpy()
    fav_p = p.max(axis=1)
    fav_idx = p.argmax(axis=1)
    hit = (fav_idx == rows["outcome_idx"].to_numpy()).astype(float)
    m = fav_p > FAVOURITE_THRESHOLD
    return {
        "model": model,
        "n_favourites": int(m.sum()),
        "mean_pred": float(fav_p[m].mean()) if m.any() else float("nan"),
        "realized": float(hit[m].mean()) if m.any() else float("nan"),
    }


# ---------------------------------------------------------------------------
# per-tournament run
# ---------------------------------------------------------------------------


def run_tournament(
    name: str, results: pl.DataFrame, shootouts: pl.DataFrame
) -> pl.DataFrame:
    year, known_start = TOURNAMENTS[name]
    playable = results_mod.played(results)

    wc = playable.filter(
        (pl.col("tournament") == "FIFA World Cup") & (pl.col("date").dt.year() == year)
    ).sort("date", maintain_order=True)
    if wc.height != 64:
        raise AssertionError(f"{name}: expected 64 matches, found {wc.height}")
    first = wc["date"].min()
    if first != known_start:
        raise AssertionError(
            f"{name}: data-derived start {first} != known start {known_start}"
        )
    cutoff = first - dt.timedelta(days=1)
    wc = build_outcomes(wc, shootouts)

    print(f"\n{'=' * 72}\n{name}: cutoff {cutoff}, test n={wc.height}")

    # ---- calibration training (pre-cutoff, DC out-of-sample via time folds) --
    print(f"\n--- {name}: calibration training folds ---")
    train_rows = build_calibration_training(playable, cutoff)
    dc_probs = train_rows.select("p_home", "p_draw", "p_away").to_numpy()
    y = train_rows["outcome_idx"].to_numpy()
    base_rate = np.array([(y == k).mean() for k in range(3)])
    print(
        f"  calibration fit set: n={len(y)}  "
        f"empirical H/D/A rate = "
        f"({base_rate[0]:.3f}, {base_rate[1]:.3f}, {base_rate[2]:.3f})"
    )

    temp = fit_temperature(dc_probs, y)
    shrink = fit_shrinkage(dc_probs, y, base_rate=base_rate)
    platt = fit_platt(dc_probs, y)
    print(f"  C_temp     {temp.summary()}")
    print(f"  C_shrink   {shrink.summary()}")
    print(f"  C_platt    {platt.summary()}")

    # ---- B1: the backtest baseline DC, fitted through the real cutoff ----
    train = playable.filter(pl.col("date") <= cutoff)
    assert_no_leakage(train, cutoff)
    b1 = dixon_coles.fit(results=train, through=cutoff, xi=XI)

    # verify each map reduces to B1 at its null parameter on a real fixture
    from octopaul.models.calibration import (
        PlattCalibration,
        ShrinkageCalibration,
        TemperatureScaling,
    )

    probe = b1.outcome_probs(wc["home_team"][0], wc["away_team"][0], wc["neutral"][0])
    assert np.allclose(TemperatureScaling(1.0).predict(probe), probe, atol=1e-12)
    assert np.allclose(
        ShrinkageCalibration(0.0, tuple(base_rate)).predict(probe), probe, atol=1e-12
    )
    assert np.allclose(PlattCalibration().predict(probe), probe, atol=1e-12)

    def b1_probs(home: str, away: str, neutral: bool) -> tuple[float, float, float]:
        return b1.outcome_probs(home, away, neutral)

    def c_temp_probs(home: str, away: str, neutral: bool) -> tuple[float, float, float]:
        return temp.predict(b1.outcome_probs(home, away, neutral))

    def c_shrink_probs(home: str, away: str, neutral: bool) -> tuple[float, float, float]:
        return shrink.predict(b1.outcome_probs(home, away, neutral))

    def c_platt_probs(home: str, away: str, neutral: bool) -> tuple[float, float, float]:
        return platt.predict(b1.outcome_probs(home, away, neutral))

    matches = wc.select(
        "date", "home_team", "away_team", "neutral", "outcome_idx", "stage"
    )
    per_match, summary_all = score_models(
        matches,
        {
            B1: b1_probs,
            "C_temp": c_temp_probs,
            "C_shrink": c_shrink_probs,
            "C_platt": c_platt_probs,
        },
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{name}_calibration.csv"
    per_match.write_csv(out_path)
    print(f"wrote {out_path}")

    print(f"\n--- {name}: all 64 matches ---")
    print(summary_all)
    print(f"\n--- {name}: group stage only ---")
    print(summarize(per_match.filter(pl.col("stage") == "group")))

    report_paired(per_match, name)
    report_diagnostics(per_match, name)
    return per_match


def report_paired(per_match: pl.DataFrame, label: str) -> None:
    print(f"\n--- {label}: paired differences vs {B1} (calibrated - DC) ---")
    for model in ("C_temp", "C_shrink", "C_platt"):
        parts = []
        for metric in ("brier", "log_loss", "rps"):
            mean, se, n = paired_diff(per_match, model, B1, metric)
            parts.append(f"{metric} {mean:+.4f}±{se:.4f}")
        print(f"  {model} - {B1} (n={n}): " + "  ".join(parts))


def report_diagnostics(per_match: pl.DataFrame, label: str) -> None:
    print(f"\n--- {label}: DRAW calibration for {B1} (is the model under-drawing?) ---")
    print(draw_calibration_table(per_match, B1))
    print(
        f"\n--- {label}: FAVOURITE reliability, top-prob > {FAVOURITE_THRESHOLD} "
        "(overconfidence ⇒ realized < predicted) ---"
    )
    rel = pl.DataFrame(
        [favourite_reliability(per_match, m) for m in (B1, "C_temp", "C_platt")]
    )
    print(rel)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--tournament", choices=["wc2022", "wc2018", "both"], default="both"
    )
    args = parser.parse_args()
    names = list(TOURNAMENTS) if args.tournament == "both" else [args.tournament]

    results = results_mod.load_results()
    shootouts = results_mod.load_shootouts()

    tables = [run_tournament(name, results, shootouts) for name in names]

    if len(tables) > 1:
        pooled = pl.concat(tables)
        n_matches = pooled.height // pooled["model"].n_unique()
        print(f"\n{'=' * 72}\npooled across {', '.join(names)} (n = {n_matches} matches)")
        print(summarize(pooled))
        report_paired(pooled, "pooled")
        report_diagnostics(pooled, "pooled")


if __name__ == "__main__":
    main()

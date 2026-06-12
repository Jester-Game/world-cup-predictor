"""Out-of-sample backtest + ablation: which model layers earn their keep?

For each held-out World Cup (2022, 2018) every model is fit ONLY on matches
dated on/before the day before that tournament's first match, then scored on
all 64 tournament matches with brier / log loss / RPS (octopaul.eval.metrics)
via the shared harness in octopaul.eval.ablation.

Models:
- B0  Elo ratings (full history) + softmax outcome head (trained since 2000).
- B1  Time-decayed Dixon-Coles at xi in {0.0009, 0.0018, 0.0036} per day.
- uniform (1/3, 1/3, 1/3), added automatically by the harness.

============================ OUTCOME DEFINITION ============================
martj42 results.csv records the score AFTER extra time but BEFORE penalty
shootouts. A knockout match decided on penalties therefore appears with a
level score, and its 120-minute outcome is a DRAW for scoring purposes —
that is the event the 1X2 models are predicting. shootouts.csv only says
who advanced. This script cross-checks every World Cup shootout row against
results.csv and aborts if any has an unequal score, so a silent upstream
data change cannot corrupt the outcome labels.
============================================================================

No-leakage discipline: the training frame passed to every fit is filtered to
date <= cutoff and then re-checked with assert_no_leakage, which raises if
any training row postdates the cutoff. The cutoff itself is DERIVED from the
data (first tournament match minus one day) and verified against the known
start dates (2022-11-20, 2018-06-14) so a data revision cannot silently move
the split.

Host rows (Qatar / Russia) are non-neutral in martj42 and are scored as
such; the remaining matches are neutral. Orientation (home/away) is taken
verbatim from the martj42 rows.

Outputs: data/processed/backtests/<tournament>.csv (per-match, per-model)
plus printed summaries — all matches and group-stage-only tables, the paired
mean difference (best-xi Dixon-Coles minus B0) with its standard error, and
a favourite-probability calibration readout.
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
from octopaul.models.elo_outcome import fit_elo_outcome

XI_GRID = (0.0009, 0.0018, 0.0036)
N_GROUP_MATCHES = 48  # 32-team format: first 48 matches by date are groups
CALIBRATION_BINS = ((1 / 3, 0.45), (0.45, 0.60), (0.60, 0.80), (0.80, 1.0))
OUT_DIR = PROCESSED / "backtests"

# Known first-match dates, used to VERIFY the data-derived cutoff.
TOURNAMENTS = {
    "wc2022": (2022, dt.date(2022, 11, 20)),
    "wc2018": (2018, dt.date(2018, 6, 14)),
}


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
        (pl.arange(0, wc.height) < N_GROUP_MATCHES).alias("is_group"),
        pl.when(pl.arange(0, wc.height) < N_GROUP_MATCHES)
        .then(pl.lit("group"))
        .otherwise(pl.lit("knockout"))
        .alias("stage"),
    )
    # Group and knockout never share a date; guards the first-48 split.
    if wc["date"][N_GROUP_MATCHES - 1] >= wc["date"][N_GROUP_MATCHES]:
        raise AssertionError("group/knockout date boundary is not clean")
    return wc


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


def calibration_table(per_match: pl.DataFrame, model: str) -> pl.DataFrame:
    """Bucket the predicted favourite probability and compare it to how
    often the favourite actually won the bucket."""
    rows = per_match.filter(pl.col("model") == model)
    fav_p = rows.select(pl.max_horizontal("p_home", "p_draw", "p_away")).to_series().to_numpy()
    fav_idx = rows.select("p_home", "p_draw", "p_away").to_numpy().argmax(axis=1)
    hit = (fav_idx == rows["outcome_idx"].to_numpy()).astype(float)
    out = []
    for lo, hi in CALIBRATION_BINS:
        m = (fav_p >= lo) & (fav_p < hi if hi < 1.0 else fav_p <= hi)
        out.append(
            {
                "bucket": f"[{lo:.2f}, {hi:.2f})",
                "n": int(m.sum()),
                "mean_predicted": float(fav_p[m].mean()) if m.any() else float("nan"),
                "realized_freq": float(hit[m].mean()) if m.any() else float("nan"),
            }
        )
    return pl.DataFrame(out)


def run_tournament(name: str, results: pl.DataFrame, shootouts: pl.DataFrame) -> pl.DataFrame:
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

    # ---- strict no-leakage: filter, then re-assert ----
    train = playable.filter(pl.col("date") <= cutoff)
    assert_no_leakage(train, cutoff)

    wc = build_outcomes(wc, shootouts)

    print(f"\n{'=' * 72}\n{name}: cutoff {cutoff}, train n={train.height}, test n={wc.height}")

    # ---- B0: Elo + softmax outcome head ----
    b0 = fit_elo_outcome(train, through=cutoff)
    teams = set(wc["home_team"]) | set(wc["away_team"])
    missing = sorted(t for t in teams if t not in b0.ratings)
    if missing:
        raise AssertionError(f"{name}: teams without Elo history: {missing}")

    def b0_probs(home: str, away: str, neutral: bool) -> tuple[float, float, float]:
        return b0.probs(b0.ratings[home], b0.ratings[away], neutral)

    model_probs = {"B0_elo_outcome": b0_probs}

    # ---- B1: Dixon-Coles xi grid ----
    for xi in XI_GRID:
        dc = dixon_coles.fit(results=train, through=cutoff, xi=xi)
        model_probs[f"B1_dc_xi{xi:.4f}"] = dc.outcome_probs

    matches = wc.select(
        "date", "home_team", "away_team", "neutral", "outcome_idx", "stage"
    )
    per_match, summary_all = score_models(matches, model_probs)

    out_path = OUT_DIR / f"{name}.csv"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    per_match.write_csv(out_path)
    print(f"wrote {out_path}")

    summary_group = summarize(per_match.filter(pl.col("stage") == "group"))
    print(f"\n--- {name}: all 64 matches ---")
    print(summary_all)
    print(f"\n--- {name}: group stage only ---")
    print(summary_group)

    report_pairing_and_calibration(per_match, label=name)
    return per_match


def best_b1(per_match: pl.DataFrame) -> str:
    """Best Dixon-Coles variant by mean brier over the given rows."""
    return (
        summarize(per_match.filter(pl.col("model").str.starts_with("B1_")))
        .sort("brier")["model"][0]
    )


def report_pairing_and_calibration(per_match: pl.DataFrame, label: str) -> None:
    winner = best_b1(per_match)
    print(f"\n--- {label}: paired difference, {winner} minus B0_elo_outcome ---")
    for metric in ("brier", "log_loss", "rps"):
        mean, se, n = paired_diff(per_match, winner, "B0_elo_outcome", metric)
        print(f"{metric:>8}: mean diff {mean:+.4f}  se {se:.4f}  n={n}")
    for model in ("B0_elo_outcome", winner):
        print(f"\n--- {label}: favourite-prob calibration, {model} ---")
        print(calibration_table(per_match, model))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--tournament",
        choices=["wc2022", "wc2018", "both"],
        default="both",
    )
    args = parser.parse_args()
    names = list(TOURNAMENTS) if args.tournament == "both" else [args.tournament]

    results = results_mod.load_results()
    shootouts = results_mod.load_shootouts()

    tables = [run_tournament(name, results, shootouts) for name in names]

    if len(tables) > 1:
        pooled = pl.concat(tables)
        print(f"\n{'=' * 72}\npooled across {', '.join(names)} (n = {pooled.height // pooled['model'].n_unique()} matches)")
        print(summarize(pooled))
        report_pairing_and_calibration(pooled, label="pooled")


if __name__ == "__main__":
    main()

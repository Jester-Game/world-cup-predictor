"""Out-of-sample backtest + ablation: which model layers earn their keep?

Each held-out World Cup (2022, 2018) is fit only on matches dated on/before the
day before its first match, then scored on all 64 matches with brier/log_loss/rps
via octopaul.eval.ablation. Models: B0 Elo + softmax head; B1 time-decayed
Dixon-Coles over xi in {0.0009, 0.0018, 0.0036}; uniform (added by the harness).

OUTCOME DEFINITION: martj42 results.csv records the score after extra time but
before penalties, so a knockout decided on penalties is a DRAW for scoring;
shootouts.csv only says who advanced. Every WC shootout row is cross-checked
against results.csv and aborts on an unequal score. The cutoff is derived from
the data (first match minus a day) and verified against known start dates
(2022-11-20, 2018-06-14); training is re-checked with assert_no_leakage. Host
rows (Qatar/Russia) are non-neutral; orientation is taken verbatim from martj42.

Outputs: data/processed/backtests/<tournament>.csv plus printed summaries.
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
CALIBRATION_BINS = ((1 / 3, 0.45), (0.45, 0.60), (0.60, 0.80), (0.80, 1.0))
OUT_DIR = PROCESSED / "backtests"
MIN_MATCHES = 8
TRAIN_YEARS = 11  # Dixon-Coles span, matching the live 2026 model
HEAD_YEARS = 26  # Elo outcome-head span, matching the live 2026 model

# Total matches -> group matches, for the formats where the group stage is a
# clean prefix by date. Anything else is scored whole, with no stage split.
KNOWN_FORMATS = {
    64: 48,   # 32 teams, 1998 to 2022
    52: 36,   # 24 teams, 1986 to 1994
    104: 72,  # 48 teams, 2026
}

# First-match dates we can verify the data against. Absent means the cutoff is
# taken from the data alone, which the leakage assert still protects.
KNOWN_STARTS = {
    ("FIFA World Cup", 2022): dt.date(2022, 11, 20),
    ("FIFA World Cup", 2018): dt.date(2018, 6, 14),
}


def build_outcomes(wc: pl.DataFrame, shootouts: pl.DataFrame) -> pl.DataFrame:
    """Attach outcome_idx (0 home / 1 draw / 2 away on the 120' score) and stage.

    Stage is split only for the formats in KNOWN_FORMATS, where the group stage
    is a clean prefix by date and the boundary falls between two distinct dates.
    Every other format is labelled "all" and scored whole.
    """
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
        .alias("outcome_idx")
    )

    n_group = KNOWN_FORMATS.get(wc.height)
    # A clean boundary means the last group match predates the first knockout.
    if n_group is not None and wc["date"][n_group - 1] >= wc["date"][n_group]:
        n_group = None
    if n_group is None:
        return wc.with_columns(pl.lit("all").alias("stage"))
    return wc.with_columns(
        pl.when(pl.arange(0, wc.height) < n_group)
        .then(pl.lit("group"))
        .otherwise(pl.lit("knockout"))
        .alias("stage")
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


def calibration_table(per_match: pl.DataFrame, model: str) -> pl.DataFrame:
    """Bucket the predicted favourite probability against how often the favourite won."""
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


def run_tournament(
    tournament: str, year: int, results: pl.DataFrame, shootouts: pl.DataFrame
) -> pl.DataFrame:
    name = f"{tournament.replace(' ', '_').lower()}_{year}"
    playable = results_mod.played(results)

    wc = playable.filter(
        (pl.col("tournament") == tournament) & (pl.col("date").dt.year() == year)
    ).sort("date", maintain_order=True)
    if wc.height < MIN_MATCHES:
        raise SystemExit(
            f"{tournament} {year}: found {wc.height} matches, need at least "
            f"{MIN_MATCHES} to score. Try --list to see what is available."
        )

    first = wc["date"].min()
    known_start = KNOWN_STARTS.get((tournament, year))
    if known_start is not None and first != known_start:
        raise AssertionError(
            f"{name}: data-derived start {first} != known start {known_start}"
        )
    cutoff = first - dt.timedelta(days=1)

    # No-leakage: filter, then re-assert.
    train = playable.filter(pl.col("date") <= cutoff)
    assert_no_leakage(train, cutoff)

    wc = build_outcomes(wc, shootouts)

    print(f"\n{'=' * 72}\n{name}: cutoff {cutoff}, train n={train.height}, test n={wc.height}")

    # Both baselines normally start from a fixed calendar date chosen for the
    # 2026 model. Older editions predate those dates, so each window is rebased
    # to give this edition the same span of history the live model had.
    head_start = dt.date(first.year - HEAD_YEARS, 1, 1)
    train_start = dt.date(first.year - TRAIN_YEARS, 1, 1)

    # B0: Elo + softmax outcome head. Ratings stream from all history; only the
    # head's fitting window is rebased.
    b0 = fit_elo_outcome(train, through=cutoff, train_start=head_start)

    def b0_probs(home: str, away: str, neutral: bool) -> tuple[float, float, float]:
        return b0.probs(b0.ratings[home], b0.ratings[away], neutral)

    model_probs = {"B0_elo_outcome": b0_probs}

    # B1: Dixon-Coles xi grid.
    scoreable = set(b0.ratings)
    for xi in XI_GRID:
        dc = dixon_coles.fit(results=train, through=cutoff, xi=xi, train_start=train_start)
        model_probs[f"B1_dc_xi{xi:.4f}"] = dc.outcome_probs
        scoreable &= set(dc.teams)

    # Early editions field debutants, and Dixon-Coles also drops teams with too
    # few prior matches to rate. Every model must be able to price a match for
    # the comparison to be paired, so drop the rest and say how many.
    unrated = sorted(
        t for t in set(wc["home_team"]) | set(wc["away_team"]) if t not in scoreable
    )
    if unrated:
        before = wc.height
        wc = wc.filter(
            ~pl.col("home_team").is_in(unrated) & ~pl.col("away_team").is_in(unrated)
        )
        print(
            f"  {before - wc.height} of {before} match(es) dropped, too little "
            f"prior history for: {', '.join(unrated)}"
        )
        if wc.height < MIN_MATCHES:
            raise SystemExit(
                f"{name}: only {wc.height} scoreable matches remain, too few to judge."
            )

    matches = wc.select(
        "date", "home_team", "away_team", "neutral", "outcome_idx", "stage"
    )
    per_match, summary_all = score_models(matches, model_probs)

    out_path = OUT_DIR / f"{name}.csv"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    per_match.write_csv(out_path)
    print(f"wrote {out_path}")

    print(f"\n--- {name}: all {wc.height} matches ---")
    print(summary_all)
    if "group" in per_match["stage"].unique().to_list():
        print(f"\n--- {name}: group stage only ---")
        print(summarize(per_match.filter(pl.col("stage") == "group")))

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


def list_editions(results: pl.DataFrame, contains: str | None = None) -> None:
    """Print the tournaments and years with enough matches to score."""
    df = results_mod.played(results)
    if contains:
        df = df.filter(pl.col("tournament").str.to_lowercase().str.contains(contains.lower()))
    counts = (
        df.group_by("tournament", pl.col("date").dt.year().alias("year"))
        .len()
        .filter(pl.col("len") >= MIN_MATCHES)
        .sort(["tournament", "year"])
    )
    if counts.height == 0:
        print("nothing matched" + (f" '{contains}'" if contains else ""))
        return
    for tournament in counts["tournament"].unique(maintain_order=True):
        years = counts.filter(pl.col("tournament") == tournament)["year"].to_list()
        print(f"{tournament} ({len(years)} editions)")
        print("  " + " ".join(str(y) for y in years))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--tournament", default="FIFA World Cup",
        help="tournament name exactly as it appears in the data, default 'FIFA World Cup'",
    )
    parser.add_argument(
        "--year", type=int, nargs="+",
        help="one or more years; omit to run every edition of the tournament",
    )
    parser.add_argument(
        "--list", nargs="?", const="", metavar="TEXT",
        help="list scoreable tournaments, optionally filtered by text, then exit",
    )
    args = parser.parse_args()

    results = results_mod.load_results()
    if args.list is not None:
        list_editions(results, args.list or None)
        return

    played = results_mod.played(results).filter(pl.col("tournament") == args.tournament)
    if played.height == 0:
        raise SystemExit(
            f"no matches for {args.tournament!r}. Run with --list to see the options."
        )
    available = sorted(played["date"].dt.year().unique().to_list())
    years = args.year or available
    unknown = [y for y in years if y not in available]
    if unknown:
        raise SystemExit(
            f"{args.tournament} has no matches in {unknown}. Available: {available}"
        )

    shootouts = results_mod.load_shootouts()
    tables = [run_tournament(args.tournament, y, results, shootouts) for y in years]

    if len(tables) > 1:
        pooled = pl.concat(tables)
        n = pooled.height // pooled["model"].n_unique()
        label = f"{args.tournament} {years[0]} to {years[-1]}"
        print(f"\n{'=' * 72}\npooled across {label} (n = {n} matches)")
        print(summarize(pooled))
        report_pairing_and_calibration(pooled, label="pooled")


if __name__ == "__main__":
    main()

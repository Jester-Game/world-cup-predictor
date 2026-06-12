"""Model-agnostic ablation harness: score any set of models on the same
matches with the same proper scoring rules.

Every model is reduced to a single interface — a callable

    probs(home_team: str, away_team: str, neutral: bool) -> (pH, pD, pA)

so Elo+outcome-head, Dixon-Coles at any xi, and future layers
(player-informed strengths, the event engine, market odds) all plug into
the SAME table and are directly comparable. A 'uniform' (1/3, 1/3, 1/3)
reference model is always added; any model that cannot beat it on a metric
is not earning its keep on that metric.

The harness is intentionally dumb: it does not fit anything and does not
know about cutoffs. Leakage discipline lives with the caller, with
`assert_no_leakage` provided to make that check one line.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable

import polars as pl

from octopaul.eval.metrics import brier, log_loss, rps

ProbFn = Callable[[str, str, bool], tuple[float, float, float]]

REQUIRED_COLS = ("home_team", "away_team", "neutral", "outcome_idx")


def uniform_probs(home_team: str, away_team: str, neutral: bool) -> tuple[float, float, float]:
    """Maximum-ignorance reference: 1/3 each, regardless of the fixture."""
    return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)


def assert_no_leakage(
    df: pl.DataFrame, cutoff: dt.date, date_col: str = "date"
) -> None:
    """Raise AssertionError if any row in `df` postdates `cutoff`.

    Call this on every training frame before fitting in a backtest.
    """
    bad = df.filter(pl.col(date_col) > cutoff).height
    if bad:
        raise AssertionError(
            f"leakage: {bad} training row(s) postdate the cutoff {cutoff} "
            f"(max {date_col} = {df[date_col].max()})"
        )


def score_models(
    matches: pl.DataFrame,
    model_probs: dict[str, ProbFn],
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Score every model on every match.

    `matches` must carry REQUIRED_COLS; `outcome_idx` is 0/1/2 for
    home-win/draw/away-win (a knockout match decided on penalties is a
    draw — the 120-minute result is what the models predict). All other
    columns (date, stage, ...) are passed through to the per-match table.

    Returns (per_match, summary):
    - per_match: long table, one row per (match, model), with the input
      columns plus model, p_home, p_draw, p_away, brier, log_loss, rps.
    - summary: per model, n and mean brier / log_loss / rps, sorted by
      mean brier. Includes the always-added 'uniform' reference.
    """
    missing = [c for c in REQUIRED_COLS if c not in matches.columns]
    if missing:
        raise ValueError(f"matches frame is missing required columns: {missing}")
    if matches.filter(~pl.col("outcome_idx").is_in([0, 1, 2])).height:
        raise ValueError("outcome_idx must be 0 (home), 1 (draw) or 2 (away)")

    models: dict[str, ProbFn] = {"uniform": uniform_probs}
    models.update(model_probs)

    records: list[dict] = []
    for row in matches.iter_rows(named=True):
        for name, fn in models.items():
            p = fn(row["home_team"], row["away_team"], row["neutral"])
            if abs(sum(p) - 1.0) > 1e-6:
                raise ValueError(
                    f"model {name!r} returned probabilities summing to "
                    f"{sum(p):.6f} for {row['home_team']} v {row['away_team']}"
                )
            idx = row["outcome_idx"]
            records.append(
                {
                    **row,
                    "model": name,
                    "p_home": p[0],
                    "p_draw": p[1],
                    "p_away": p[2],
                    "brier": brier(p, idx),
                    "log_loss": log_loss(p, idx),
                    "rps": rps(p, idx),
                }
            )

    per_match = pl.DataFrame(records)
    summary = summarize(per_match)
    return per_match, summary


def summarize(per_match: pl.DataFrame) -> pl.DataFrame:
    """Mean metrics per model from a per-match long table (or any filtered
    subset of one, e.g. group stage only)."""
    return (
        per_match.group_by("model")
        .agg(
            pl.len().alias("n"),
            pl.col("brier").mean(),
            pl.col("log_loss").mean(),
            pl.col("rps").mean(),
        )
        .sort("brier")
    )

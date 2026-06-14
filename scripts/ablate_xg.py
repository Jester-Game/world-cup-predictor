"""Does fitting team ratings on xG beat fitting on goals, OUT OF SAMPLE?

The 2026 model uses goals (Dixon-Coles). StatsBomb gives us expected goals (xG)
for WC 2018 + 2022 -- 128 matches, 40 teams -- which the production model does not
touch. In club football xG out-predicts goals; this script asks whether that holds
on this tiny international sample, using a clean apples-to-apples reduction of
Dixon-Coles (independent-Poisson attack/defence ratings) fit identically on goals
vs xG, and scored on held-out REAL-goal outcomes via octopaul.eval.ablation.

Two out-of-sample protocols, no leakage in either:

  * group->knockout  -- per tournament, fit on the 48 group matches, predict the
    16 knockout matches. Strictly temporal: every test match postdates every
    training match. Pooled -> 32 held-out knockout matches.

  * leave-one-match-out (LOMO) -- for each of the 128 matches, fit on the other
    127 and predict the held-out one. Maximises held-out n (=128) at the cost of
    near-identical training sets. A held-out match's own goals/xG never enter its
    own fit; this is asserted.

OUTCOME RULE (mirrors scripts/backtest.py): outcome_idx is the 120'-score result
(0 home / 1 draw / 2 away). StatsBomb records the pre-penalty score, so a knockout
decided on a shootout is a draw -- exactly the project's shootout-counts-as-draw
convention. All WC matches are treated as neutral.

Honest reporting: the script prints brier/log_loss/rps for goals, xg, and the
harness 'uniform' reference, plus the paired (xg - goals) difference with its
standard error and n, on each held-out set. With n this small (32 / 128) the
standard errors are wide; the script states plainly whether any difference is
distinguishable from zero.
"""

import argparse
import math

import numpy as np
import polars as pl

from octopaul.eval.ablation import assert_no_leakage, score_models, summarize
from octopaul.models import xg_ratings as xr

KEYS = ["match_id"]
KNOCKOUT_STAGES = (
    "Round of 16",
    "Quarter-finals",
    "Semi-finals",
    "3rd Place Final",
    "Final",
)


def paired_diff(
    per_match: pl.DataFrame, model_a: str, model_b: str, metric: str
) -> tuple[float, float, int]:
    """Mean(metric_a - metric_b) paired by match, its standard error, n.

    Same estimator as scripts/backtest.paired_diff, keyed on match_id.
    """
    a = per_match.filter(pl.col("model") == model_a).select(*KEYS, metric)
    b = per_match.filter(pl.col("model") == model_b).select(*KEYS, metric)
    d = (
        a.join(b, on=KEYS, how="inner", suffix="_b")
        .select((pl.col(metric) - pl.col(f"{metric}_b")).alias("d"))["d"]
        .to_numpy()
    )
    n = len(d)
    se = float(d.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
    return float(d.mean()), se, n


def _model_probs(train: pl.DataFrame) -> dict:
    """Fit goals and xG Poisson ratings on `train`; return ablation prob fns."""
    goals = xr.fit(train, target="goals")
    xg = xr.fit(train, target="xg")
    return {"goals": goals.outcome_probs, "xg": xg.outcome_probs}


def _teams_in(frame: pl.DataFrame) -> set[str]:
    return set(frame["home_team"].to_list()) | set(frame["away_team"].to_list())


# --------------------------------------------------------------------------- #
# Protocol 1: group -> knockout, per tournament.
# --------------------------------------------------------------------------- #


def run_group_to_knockout(table: pl.DataFrame) -> pl.DataFrame:
    per_match_parts: list[pl.DataFrame] = []
    for season in sorted(table["season"].unique().to_list()):
        sm = table.filter(pl.col("season") == season)
        train = sm.filter(pl.col("stage") == "Group Stage")
        test = sm.filter(pl.col("stage").is_in(KNOCKOUT_STAGES))

        # No leakage: every knockout match must postdate every group match.
        assert_no_leakage(train, cutoff=train["date"].max())
        if train["date"].max() >= test["date"].min():
            raise AssertionError(
                f"{season}: group/knockout dates overlap "
                f"(last group {train['date'].max()} >= first KO {test['date'].min()})"
            )

        # Every knockout team must have appeared in the group stage (it always
        # has at a World Cup); guard it so an unrated team can't slip through.
        unseen = sorted(_teams_in(test) - _teams_in(train))
        if unseen:
            raise AssertionError(f"{season}: knockout teams unseen in groups: {unseen}")

        pm, summary = score_models(test, _model_probs(train))
        pm = pm.with_columns(pl.lit(season).alias("season"))
        per_match_parts.append(pm)
        print(f"\n--- group->knockout {season} (train n={train.height}, test n={test.height}) ---")
        print(summary)

    pooled = pl.concat(per_match_parts)
    print(f"\n{'=' * 72}\ngroup->knockout POOLED (held-out knockout matches)")
    print(summarize(pooled))
    _report_pairs(pooled, "group->knockout pooled")
    return pooled


# --------------------------------------------------------------------------- #
# Protocol 2: leave-one-match-out.
# --------------------------------------------------------------------------- #


def run_lomo(table: pl.DataFrame) -> pl.DataFrame:
    parts: list[pl.DataFrame] = []
    ids = table["match_id"].to_list()
    for mid in ids:
        train = table.filter(pl.col("match_id") != mid)
        test = table.filter(pl.col("match_id") == mid)

        # No leakage: the held-out match is absent from its own training set.
        if train.filter(pl.col("match_id") == mid).height:
            raise AssertionError(f"LOMO leakage: match {mid} is in its own train set")

        # Both teams must be rateable from the other 127 matches. At a World Cup
        # every side plays >= 3 group games, so this always holds; assert anyway.
        unseen = sorted(_teams_in(test) - _teams_in(train))
        if unseen:
            raise AssertionError(f"LOMO: match {mid} has unrated team(s): {unseen}")

        pm, _ = score_models(test, _model_probs(train))
        parts.append(pm)

    pooled = pl.concat(parts)
    print(f"\n{'=' * 72}\nleave-one-match-out POOLED (n={table.height} held-out matches)")
    print(summarize(pooled))
    _report_pairs(pooled, "LOMO")
    return pooled


# --------------------------------------------------------------------------- #
# Reporting.
# --------------------------------------------------------------------------- #


def _report_pairs(per_match: pl.DataFrame, label: str) -> None:
    print(f"\n--- {label}: paired difference, xg minus goals (negative => xg better) ---")
    detectable_any = False
    for metric in ("brier", "log_loss", "rps"):
        mean, se, n = paired_diff(per_match, "xg", "goals", metric)
        # |mean| > 1.96*se ~ distinguishable from zero at ~95% (paired, n large-ish).
        z = mean / se if se and not math.isnan(se) and se > 0 else float("nan")
        verdict = (
            "DISTINGUISHABLE from 0" if abs(z) >= 1.96 else "indistinguishable from 0"
        )
        if abs(z) >= 1.96:
            detectable_any = True
        print(
            f"{metric:>8}: mean diff {mean:+.4f}  se {se:.4f}  z {z:+.2f}  "
            f"n={n}  ({verdict})"
        )
    if not detectable_any:
        print(
            "  -> No metric separates xG from goals at ~95%: on this sample the "
            "experiment is UNDERPOWERED to call a winner."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--protocol",
        choices=["g2k", "lomo", "both"],
        default="both",
        help="g2k = group->knockout, lomo = leave-one-match-out",
    )
    args = parser.parse_args()

    table = xr.build_match_table()
    n_so = (
        table.filter(pl.col("stage").is_in(KNOCKOUT_STAGES))
        .filter(pl.col("home_goals") == pl.col("away_goals"))
        .height
    )
    print(
        f"StatsBomb xG sample: {table.height} matches across "
        f"{table['season'].n_unique()} tournaments "
        f"({', '.join(sorted(table['season'].unique().to_list()))}), "
        f"{len(_teams_in(table))} teams. "
        f"{n_so} knockout matches were penalty shootouts (scored as draws)."
    )
    print(
        "xG coverage is ONLY these two World Cups -- the production 2026 model does "
        "not use xG; this is a research probe, not a prediction change."
    )

    if args.protocol in ("g2k", "both"):
        run_group_to_knockout(table)
    if args.protocol in ("lomo", "both"):
        run_lomo(table)


if __name__ == "__main__":
    main()

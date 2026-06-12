"""Does squad market value improve match predictions out of sample?

For each held-out World Cup (2022, 2018) this script scores, on exactly the
same 64 matches and outcome rules as scripts/backtest.py:

- B1          time-decayed Dixon-Coles at xi = 0.0018 (the backtest baseline)
- B2          value stack: multinomial logit on (ln DC probs, log squad
              value difference), octopaul.models.value_stack
- B2_placebo  the same stack fitted WITHOUT the value feature — pure DC
              recalibration. If B2 beats B1 but B2_placebo does too, the
              gain is stacking calibration, not market-value information.
- uniform     (1/3, 1/3, 1/3), added by the harness.

Squad value feature (see value_stack.squad_log_values for caveats): players
are linked to senior national teams via the salimt national_performances
career table (no per-season dates exist in this snapshot — the membership
side is therefore a talent-pool approximation); each player's value is his
last Transfermarkt valuation on/before the query date, kept only if recent
(ACTIVE_DAYS); the team aggregate is ln(sum of top-18 values), null when
fewer than MIN_PLAYERS active valued players (coverage too thin — e.g.
Saudi Arabia's link is broken upstream, Qatar 2022 / Panama 2018 have <=5
valued players). On test matches where either team is uncovered the value
term contributes zero, so B2 degrades to recalibrated DC there.

Stack training is strictly pre-cutoff AND out-of-sample for the DC inputs:
yearly time folds — a fold's DC model is fitted through the fold cutoff and
produces probabilities only for the following year of internationals (folds
whose DC training window would be under a year are dropped). Outcomes use
the same convention as the backtest: the 120-minute score decides, so a
shootout is a draw (martj42 scores are recorded before shootouts).

No-leakage discipline: every training frame passes assert_no_leakage, the
valuation table is hard-filtered to the cutoff before any feature is built,
and squad_log_values only ever looks backward in time (unit-tested against
poisoned future valuations in tests/test_value_stack.py).

Outputs: data/processed/backtests/<tournament>_value.csv (per-match,
per-model, with the log-value difference and whether the value feature was
active) plus printed coverage tables, stack fit summaries, mean metrics,
paired differences with standard errors, and the matches where B2 helped /
hurt most.
"""

import argparse
import datetime as dt
import math

import numpy as np
import polars as pl

from octopaul.config import PROCESSED
from octopaul.eval.ablation import assert_no_leakage, score_models, summarize
from octopaul.ingest import results as results_mod
from octopaul.ingest import transfermarkt as tm
from octopaul.models import dixon_coles
from octopaul.models.value_stack import fit_value_stack, squad_log_values

XI = 0.0018
N_GROUP_MATCHES = 48
TRAIN_START_YEARS = 3  # stack folds reach back at most this far before cutoff
MIN_DC_WINDOW_DAYS = 365  # drop folds whose DC training window is shorter
OUT_DIR = PROCESSED / "backtests"

# Known first-match dates, used to VERIFY the data-derived cutoff
# (identical to scripts/backtest.py).
TOURNAMENTS = {
    "wc2022": (2022, dt.date(2022, 11, 20)),
    "wc2018": (2018, dt.date(2018, 6, 14)),
}

# Transfermarkt national-team names that differ from martj42 usage.
TM_NAME_ALIASES = {
    "Turkiye": "Turkey",
    "Bosnia-Herzegovina": "Bosnia and Herzegovina",
    "Chinese Taipei": "Taiwan",
}
# Senior national teams missing from national_teams.csv entirely.
TM_TEAM_SUPPLEMENT = {"Cameroon": 3434}


# ---------------------------------------------------------------------------
# replicated verbatim-in-spirit from scripts/backtest.py so both scripts
# score the SAME matches under the SAME outcome rules (scripts are not a
# package, so the function cannot be imported)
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
# squad value plumbing
# ---------------------------------------------------------------------------


def build_team_link() -> pl.DataFrame:
    """(team, player_id) for senior national teams, with `team` in martj42
    naming. Players capped 0 times (squad call-up only) are dropped."""
    nt = tm.national_teams().collect()
    team_ids = dict(zip(nt["name"], nt["national_team_id"]))
    team_ids.update(TM_TEAM_SUPPLEMENT)
    id_to_name = {
        tid: TM_NAME_ALIASES.get(name, name) for name, tid in team_ids.items()
    }
    npf = tm.national_performances().collect()
    return (
        npf.filter(
            pl.col("team_id").is_in(list(id_to_name)) & (pl.col("matches") > 0)
        )
        .with_columns(
            pl.col("team_id").replace_strict(id_to_name).alias("team")
        )
        .select("team", "player_id")
        .unique()
    )


def load_valuations_through(cutoff: dt.date) -> pl.DataFrame:
    """Valuation history hard-filtered to the cutoff, then re-asserted."""
    vals = (
        tm.player_valuations()
        .select("player_id", "date", "market_value_in_eur")
        .collect()
        .with_columns(pl.col("date").str.to_date())
        .filter(pl.col("date") <= cutoff)
    )
    assert_no_leakage(vals, cutoff)
    return vals


def outcome_expr() -> pl.Expr:
    return (
        pl.when(pl.col("home_score") > pl.col("away_score"))
        .then(0)
        .when(pl.col("home_score") < pl.col("away_score"))
        .then(2)
        .otherwise(1)
        .alias("outcome_idx")
    )


def coverage_table(
    teams: list[str], values_at_cutoff: pl.DataFrame
) -> pl.DataFrame:
    cov = (
        pl.DataFrame({"team": teams})
        .join(values_at_cutoff, on="team", how="left")
        .with_columns(
            pl.col("n_active").fill_null(0),
            pl.col("log_value").is_not_null().alias("covered"),
            (pl.col("log_value").exp() / 1e6).round(1).alias("top18_meur"),
        )
        .select("team", "n_active", "top18_meur", "covered")
        .sort("top18_meur", descending=True, nulls_last=True)
    )
    return cov


# ---------------------------------------------------------------------------
# stack training: time-folded out-of-sample DC probabilities, pre-cutoff only
# ---------------------------------------------------------------------------


def build_stack_training(
    playable: pl.DataFrame, cutoff: dt.date, link: pl.DataFrame, vals: pl.DataFrame
) -> pl.DataFrame:
    """One row per pre-cutoff international where the fold DC model knows
    both teams and both teams have squad-value coverage at the match date:
    (p_home, p_draw, p_away, log_value_diff, outcome_idx)."""
    fold_cutoffs = []
    for years_back in range(TRAIN_START_YEARS, 0, -1):
        fc = cutoff - dt.timedelta(days=365 * years_back)
        if (fc - dixon_coles.TRAIN_START).days >= MIN_DC_WINDOW_DAYS:
            fold_cutoffs.append(fc)
    if not fold_cutoffs:
        raise AssertionError("no usable stack-training folds before cutoff")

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

        queries = pl.concat(
            [
                fold.select(pl.col(side).alias("team"), "date")
                for side in ("home_team", "away_team")
            ]
        ).unique()
        lv = squad_log_values(link, vals, queries)
        fold = (
            fold.join(
                lv.select("team", "date", pl.col("log_value").alias("lv_home")),
                left_on=["home_team", "date"],
                right_on=["team", "date"],
            )
            .join(
                lv.select("team", "date", pl.col("log_value").alias("lv_away")),
                left_on=["away_team", "date"],
                right_on=["team", "date"],
            )
            .filter(
                pl.col("lv_home").is_not_null() & pl.col("lv_away").is_not_null()
            )
        )
        probs = [
            dc.outcome_probs(r["home_team"], r["away_team"], r["neutral"])
            for r in fold.iter_rows(named=True)
        ]
        frames.append(
            fold.select(
                "date",
                "home_team",
                "away_team",
                "outcome_idx",
                (pl.col("lv_home") - pl.col("lv_away")).alias("log_value_diff"),
            ).with_columns(
                pl.Series("p_home", [p[0] for p in probs]),
                pl.Series("p_draw", [p[1] for p in probs]),
                pl.Series("p_away", [p[2] for p in probs]),
            )
        )
        print(
            f"  fold {k + 1}: DC through {fc} (n_train={dc.n_train}), "
            f"scored ({fc}, {fold_end}]: {fold.height} matches with value coverage"
        )
    return pl.concat(frames)


# ---------------------------------------------------------------------------
# per-tournament run
# ---------------------------------------------------------------------------


def run_tournament(
    name: str,
    results: pl.DataFrame,
    shootouts: pl.DataFrame,
    link: pl.DataFrame,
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

    print(f"\n{'=' * 72}\n{name}: cutoff {cutoff}")

    vals = load_valuations_through(cutoff)
    teams = sorted(set(wc["home_team"]) | set(wc["away_team"]))
    at_cutoff = squad_log_values(
        link, vals, pl.DataFrame({"team": teams}).with_columns(date=pl.lit(cutoff))
    )
    cov = coverage_table(teams, at_cutoff)
    n_cov = cov.filter(pl.col("covered")).height
    print(f"\n--- {name}: squad value coverage at {cutoff} ({n_cov}/32 covered) ---")
    with pl.Config(tbl_rows=32):
        print(cov)
    if n_cov < 24:
        print(f"{name}: coverage too poor (<24/32 teams) — skipping ablation")
        return pl.DataFrame()

    # ---- stack training (pre-cutoff, DC out-of-sample via time folds) ----
    print(f"\n--- {name}: stack training folds ---")
    train_rows = build_stack_training(playable, cutoff, link, vals)
    dc_probs = train_rows.select("p_home", "p_draw", "p_away").to_numpy()
    d = train_rows["log_value_diff"].to_numpy()
    y = train_rows["outcome_idx"].to_numpy()
    stack = fit_value_stack(dc_probs, d, y, with_value=True)
    placebo = fit_value_stack(dc_probs, d, y, with_value=False)
    print(f"  B2         {stack.summary()}")
    print(f"  B2_placebo {placebo.summary()}")

    # ---- B1: the backtest baseline DC, fitted through the real cutoff ----
    train = playable.filter(pl.col("date") <= cutoff)
    assert_no_leakage(train, cutoff)
    b1 = dixon_coles.fit(results=train, through=cutoff, xi=XI)

    # verify the reduction property on a real fixture: identity coefficients
    # reproduce B1 exactly (also unit-tested in tests/test_value_stack.py)
    from octopaul.models.value_stack import ValueStack

    ident = ValueStack(1.0, 0.0, 0.0, n_train=0)
    probe = b1.outcome_probs(wc["home_team"][0], wc["away_team"][0], True)
    assert np.allclose(ident.predict(probe, 2.5), probe, atol=1e-12), (
        "identity stack failed to reduce to Dixon-Coles"
    )

    lv = dict(zip(at_cutoff["team"], at_cutoff["log_value"]))

    def value_diff(home: str, away: str) -> tuple[float, bool]:
        h, a = lv.get(home), lv.get(away)
        if h is None or a is None:
            return 0.0, False
        return h - a, True

    def b1_probs(home: str, away: str, neutral: bool) -> tuple[float, float, float]:
        return b1.outcome_probs(home, away, neutral)

    def b2_probs(home: str, away: str, neutral: bool) -> tuple[float, float, float]:
        return stack.predict(b1.outcome_probs(home, away, neutral), value_diff(home, away)[0])

    def b2_placebo_probs(home: str, away: str, neutral: bool) -> tuple[float, float, float]:
        return placebo.predict(b1.outcome_probs(home, away, neutral), 0.0)

    matches = wc.select(
        "date", "home_team", "away_team", "neutral", "outcome_idx", "stage"
    ).with_columns(
        pl.struct("home_team", "away_team")
        .map_elements(
            lambda s: value_diff(s["home_team"], s["away_team"])[0],
            return_dtype=pl.Float64,
        )
        .alias("log_value_diff"),
        pl.struct("home_team", "away_team")
        .map_elements(
            lambda s: value_diff(s["home_team"], s["away_team"])[1],
            return_dtype=pl.Boolean,
        )
        .alias("value_used"),
    )
    print(
        f"\n{name}: value feature active on "
        f"{matches.filter(pl.col('value_used')).height}/64 matches"
    )

    per_match, summary_all = score_models(
        matches,
        {
            f"B1_dc_xi{XI:.4f}": b1_probs,
            "B2_value_stack": b2_probs,
            "B2_placebo": b2_placebo_probs,
        },
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{name}_value.csv"
    per_match.write_csv(out_path)
    print(f"wrote {out_path}")

    print(f"\n--- {name}: all 64 matches ---")
    print(summary_all)
    report_paired(per_match, name)
    report_extremes(per_match, name)
    return per_match


def report_paired(per_match: pl.DataFrame, label: str) -> None:
    b1 = f"B1_dc_xi{XI:.4f}"
    pairs = [
        ("B2_value_stack", b1),
        ("B2_placebo", b1),
        ("B2_value_stack", "B2_placebo"),
    ]
    for subset_label, rows in [
        ("all matches", per_match),
        ("value-feature-active matches", per_match.filter(pl.col("value_used"))),
    ]:
        print(f"\n--- {label}: paired differences, {subset_label} ---")
        for a, b in pairs:
            parts = []
            for metric in ("brier", "log_loss", "rps"):
                mean, se, n = paired_diff(rows, a, b, metric)
                parts.append(f"{metric} {mean:+.4f}±{se:.4f}")
            print(f"  {a} - {b} (n={n}): " + "  ".join(parts))


def report_extremes(per_match: pl.DataFrame, label: str, k: int = 5) -> None:
    b1 = f"B1_dc_xi{XI:.4f}"
    keys = ["date", "home_team", "away_team"]
    a = per_match.filter(pl.col("model") == "B2_value_stack").select(
        *keys, "outcome_idx", "log_value_diff", "value_used", pl.col("brier").alias("brier_b2")
    )
    b = per_match.filter(pl.col("model") == b1).select(*keys, pl.col("brier").alias("brier_b1"))
    j = a.join(b, on=keys).with_columns(
        (pl.col("brier_b2") - pl.col("brier_b1")).round(4).alias("d_brier")
    ).sort("d_brier")
    cols = [*keys, "outcome_idx", "log_value_diff", "d_brier"]
    print(f"\n--- {label}: matches where B2 helped most (brier, B2-B1) ---")
    print(j.select(cols).head(k))
    print(f"--- {label}: matches where B2 hurt most ---")
    print(j.select(cols).tail(k))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--tournament", choices=["wc2022", "wc2018", "both"], default="both"
    )
    args = parser.parse_args()
    names = list(TOURNAMENTS) if args.tournament == "both" else [args.tournament]

    results = results_mod.load_results()
    shootouts = results_mod.load_shootouts()
    link = build_team_link()

    tables = [t for name in names if (t := run_tournament(name, results, shootouts, link)).height]

    if len(tables) > 1:
        pooled = pl.concat(tables)
        n_matches = pooled.height // pooled["model"].n_unique()
        print(f"\n{'=' * 72}\npooled across {', '.join(names)} (n = {n_matches} matches)")
        print(summarize(pooled))
        report_paired(pooled, "pooled")


if __name__ == "__main__":
    main()

"""Do contextual situational features improve match predictions out of
sample over Dixon-Coles? A leak-free, paired, placebo-controlled ablation.

For each held-out World Cup (2022, 2018) this scores, on exactly the same 64
matches and outcome rules as scripts/backtest.py and scripts/ablate_value.py:

- B1            time-decayed Dixon-Coles at xi = 0.0018 (the backtest baseline)
- one stack per feature family, each a generalized multinomial-logit head
  (octopaul.features.situational.FeatureStack) on (ln DC probs, the feature):
    * stakes     group dead-rubber / stakes asymmetry (MD3 matches only)
    * fatigue    club-minutes load difference (home - away), coverage-aware
    * travel     travel-distance + rest-day differences (2018 has real
                 variation; 2022 has ~none)
    * valuesplit attack-unit and defence-unit log-value differences as TWO
                 separate features (the key new hypothesis vs the NULL total)
    * combined   all of the above features in one stack
- *_placebo    the matching stack fitted with the feature coefficients FROZEN
               at 0 — pure DC recalibration. If a feature stack beats B1 but
               its placebo does too, the gain is calibration, not the feature.
- uniform      (1/3, 1/3, 1/3), added by the harness.

LEAK-FREE DESIGN (mirrors scripts/ablate_value.py):
- The cutoff is DERIVED from the data (first tournament match minus one day)
  and verified against the known start dates; every training frame passes
  eval.ablation.assert_no_leakage and the valuation table is hard-filtered to
  the cutoff before any feature is built.
- The stacking head is trained ONLY on pre-cutoff internationals, and the DC
  probabilities it sees are OUT OF SAMPLE: yearly time folds, each fold's DC
  fitted through the fold cutoff and producing probabilities only for the
  following year. The feature columns for the training rows are likewise
  built strictly as-of each match date.
- Outcomes follow the backtest convention: the 120-minute score decides, so a
  shootout is a draw.

REPORTING:
- per feature: mean brier / log_loss / rps and the PAIRED difference
  (feature_stack - B1) with standard error and n, plus the placebo paired
  difference so real signal is separable from recalibration.
- each feature is evaluated BOTH on all 64 matches and on the restricted
  subset where it actually varies (stakes -> MD3 with nonzero asymmetry;
  travel -> 2018 only / where venues differ), and the script says which.
- coverage tables for the fatigue and value-split features.

A clearly-reported NULL is a successful outcome. Nothing here is tuned to the
test set: the stack coefficients are learned only on pre-cutoff data.
"""

import argparse
import datetime as dt
import math

import numpy as np
import polars as pl

from octopaul.config import PROCESSED
from octopaul.eval.ablation import assert_no_leakage, score_models, summarize
from octopaul.features import situational as sit
from octopaul.ingest import results as results_mod
from octopaul.ingest import transfermarkt as tm
from octopaul.models import dixon_coles

XI = 0.0018
N_GROUP_MATCHES = 48
TRAIN_START_YEARS = 3
MIN_DC_WINDOW_DAYS = 365
OUT_DIR = PROCESSED / "backtests"

# Known first-match dates, used to VERIFY the data-derived cutoff (identical
# to scripts/backtest.py and scripts/ablate_value.py).
TOURNAMENTS = {
    "wc2022": (2022, dt.date(2022, 11, 20)),
    "wc2018": (2018, dt.date(2018, 6, 14)),
}

TM_NAME_ALIASES = {
    "Turkiye": "Turkey",
    "Bosnia-Herzegovina": "Bosnia and Herzegovina",
    "Chinese Taipei": "Taiwan",
}
TM_TEAM_SUPPLEMENT = {"Cameroon": 3434}

# Feature families and their member columns (each a home/away contribution
# pair). The stakes feature is antisymmetric so it is one column entered as
# (+asym on home logit, -asym on away logit) — see how rows are built below.
FEATURE_FAMILIES = ("stakes", "fatigue", "travel", "valuesplit", "combined")


# ---------------------------------------------------------------------------
# shared plumbing replicated from the backtest / value ablation
# ---------------------------------------------------------------------------


def build_outcomes(wc: pl.DataFrame, shootouts: pl.DataFrame) -> pl.DataFrame:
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


def outcome_expr() -> pl.Expr:
    return (
        pl.when(pl.col("home_score") > pl.col("away_score"))
        .then(0)
        .when(pl.col("home_score") < pl.col("away_score"))
        .then(2)
        .otherwise(1)
        .alias("outcome_idx")
    )


def build_team_link() -> pl.DataFrame:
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
        .with_columns(pl.col("team_id").replace_strict(id_to_name).alias("team"))
        .select("team", "player_id")
        .unique()
    )


def load_valuations_through(cutoff: dt.date) -> pl.DataFrame:
    vals = (
        tm.player_valuations()
        .select("player_id", "date", "market_value_in_eur")
        .collect()
        .with_columns(pl.col("date").str.to_date())
        .filter(pl.col("date") <= cutoff)
    )
    assert_no_leakage(vals, cutoff)
    return vals


def load_appearances_through(cutoff: dt.date) -> pl.DataFrame:
    ap = (
        tm.appearances()
        .select("player_id", "date", "minutes_played")
        .collect()
        .with_columns(pl.col("date").str.to_date())
        .filter(pl.col("date") <= cutoff)
    )
    assert_no_leakage(ap, cutoff)
    return ap


# ---------------------------------------------------------------------------
# per-team / per-match feature assembly (as-of, leak-free)
# ---------------------------------------------------------------------------

# The full feature set entered into the combined stack, with each member's
# contribution to the (home, away) logits expressed as a home value and an
# away value. The stack learns one coefficient per column.
COMBINED_COLS = (
    "stakes",  # antisymmetric: (+asym, -asym)
    "fatigue",  # own-side load (fresher = lower minutes): (home_load, away_load)
    "travel",  # antisymmetric travel disadvantage: (travel_diff, -travel_diff)
    "rest",  # antisymmetric rest advantage: (rest_diff, -rest_diff)
    "att_value",  # own-side attack log value
    "def_value",  # own-side defence log value
)

FAMILY_COLS = {
    "stakes": ("stakes",),
    "fatigue": ("fatigue",),
    "travel": ("travel", "rest"),
    "valuesplit": ("att_value", "def_value"),
    "combined": COMBINED_COLS,
}


def _zscore(series: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Standardize for numerical conditioning; returns (z, mean, std).
    Constant columns map to all-zeros (std 1)."""
    mu = float(np.nanmean(series)) if series.size else 0.0
    sd = float(np.nanstd(series)) if series.size else 0.0
    if not np.isfinite(sd) or sd < 1e-9:
        sd = 1.0
    return (series - mu) / sd, mu, sd


def assemble_features(
    fold: pl.DataFrame,
    stakes: pl.DataFrame | None,
    fatigue: dict[str, float] | None,
    travel: pl.DataFrame | None,
    unit_vals: dict[str, tuple[float | None, float | None]] | None,
) -> dict[str, np.ndarray]:
    """Build the home/away contribution arrays for every COMBINED column on
    a set of matches `fold` (date, home_team, away_team).

    For antisymmetric quantities (stakes, travel, rest) the column is a
    signed value put on the home logit and its negative on the away logit.
    For own-side quantities (fatigue load, att/def value) the home team's
    value goes on the home logit and the away team's on the away logit, and
    the SHARED coefficient learns the common direction. Missing values map
    to 0 contribution (no fabricated information). Returns
    {col: array (n, 2)} for the COMBINED columns.
    """
    n = fold.height
    home = fold["home_team"].to_list()
    away = fold["away_team"].to_list()
    dates = fold["date"].to_list()

    out: dict[str, np.ndarray] = {}

    # stakes: antisymmetric, MD3-only (0 elsewhere)
    asym = np.zeros(n)
    if stakes is not None:
        sm = {
            (r["date"], r["home_team"], r["away_team"]): r["stakes_asym"]
            for r in stakes.iter_rows(named=True)
        }
        for i in range(n):
            asym[i] = sm.get((dates[i], home[i], away[i]), 0.0)
    out["stakes"] = np.column_stack([asym, -asym])

    # fatigue: own-side mean club minutes (load); fresher team has fewer
    fat_h = np.zeros(n)
    fat_a = np.zeros(n)
    if fatigue is not None:
        for i in range(n):
            fat_h[i] = fatigue.get(home[i], np.nan)
            fat_a[i] = fatigue.get(away[i], np.nan)
        all_vals = np.concatenate([fat_h, fat_a])
        _, mu, sd = _zscore(all_vals[np.isfinite(all_vals)])
        fat_h = np.where(np.isfinite(fat_h), (fat_h - mu) / sd, 0.0)
        fat_a = np.where(np.isfinite(fat_a), (fat_a - mu) / sd, 0.0)
    out["fatigue"] = np.column_stack([fat_h, fat_a])

    # travel + rest: antisymmetric, standardized
    tdiff = np.zeros(n)
    rdiff = np.zeros(n)
    if travel is not None:
        tm_ = {
            (r["date"], r["home_team"], r["away_team"]): (r["travel_diff"], r["rest_diff"])
            for r in travel.iter_rows(named=True)
        }
        for i in range(n):
            t, rr = tm_.get((dates[i], home[i], away[i]), (0.0, 0.0))
            tdiff[i] = t
            rdiff[i] = rr
        tz, _, _ = _zscore(tdiff)
        rz, _, _ = _zscore(rdiff)
        tdiff, rdiff = tz, rz
    out["travel"] = np.column_stack([tdiff, -tdiff])
    out["rest"] = np.column_stack([rdiff, -rdiff])

    # attack / defence value: own-side log value, standardized jointly
    att_h = np.zeros(n)
    att_a = np.zeros(n)
    def_h = np.zeros(n)
    def_a = np.zeros(n)
    if unit_vals is not None:
        for i in range(n):
            ah, dh = unit_vals.get(home[i], (np.nan, np.nan))
            aa, da = unit_vals.get(away[i], (np.nan, np.nan))
            att_h[i], att_a[i] = ah, aa
            def_h[i], def_a[i] = dh, da
        all_att = np.concatenate([att_h, att_a])
        _, amu, asd = _zscore(all_att[np.isfinite(all_att)])
        all_def = np.concatenate([def_h, def_a])
        _, dmu, dsd = _zscore(all_def[np.isfinite(all_def)])
        att_h = np.where(np.isfinite(att_h), (att_h - amu) / asd, 0.0)
        att_a = np.where(np.isfinite(att_a), (att_a - amu) / asd, 0.0)
        def_h = np.where(np.isfinite(def_h), (def_h - dmu) / dsd, 0.0)
        def_a = np.where(np.isfinite(def_a), (def_a - dmu) / dsd, 0.0)
    out["att_value"] = np.column_stack([att_h, att_a])
    out["def_value"] = np.column_stack([def_h, def_a])
    return out


def build_unit_vals(
    link: pl.DataFrame,
    vals: pl.DataFrame,
    units: pl.DataFrame,
    teams: list[str],
    when: dt.date,
) -> dict[str, tuple[float | None, float | None]]:
    """team -> (att_log_value, def_log_value) as of `when`."""
    q = pl.DataFrame({"team": teams}).with_columns(date=pl.lit(when))
    uv = sit.squad_unit_log_values(link, vals, units, q)
    return {
        r["team"]: (r["att_log_value"], r["def_log_value"])
        for r in uv.iter_rows(named=True)
    }


def build_fatigue_map(
    link: pl.DataFrame,
    appearances: pl.DataFrame,
    vals: pl.DataFrame,
    teams: list[str],
    when: dt.date,
) -> tuple[dict[str, float], pl.DataFrame]:
    """team -> mean club minutes as of `when`, plus the coverage table."""
    fat = sit.team_fatigue(link, appearances, vals, teams, when)
    fmap = {
        r["team"]: r["mean_minutes"]
        for r in fat.iter_rows(named=True)
        if r["mean_minutes"] is not None
    }
    return fmap, fat


# ---------------------------------------------------------------------------
# stack training: time-folded out-of-sample DC probabilities, pre-cutoff only
# ---------------------------------------------------------------------------


def build_stack_training(
    playable: pl.DataFrame,
    cutoff: dt.date,
    link: pl.DataFrame,
    vals: pl.DataFrame,
    units: pl.DataFrame,
    appearances: pl.DataFrame,
) -> pl.DataFrame:
    """One row per pre-cutoff international where the fold DC model knows both
    teams: (p_home, p_draw, p_away, outcome_idx, neutral) plus the assembled
    feature contributions for every COMBINED column.

    The stakes feature does not apply to ordinary internationals (no group
    matchday-3 context), so it is 0 for all training rows — its coefficient
    is therefore learned ONLY from the World Cup test matches' own MD3
    structure, which makes the stakes stack effectively a recalibration on
    the test set's MD3 subset. To give the stakes coefficient honest
    pre-cutoff signal we instead learn it from PAST World Cups' MD3 matches
    that precede the cutoff (handled by the caller, which feeds prior WC MD3
    rows in); here we just emit the value/fatigue/travel feature columns,
    which DO have pre-cutoff signal from internationals. Stakes/travel/rest
    columns are emitted as 0 for non-WC internationals.
    """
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
        if fold.height == 0:
            continue

        teams = sorted(set(fold["home_team"]) | set(fold["away_team"]))
        # as-of features evaluated at the FOLD CUTOFF (a single as-of point
        # for the fold's year of matches — the same approximation the value
        # ablation uses for stack training).
        unit_vals = build_unit_vals(link, vals, units, teams, fc)
        fmap, _ = build_fatigue_map(link, appearances, vals, teams, fc)

        feats = assemble_features(
            fold.select("date", "home_team", "away_team"),
            stakes=None,  # no group context for ordinary internationals
            fatigue=fmap,
            travel=None,  # travel is tournament-specific; 0 for friendlies
            unit_vals=unit_vals,
        )
        probs = [
            dc.outcome_probs(r["home_team"], r["away_team"], r["neutral"])
            for r in fold.iter_rows(named=True)
        ]
        base = fold.select("date", "home_team", "away_team", "outcome_idx")
        cols = {
            "p_home": [p[0] for p in probs],
            "p_draw": [p[1] for p in probs],
            "p_away": [p[2] for p in probs],
        }
        for col in COMBINED_COLS:
            cols[f"{col}_h"] = feats[col][:, 0]
            cols[f"{col}_a"] = feats[col][:, 1]
        frames.append(base.with_columns(**{c: pl.Series(c, v) for c, v in cols.items()}))
        print(
            f"  fold {k + 1}: DC through {fc} (n_train={dc.n_train}), "
            f"scored ({fc}, {fold_end}]: {fold.height} matches"
        )
    return pl.concat(frames)


def build_wc_md3_training(
    playable: pl.DataFrame,
    shootouts: pl.DataFrame,
    cutoff: dt.date,
    fold_dc_cutoff: dt.date,
) -> pl.DataFrame:
    """Stakes-feature training rows: matchday-3 matches from PAST World Cups
    that precede the cutoff, scored with a DC model fitted before each such
    tournament. Gives the stakes coefficient real pre-cutoff signal instead
    of learning it from the held-out tournament. Returns the same schema as
    build_stack_training (only the stakes column is nonzero)."""
    frames = []
    prior_wcs = (
        playable.filter(pl.col("tournament") == "FIFA World Cup")
        .select(pl.col("date").dt.year().alias("yr"))
        .unique()
        .filter(pl.col("yr") < cutoff.year)
        .sort("yr")["yr"]
        .to_list()
    )
    for yr in prior_wcs:
        wc = playable.filter(
            (pl.col("tournament") == "FIFA World Cup")
            & (pl.col("date").dt.year() == yr)
        ).sort("date", maintain_order=True)
        if wc.height != 64:
            continue  # only the 32-team format has the clean 48-match groups
        wc_first = wc["date"].min()
        wc_cutoff = wc_first - dt.timedelta(days=1)
        # need at least a year of DC training data after TRAIN_START
        if (wc_cutoff - dixon_coles.TRAIN_START).days < MIN_DC_WINDOW_DAYS:
            continue
        try:
            stakes = sit.group_stakes_asymmetry(wc)
        except ValueError:
            continue
        train = playable.filter(pl.col("date") <= wc_cutoff)
        if train.height == 0:
            continue
        assert_no_leakage(train, wc_cutoff)
        dc = dixon_coles.fit(results=train, through=wc_cutoff, xi=XI)
        known = set(dc.teams)
        wc = build_outcomes(wc, shootouts)
        md3 = stakes.filter(pl.col("is_md3")).join(
            wc.select("date", "home_team", "away_team", "neutral", "outcome_idx"),
            on=["date", "home_team", "away_team"],
            how="inner",
        ).filter(
            pl.col("home_team").is_in(sorted(known))
            & pl.col("away_team").is_in(sorted(known))
        )
        if md3.height == 0:
            continue
        probs = [
            dc.outcome_probs(r["home_team"], r["away_team"], r["neutral"])
            for r in md3.iter_rows(named=True)
        ]
        asym = md3["stakes_asym"].to_numpy()
        base = md3.select("date", "home_team", "away_team", "outcome_idx")
        cols = {
            "p_home": [p[0] for p in probs],
            "p_draw": [p[1] for p in probs],
            "p_away": [p[2] for p in probs],
        }
        for col in COMBINED_COLS:
            cols[f"{col}_h"] = asym if col == "stakes" else np.zeros(md3.height)
            cols[f"{col}_a"] = -asym if col == "stakes" else np.zeros(md3.height)
        frames.append(base.with_columns(**{c: pl.Series(c, v) for c, v in cols.items()}))
        print(f"  prior WC{yr} MD3: {md3.height} matches for stakes signal")
    if not frames:
        return pl.DataFrame()
    return pl.concat(frames)


# ---------------------------------------------------------------------------
# per-tournament run
# ---------------------------------------------------------------------------


def _train_arrays(train_rows: pl.DataFrame, cols: tuple[str, ...]):
    dc_probs = train_rows.select("p_home", "p_draw", "p_away").to_numpy()
    fh = np.column_stack([train_rows[f"{c}_h"].to_numpy() for c in cols])
    fa = np.column_stack([train_rows[f"{c}_a"].to_numpy() for c in cols])
    y = train_rows["outcome_idx"].to_numpy()
    return dc_probs, fh, fa, y


def run_tournament(
    name: str,
    results: pl.DataFrame,
    shootouts: pl.DataFrame,
    link: pl.DataFrame,
    units: pl.DataFrame,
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
    appearances = load_appearances_through(cutoff)
    teams = sorted(set(wc["home_team"]) | set(wc["away_team"]))

    # ---- test-set feature inputs (as-of the cutoff / fixture structure) ----
    stakes_tbl = sit.group_stakes_asymmetry(
        wc.select("date", "home_team", "away_team", "home_score", "away_score")
    )
    travel_tbl = sit.travel_rest(wc.select("date", "home_team", "away_team", "city"))
    unit_vals = build_unit_vals(link, vals, units, teams, cutoff)
    fmap, fat_tbl = build_fatigue_map(link, appearances, vals, teams, cutoff)

    # ---- coverage reporting ----
    att_cov = sum(1 for v in unit_vals.values() if v[0] is not None)
    def_cov = sum(1 for v in unit_vals.values() if v[1] is not None)
    print(f"\n--- {name}: value-split coverage at {cutoff} ---")
    print(f"  attack-unit covered {att_cov}/32, defence-unit covered {def_cov}/32")
    print(f"\n--- {name}: fatigue coverage at {cutoff} (mean over 32 teams) ---")
    mean_cov = fat_tbl["coverage"].mean()
    print(
        f"  mean top-18 club-minute coverage = {mean_cov:.2f} "
        f"(low coverage => squad merely lacks TM appearance data, not rest)"
    )
    with pl.Config(tbl_rows=6):
        print(
            fat_tbl.sort("coverage").select("team", "mean_minutes", "coverage").head(6)
        )

    md3 = stakes_tbl.filter(pl.col("is_md3"))
    n_md3_var = md3.filter(pl.col("stakes_asym") != 0.0).height
    print(
        f"\n--- {name}: stakes feature — {md3.height} MD3 matches, "
        f"{n_md3_var} with nonzero stakes asymmetry ---"
    )
    n_travel_var = travel_tbl.filter(pl.col("travel_diff").abs() > 1.0).height
    max_travel = travel_tbl["travel_diff"].abs().max()
    print(
        f"--- {name}: travel feature — {n_travel_var}/64 matches with >1 km "
        f"travel difference, max |travel_diff| = {max_travel:.0f} km ---"
    )

    # ---- stack training: pre-cutoff, DC out-of-sample via time folds ----
    print(f"\n--- {name}: stack training folds (internationals) ---")
    train_rows = build_stack_training(
        playable, cutoff, link, vals, units, appearances
    )
    print(f"--- {name}: stakes signal from prior World Cups ---")
    md3_rows = build_wc_md3_training(playable, shootouts, cutoff, cutoff)
    if md3_rows.height:
        train_rows_full = pl.concat([train_rows, md3_rows])
    else:
        train_rows_full = train_rows
        print("  (no prior 32-team World Cup before cutoff — stakes coef = 0)")

    # ---- B1: the backtest baseline DC, fitted through the real cutoff ----
    train = playable.filter(pl.col("date") <= cutoff)
    assert_no_leakage(train, cutoff)
    b1 = dixon_coles.fit(results=train, through=cutoff, xi=XI)

    # verify the reduction property on a real fixture
    ident = sit.FeatureStack(1.0, np.zeros(1), 0.0, ("x",), n_train=0)
    probe = b1.outcome_probs(wc["home_team"][0], wc["away_team"][0], True)
    assert np.allclose(
        ident.predict(probe, np.array([[2.5, -2.5]])), probe, atol=1e-12
    ), "identity FeatureStack failed to reduce to Dixon-Coles"

    # ---- assemble the test-set feature contributions on all 64 matches ----
    test_feats = assemble_features(
        wc.select("date", "home_team", "away_team"),
        stakes=stakes_tbl,
        fatigue=fmap,
        travel=travel_tbl,
        unit_vals=unit_vals,
    )

    def make_probs_fn(stack: sit.FeatureStack, cols: tuple[str, ...]):
        # index the test feature arrays by match identity
        keyed = {}
        for i, r in enumerate(wc.iter_rows(named=True)):
            key = (r["date"], r["home_team"], r["away_team"])
            keyed[key] = np.column_stack(
                [test_feats[c][i] for c in cols]
            ).T  # shape (k, 2)

        def fn(home: str, away: str, neutral: bool) -> tuple[float, float, float]:
            # find this fixture's date via the wc table (home/away unique per WC)
            row = wc.filter(
                (pl.col("home_team") == home) & (pl.col("away_team") == away)
            )
            d = row["date"][0]
            f = keyed[(d, home, away)]
            return stack.predict(b1.outcome_probs(home, away, neutral), f)

        return fn

    # ---- fit one stack (and placebo) per feature family, score, collect ----
    model_probs = {f"B1_dc_xi{XI:.4f}": b1.outcome_probs}
    stack_summaries = {}
    for fam in FEATURE_FAMILIES:
        cols = FAMILY_COLS[fam]
        dc_probs, fh, fa, y = _train_arrays(train_rows_full, cols)
        stack = sit.fit_feature_stack(dc_probs, fh, fa, y, cols, with_features=True)
        placebo = sit.fit_feature_stack(dc_probs, fh, fa, y, cols, with_features=False)
        stack_summaries[fam] = (stack, placebo)
        model_probs[f"{fam}_stack"] = make_probs_fn(stack, cols)
        model_probs[f"{fam}_placebo"] = make_probs_fn(placebo, cols)
        print(f"  {fam:10s} {stack.summary()}")
        print(f"  {fam:10s} placebo {placebo.summary()}")

    matches = wc.select(
        "date", "home_team", "away_team", "neutral", "outcome_idx", "stage"
    )
    per_match, summary_all = score_models(matches, model_probs)
    # tag rows so we can restrict to where features vary
    md3_keys = set(
        (r["date"], r["home_team"], r["away_team"])
        for r in md3.filter(pl.col("stakes_asym") != 0.0).iter_rows(named=True)
    )
    travel_keys = set(
        (r["date"], r["home_team"], r["away_team"])
        for r in travel_tbl.filter(pl.col("travel_diff").abs() > 1.0).iter_rows(named=True)
    )
    per_match = per_match.with_columns(
        pl.struct("date", "home_team", "away_team")
        .map_elements(
            lambda s: (s["date"], s["home_team"], s["away_team"]) in md3_keys,
            return_dtype=pl.Boolean,
        )
        .alias("stakes_varies"),
        pl.struct("date", "home_team", "away_team")
        .map_elements(
            lambda s: (s["date"], s["home_team"], s["away_team"]) in travel_keys,
            return_dtype=pl.Boolean,
        )
        .alias("travel_varies"),
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{name}_situational.csv"
    per_match.write_csv(out_path)
    print(f"wrote {out_path}")

    print(f"\n--- {name}: all 64 matches ---")
    print(summary_all)
    report_paired(per_match, name)
    return per_match


def report_paired(per_match: pl.DataFrame, label: str) -> None:
    b1 = f"B1_dc_xi{XI:.4f}"
    print(f"\n--- {label}: paired differences vs B1 (stack - B1; <0 = better) ---")
    for fam in FEATURE_FAMILIES:
        subsets = [("all 64", per_match)]
        if fam == "stakes":
            subsets.append(
                ("MD3-varies", per_match.filter(pl.col("stakes_varies")))
            )
        if fam == "travel":
            subsets.append(
                ("travel-varies", per_match.filter(pl.col("travel_varies")))
            )
        for sub_label, rows in subsets:
            parts = []
            for metric in ("brier", "log_loss", "rps"):
                mean, se, n = paired_diff(rows, f"{fam}_stack", b1, metric)
                parts.append(f"{metric} {mean:+.4f}±{se:.4f}")
            pl_parts = []
            for metric in ("brier", "log_loss", "rps"):
                mean, se, n = paired_diff(rows, f"{fam}_placebo", b1, metric)
                pl_parts.append(f"{metric} {mean:+.4f}")
            print(f"  {fam:10s} [{sub_label:13s} n={n:3d}] " + "  ".join(parts))
            print(f"  {'':10s}  placebo{' ':6s}            " + "  ".join(pl_parts))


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
    units = sit.player_units(tm.players().select("player_id", "position").collect())

    tables = []
    for name in names:
        t = run_tournament(name, results, shootouts, link, units)
        if t.height:
            tables.append(t)

    if len(tables) > 1:
        pooled = pl.concat(tables)
        n_matches = pooled.height // pooled["model"].n_unique()
        print(f"\n{'=' * 72}\npooled across {', '.join(names)} (n = {n_matches} matches)")
        print(summarize(pooled))
        report_paired(pooled, "pooled")


if __name__ == "__main__":
    main()

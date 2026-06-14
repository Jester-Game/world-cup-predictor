"""Ablation gate for the event-sim engine vs Dixon-Coles, on the 128-match
WC2018+WC2022 backtest.

Mirrors scripts/backtest.py's outcome rules EXACTLY: knockout matches are scored
on the 120' (extra-time) scoreline; a match still level after extra time is a DRAW
(the penalty shootout is not modelled -- shootout rows in shootouts.csv are
cross-checked to be level in results.csv); the per-tournament cutoff is the day
before the first match (wc2022 = 2022-11-19, wc2018 = 2018-06-13 here, since the
cutoff is first_match - 1 day) and is re-asserted leak-free with assert_no_leakage.

THE LADDER (each rung adds exactly one mechanism so any gain is attributable):
  B1_dc       : the winning time-decayed Dixon-Coles (xi grid), the bar to beat.
  E0_sim_static : sim with phi=inf and g==1 -> MUST equal DC's independent-Poisson
                  core within MC noise (the falsification gate that the engine
                  nests DC). DC's tiny tau low-score correction (rho ~ -0.02) is
                  deliberately omitted from E0, to be reintroduced endogenously by
                  the dynamics; E0 therefore matches DC-without-tau to MC tolerance.
  E1_sim_disp : E0 + Gamma frailty phi (overdispersion only). The recommended rung.
  E2_sim_state: E1 + g(d) state multipliers, calibrated cross-tournament. Retained
                only as an honest ablation -- on this data the "park the bus" sign
                is reversed and confounded with match time, so E2 is expected to be
                directionally neutral-to-worse, which the table will show.

LEAK GUARD. base rates: dixon_coles.fit(through=cutoff). phi: fit on results.csv
goals with date <= cutoff (same window as the base). g(d): StatsBomb is ONLY
2018+2022, so g for the wc2018 fold is calibrated on WC2022 SB data ONLY, and
vice-versa -- every engine parameter is strictly out-of-sample for the fold scored.

COMMON RANDOM NUMBERS. Every rung shares base_seed, so the per-fixture RNG seed is
identical across E0..E2 (it depends only on the fixture, not on which mechanisms
are on). Paired differences then measure the mechanism, not MC jitter.

Usage: python scripts/ablate_engine.py [--tournament wc2022|wc2018|both] [--paths N]
"""

from __future__ import annotations

import argparse
import datetime as dt
import math

import polars as pl

from octopaul.config import PROCESSED
from octopaul.engine import EngineParams, EventSimModel, StateMultipliers
from octopaul.engine.calibration import fit_dispersion, fit_state_multipliers
from octopaul.eval.ablation import assert_no_leakage, score_models, summarize
from octopaul.ingest import results as results_mod
from octopaul.models import dixon_coles

# Mirror backtest.py.
XI_GRID = (0.0009, 0.0018, 0.0036)
N_GROUP_MATCHES = 48
OUT_DIR = PROCESSED / "backtests"
BASE_SEED = 20260613

# Tournament -> (results-year, known first-match date, OPPOSITE SB season file).
# The opposite season feeds g(d) (cross-tournament leak guard).
TOURNAMENTS = {
    "wc2022": (2022, dt.date(2022, 11, 20), "3"),    # g(d) from WC2018 (file 3)
    "wc2018": (2018, dt.date(2018, 6, 14), "106"),   # g(d) from WC2022 (file 106)
}


def build_outcomes(wc: pl.DataFrame, shootouts: pl.DataFrame) -> pl.DataFrame:
    """outcome_idx on the 120' score + stage; shootouts cross-checked level. Verbatim
    from backtest.py so the outcome rules match to the row."""
    so = wc.join(
        shootouts, on=["date", "home_team", "away_team"], how="inner"
    ).filter(pl.col("home_score") != pl.col("away_score"))
    if so.height:
        raise AssertionError(
            f"outcome rule violated: shootout match(es) not level in results.csv:\n{so}"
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
    """Mean(metric_a - metric_b) paired by match, its standard error, n. Verbatim
    from backtest.py."""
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


def best_b1(per_match: pl.DataFrame) -> str:
    return (
        summarize(per_match.filter(pl.col("model").str.starts_with("B1_")))
        .sort("brier")["model"][0]
    )


def calibration_table(per_match: pl.DataFrame, model: str) -> pl.DataFrame:
    """Favourite-prob buckets vs realized favourite-win frequency."""
    bins = ((1 / 3, 0.45), (0.45, 0.60), (0.60, 0.80), (0.80, 1.0))
    rows = per_match.filter(pl.col("model") == model)
    fav_p = rows.select(pl.max_horizontal("p_home", "p_draw", "p_away")).to_series().to_numpy()
    fav_idx = rows.select("p_home", "p_draw", "p_away").to_numpy().argmax(axis=1)
    hit = (fav_idx == rows["outcome_idx"].to_numpy()).astype(float)
    out = []
    for lo, hi in bins:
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


def _engine_probs_factory(model: EventSimModel, knockout_stages: set[str]):
    """Wrap an EventSimModel as a probs(home, away, neutral) callable that switches
    on extra time for knockout fixtures. Stage is looked up from a closure map so
    the harness's 3-arg signature is preserved."""

    def fn(home: str, away: str, neutral: bool) -> tuple[float, float, float]:
        knockout = (home, away) in knockout_stages
        return model.probs(home, away, neutral, knockout=knockout)

    return fn


def run_tournament(
    name: str,
    results: pl.DataFrame,
    shootouts: pl.DataFrame,
    n_paths: int,
) -> pl.DataFrame:
    year, known_start, opp_season = TOURNAMENTS[name]
    playable = results_mod.played(results)

    wc = playable.filter(
        (pl.col("tournament") == "FIFA World Cup") & (pl.col("date").dt.year() == year)
    ).sort("date", maintain_order=True)
    if wc.height != 64:
        raise AssertionError(f"{name}: expected 64 matches, found {wc.height}")
    first = wc["date"].min()
    if first != known_start:
        raise AssertionError(f"{name}: data start {first} != known {known_start}")
    cutoff = first - dt.timedelta(days=1)

    train = playable.filter(pl.col("date") <= cutoff)
    assert_no_leakage(train, cutoff)
    wc = build_outcomes(wc, shootouts)

    # Knockout fixtures get extra time; map (home, away) -> knockout.
    knockout_fixtures = {
        (r["home_team"], r["away_team"])
        for r in wc.filter(pl.col("stage") == "knockout").iter_rows(named=True)
    }

    print(f"\n{'=' * 72}\n{name}: cutoff {cutoff}, train n={train.height}, test n={wc.height}")

    # --- Frozen DC base (B1 grid; the bar to beat). ---
    dc_models = {}
    model_probs = {}
    for xi in XI_GRID:
        dc = dixon_coles.fit(results=train, through=cutoff, xi=xi)
        dc_models[xi] = dc
        model_probs[f"B1_dc_xi{xi:.4f}"] = dc.outcome_probs
    dc_base = dc_models[0.0018]  # engine anchors on the default-xi DC

    # --- Leak-free dynamic calibration. ---
    disp = fit_dispersion(cutoff, results=results)
    state = fit_state_multipliers(seasons=(opp_season,))
    opp_name = "WC2018" if opp_season == "3" else "WC2022"
    print(
        f"  phi(MLE)={disp.phi:.3f}  phi(moment)={disp.phi_moment:.3f}  "
        f"var/mean={disp.var_over_mean:.3f}  n_tm={disp.n_team_matches}"
    )
    print(f"  g(d) from {opp_name} ({state.n_matches} matches): "
          + "  ".join(f"{b}={v:.3f}" for b, v in zip(
              ('trail2', 'trail1', 'level', 'lead1', 'lead2'), state.g)))

    # --- Engine rungs (common random numbers via shared base_seed). ---
    e0 = EventSimModel(
        dc_base,
        EngineParams(phi=math.inf, state=StateMultipliers.disabled(),
                     n_paths=n_paths, extra_time=True),
        base_seed=BASE_SEED,
    )
    e1 = EventSimModel(
        dc_base,
        EngineParams(phi=disp.phi, state=StateMultipliers.disabled(),
                     n_paths=n_paths, extra_time=True),
        base_seed=BASE_SEED,
    )
    e2 = EventSimModel(
        dc_base,
        EngineParams(phi=disp.phi, state=StateMultipliers(state.g),
                     n_paths=n_paths, extra_time=True),
        base_seed=BASE_SEED,
    )
    model_probs["E0_sim_static"] = _engine_probs_factory(e0, knockout_fixtures)
    model_probs["E1_sim_disp"] = _engine_probs_factory(e1, knockout_fixtures)
    model_probs["E2_sim_state"] = _engine_probs_factory(e2, knockout_fixtures)

    matches = wc.select("date", "home_team", "away_team", "neutral", "outcome_idx", "stage")
    per_match, summary_all = score_models(matches, model_probs)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"engine_{name}.csv"
    per_match.write_csv(out_path)
    print(f"wrote {out_path}")

    print(f"\n--- {name}: all 64 matches ---")
    print(summary_all)
    report(per_match, name)
    return per_match


def report(per_match: pl.DataFrame, label: str) -> None:
    winner = best_b1(per_match)
    # E0 NESTS the DC it is anchored on (xi=0.0018), not necessarily the
    # best-brier DC. Check the falsification gate against the anchor; the tiny
    # residual is DC's tau low-score reweighting (rho ~ -0.02) plus MC noise, both
    # of which E0 deliberately omits to reintroduce dynamically.
    anchor = "B1_dc_xi0.0018"
    print(f"\n--- {label}: E0 nesting check (E0_sim_static minus {anchor}, its anchor) ---")
    for metric in ("brier", "log_loss", "rps"):
        mean, se, n = paired_diff(per_match, "E0_sim_static", anchor, metric)
        flag = "  <- OK (within ~2 SE of zero)" if abs(mean) <= 2 * se else "  <- CHECK"
        print(f"{metric:>8}: mean diff {mean:+.5f}  se {se:.5f}  n={n}{flag}")

    for rung in ("E1_sim_disp", "E2_sim_state"):
        print(f"\n--- {label}: {rung} minus {winner} (negative = engine better) ---")
        for metric in ("brier", "log_loss", "rps"):
            mean, se, n = paired_diff(per_match, rung, winner, metric)
            print(f"{metric:>8}: mean diff {mean:+.5f}  se {se:.5f}  n={n}")

    # Knockout subset (where overdispersion should matter most).
    ko = per_match.filter(pl.col("stage") == "knockout")
    if ko.height:
        print(f"\n--- {label}: KNOCKOUT-only summary (n={ko['model'].value_counts().row(0)[1]} matches) ---")
        print(summarize(ko))

    print(f"\n--- {label}: favourite-prob calibration ---")
    for model in (winner, "E1_sim_disp"):
        print(f"  [{model}]")
        print(calibration_table(per_match, model))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tournament", choices=["wc2022", "wc2018", "both"], default="both")
    parser.add_argument("--paths", type=int, default=20_000)
    args = parser.parse_args()
    names = list(TOURNAMENTS) if args.tournament == "both" else [args.tournament]

    results = results_mod.load_results()
    shootouts = results_mod.load_shootouts()

    tables = [run_tournament(n, results, shootouts, args.paths) for n in names]

    if len(tables) > 1:
        pooled = pl.concat(tables)
        n_matches = pooled.height // pooled["model"].n_unique()
        print(f"\n{'=' * 72}\nPOOLED across {', '.join(names)} (n={n_matches} matches)")
        print(summarize(pooled))
        report(pooled, "pooled")


if __name__ == "__main__":
    main()

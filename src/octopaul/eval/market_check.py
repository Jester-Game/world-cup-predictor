"""Market sanity comparison: model tournament probabilities vs de-vigged outright odds.

De-vig method: per team, take the MEDIAN implied probability (1/decimal price)
across the bookmakers quoting that team, then proportionally normalize the
medians so they sum to 1 over all quoted teams. This is basic normalization —
it ignores favourite-longshot bias, and the median across books is taken on
raw (vigged) implied probabilities before the single normalization pass.
Market team names are bridged to the martj42 model namespace with
octopaul.tournament.names.to_martj42.

Flag severity convention: structural problems (probabilities not summing to 1,
negative values, market teams absent from the model output, host nations whose
fixtures carry no home effect) are CRITICAL. Model-vs-market disagreement
(ratio above 3 or below 1/3) is MINOR — the model may legitimately disagree
with the market; it is only documented.
"""

import datetime as dt
import json
from pathlib import Path

import numpy as np
import polars as pl

from octopaul.config import PREDICTIONS
from octopaul.eval.odds import latest_snapshot
from octopaul.tournament.names import to_martj42

RATIO_HI = 3.0
RATIO_LO = 1.0 / 3.0
SUM_TOL = 1e-3
HOSTS = ("Canada", "Mexico", "United States")
PROB_COLS = ("p_advance_r32", "p_r16", "p_qf", "p_sf", "p_final", "p_champion")


def latest_predictions_dir() -> Path:
    """Newest predictions/<UTC-ISO-minutes> directory (ISO stamps sort lexically)."""
    dirs = sorted(p for p in PREDICTIONS.iterdir() if p.is_dir())
    if not dirs:
        raise FileNotFoundError(f"no prediction runs under {PREDICTIONS}")
    return dirs[-1]


def market_outright_probs(snapshot: Path) -> pl.DataFrame:
    """De-vigged champion probabilities from one outright snapshot.

    Returns team (martj42 names), market_p (sums to 1), n_books.
    """
    events = json.loads(snapshot.read_text())
    if len(events) != 1:
        raise ValueError(f"{snapshot.name}: expected 1 outright event, got {len(events)}")

    implied: dict[str, list[float]] = {}
    for book in events[0]["bookmakers"]:
        for market in book["markets"]:
            if market["key"] != "outrights":
                continue
            for outcome in market["outcomes"]:
                if outcome["price"] <= 1.0:
                    raise ValueError(
                        f"{snapshot.name}: non-positive-margin decimal price "
                        f"{outcome['price']} for {outcome['name']} at {book['key']}"
                    )
                team = to_martj42(outcome["name"])
                implied.setdefault(team, []).append(1.0 / outcome["price"])
    if not implied:
        raise ValueError(f"{snapshot.name}: no outright outcomes found")

    teams = sorted(implied)
    medians = np.array([np.median(implied[t]) for t in teams])
    return pl.DataFrame(
        {
            "team": teams,
            "market_p": medians / medians.sum(),
            "n_books": [len(implied[t]) for t in teams],
        }
    ).sort("market_p", descending=True)


def comparison_table(
    model: pl.DataFrame, market: pl.DataFrame, top_n: int = 12
) -> pl.DataFrame:
    """Model vs market champion probabilities for the market's top_n teams.

    ratio = model / market; teams missing from the model join as null and
    surface in structural_flags rather than being silently dropped.
    """
    return (
        market.sort("market_p", descending=True)
        .head(top_n)
        .join(model.select("team", "p_champion"), on="team", how="left")
        .with_columns(
            (pl.col("p_champion") * 100).round(2).alias("model_pct"),
            (pl.col("market_p") * 100).round(2).alias("market_pct"),
            (pl.col("p_champion") / pl.col("market_p")).round(3).alias("ratio"),
        )
        .select("team", "model_pct", "market_pct", "ratio")
    )


def structural_flags(
    model: pl.DataFrame,
    market: pl.DataFrame,
    home_adv: float,
    host_fixtures: pl.DataFrame,
) -> list[str]:
    """CRITICAL-severity structural problems; empty list means clean.

    host_fixtures: the martj42 2026 group fixture rows involving HOSTS, with a
    `neutral` column. A host whose every fixture is neutral=True (or a zero
    Dixon-Coles home advantage) means zero home effect for the hosts.
    """
    flags = []
    champ_sum = model["p_champion"].sum()
    if abs(champ_sum - 1.0) > SUM_TOL:
        flags.append(f"model p_champion sums to {champ_sum:.6f}, not 1")
    market_sum = market["market_p"].sum()
    if abs(market_sum - 1.0) > SUM_TOL:
        flags.append(f"de-vigged market sums to {market_sum:.6f}, not 1")
    for col in PROB_COLS:
        if model[col].min() < 0.0:
            flags.append(f"model column {col} contains negative values")
    if market["market_p"].min() < 0.0:
        flags.append("de-vigged market contains negative values")

    missing = sorted(set(market["team"]) - set(model["team"]))
    if missing:
        flags.append(f"market teams missing from model output: {missing}")

    if home_adv == 0.0:
        flags.append("Dixon-Coles home_adv is exactly 0: hosts get zero home effect")
    for host in HOSTS:
        rows = host_fixtures.filter(
            (pl.col("home_team") == host) | (pl.col("away_team") == host)
        )
        if rows.height == 0:
            flags.append(f"host {host} has no group fixtures in martj42")
        elif rows["neutral"].all():
            flags.append(f"host {host}: every fixture is neutral=True, zero home effect")
    return flags


def disagreement_flags(table: pl.DataFrame) -> list[str]:
    """MINOR-severity model-vs-market disagreements (ratio > 3x or < 1/3x)."""
    off = table.filter(
        (pl.col("ratio") > RATIO_HI) | (pl.col("ratio") < RATIO_LO)
    ).drop_nulls("ratio")
    return [
        f"{r['team']}: model {r['model_pct']}% vs market {r['market_pct']}% "
        f"(ratio {r['ratio']})"
        for r in off.iter_rows(named=True)
    ]


def upcoming_coverage(
    upcoming: pl.DataFrame, schedule: pl.DataFrame, dates: list[dt.date]
) -> list[str]:
    """Scheduled fixtures on `dates` absent from match_probs_upcoming (martj42 names)."""
    have = {(r["date"], r["home"], r["away"]) for r in upcoming.iter_rows(named=True)}
    missing = []
    for row in schedule.filter(pl.col("date").is_in(dates)).iter_rows(named=True):
        key = (row["date"], to_martj42(row["team1"]), to_martj42(row["team2"]))
        if key not in have:
            missing.append(f"{key[0]} {key[1]} v {key[2]} not in match_probs_upcoming")
    return missing


def main() -> None:
    from octopaul.ingest import results as results_mod
    from octopaul.ingest import schedule as schedule_mod

    pred_dir = latest_predictions_dir()
    snapshot = latest_snapshot("outright")
    if snapshot is None:
        raise FileNotFoundError("no *_outright.json snapshot under data/processed/odds")
    model = pl.read_csv(pred_dir / "tournament_probs.csv")
    upcoming = pl.read_csv(pred_dir / "match_probs_upcoming.csv", try_parse_dates=True)
    meta = json.loads((pred_dir / "meta.json").read_text())
    market = market_outright_probs(snapshot)

    print(f"predictions: {pred_dir.name}   odds snapshot: {snapshot.name}")
    table = comparison_table(model, market)
    print(table)

    host_fixtures = results_mod.wc2026_fixtures(results_mod.load_results())
    critical = structural_flags(
        model, market, meta["dixon_coles"]["home_adv"], host_fixtures
    )
    today = dt.datetime.now(dt.timezone.utc).date()
    critical += upcoming_coverage(
        upcoming, schedule_mod.load_matches(), [today, today + dt.timedelta(days=1)]
    )
    minor = disagreement_flags(table)

    for f in critical:
        print(f"CRITICAL: {f}")
    for f in minor:
        print(f"MINOR: {f}")
    if not critical and not minor:
        print("no flags")


if __name__ == "__main__":
    main()

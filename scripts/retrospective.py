"""Retrospective reads for matches that never got a pre-kickoff forecast.

POST-HOC BY DEFINITION. Each match is evaluated with models fit only on data
available before its kickoff (Elo and Dixon-Coles through the previous day),
the same specification the live forecasts used. These numbers are computed
after the results were known, so they are NEVER scored into the ledger and
claim no provability. They exist to complete the record, clearly labeled.

Writes docs/retrospective.md. Run: uv run python scripts/retrospective.py
"""

import datetime as dt
import sys

import polars as pl

from octopaul.config import PREDICTIONS, PROJECT_ROOT
from octopaul.eval.metrics import brier
from octopaul.features import venue
from octopaul.ingest import results as results_mod
from octopaul.models import dixon_coles
from octopaul.models.elo import compute_elo, expected_score
from octopaul.tournament.names import flagged

KO_START = dt.date(2026, 6, 28)


def uncovered_matches(res: pl.DataFrame) -> list[dict]:
    """Played WC2026 matches whose team pair never appears in the ledger."""
    led = pl.read_csv(PREDICTIONS / "scores_ledger.csv")
    covered = {frozenset({r["home"], r["away"]}) for r in led.iter_rows(named=True)}
    wc = res.filter(
        (pl.col("tournament") == "FIFA World Cup")
        & (pl.col("date") >= pl.date(2026, 6, 11))
        & pl.col("home_score").is_not_null()
    )
    out = [
        m for m in wc.iter_rows(named=True)
        if frozenset({m["home_team"], m["away_team"]}) not in covered
    ]
    return sorted(out, key=lambda m: m["date"])


def evaluate(res: pl.DataFrame, matches: list[dict]) -> list[dict]:
    shootout = {
        frozenset({r["home_team"], r["away_team"]}): r["winner"]
        for r in results_mod.load_shootouts()
        .filter(pl.col("date") >= pl.date(2026, 6, 11))
        .iter_rows(named=True)
    }
    fits: dict = {}
    rows = []
    for m in matches:
        cutoff = m["date"] - dt.timedelta(days=1)
        if cutoff not in fits:
            print(f"fitting through {cutoff} ...")
            fits[cutoff] = (
                dixon_coles.fit(res, through=cutoff),
                dict(zip(
                    (e := compute_elo(res, through=cutoff))["team"].to_list(),
                    e["elo"].to_list(),
                )),
            )
        dc, elo = fits[cutoff]
        home, away = m["home_team"], m["away_team"]

        base = venue.home_elevation_baselines(
            results_mod.played(res).filter(pl.col("date") <= cutoff)
        )
        home_elev = dict(zip(base["team"].to_list(), base["home_elev_m"].to_list()))
        elev = venue.city_elevation(m["city"])[0]
        delta = (
            venue.altitude_goal_delta(
                home_elev.get(home, venue.DEFAULT_LOWLAND_M),
                home_elev.get(away, venue.DEFAULT_LOWLAND_M),
                elev,
            )
            if elev and elev >= 1000
            else (0.0, 0.0)
        )
        p_h, p_d, p_a = dc.outcome_probs(home, away, m["neutral"], lam_delta=delta)

        hg, ag = m["home_score"], m["away_score"]
        outcome_idx = 0 if hg > ag else (1 if hg == ag else 2)
        knockout = m["date"] >= KO_START
        row = {
            "date": m["date"], "home": home, "away": away,
            "score": f"{hg}-{ag}", "p": (p_h, p_d, p_a),
            "brier": brier((p_h, p_d, p_a), outcome_idx),
        }
        if knockout:
            coin = expected_score(elo[home], elo[away], neutral=True)
            adv_h = p_h + p_d * coin
            pens = hg == ag
            advancer = shootout.get(frozenset({home, away})) if pens else (home if hg > ag else away)
            side = home if adv_h >= 0.5 else away
            row.update(
                adv=(adv_h, 1 - adv_h), advancer=advancer, pens=pens,
                hit=side == advancer, side=side,
                side_p=adv_h if side == home else 1 - adv_h,
            )
        else:
            triples = [(home, p_h), ("the draw", p_d), (away, p_a)]
            side, side_p = max(triples, key=lambda t: t[1])
            actual = home if outcome_idx == 0 else ("the draw" if outcome_idx == 1 else away)
            row.update(adv=None, hit=side == actual, side=side, side_p=side_p)
        rows.append(row)
    return rows


def write_md(rows: list[dict]) -> None:
    hits = sum(r["hit"] for r in rows)
    lines = [
        "# Retrospective: the matches we never forecast",
        "",
        "Twelve matches fell on days when nothing was committed before kickoff, so",
        "they were never scored and never will be. For completeness, this file shows",
        "what the model specification would have said for each one, fit only on data",
        "available before that match (Elo and Dixon-Coles through the previous day,",
        "same settings as the live runs).",
        "",
        "**These numbers were computed after the results were known.** They are",
        "labeled post-hoc, they sit outside `predictions/`, and they are excluded",
        "from every headline figure. The provable record is the git-timestamped",
        "forecasts and `scores_ledger.csv`, nothing else.",
        "",
        "| Date | Match | Chances | Result | Read |",
        "|:--|:--|--:|:-:|:--|",
    ]
    for r in rows:
        p_h, p_d, p_a = r["p"]
        if r["adv"] is not None:
            chances = f"{r['adv'][0]:.0%} / {r['adv'][1]:.0%} to advance"
            pens_note = "level after 90, "
            went = (
                f"{pens_note}{r['advancer']} took the shootout"
                if r["pens"] else f"{r['advancer']} went through"
            )
            read = (
                f"Would have had {r['side']} at {r['side_p']:.0%}; {went}. "
                f"{'Right' if r['hit'] else 'Wrong'} side, Brier {r['brier']:.2f}."
            )
        else:
            chances = f"{p_h:.0%} / {p_d:.0%} / {p_a:.0%}"
            read = (
                f"Would have leaned {r['side']} at {r['side_p']:.0%}. "
                f"{'Right' if r['hit'] else 'Wrong'}, Brier {r['brier']:.2f}."
            )
        lines.append(
            f"| {r['date']} | {flagged(r['home'])} v {flagged(r['away'])} | "
            f"{chances} | {r['score']} | {read} |"
        )
    mean_b = sum(r["brier"] for r in rows) / len(rows)
    lines += [
        "",
        f"The specification would have taken the right side in {hits} of {len(rows)},",
        f"mean Brier {mean_b:.4f}. Treat that as color, not evidence: hindsight-run",
        "numbers cannot be distinguished from a model quietly tuned on the answers,",
        "which is exactly why the ledger only accepts pre-kickoff commits.",
        "",
    ]
    (PROJECT_ROOT / "docs" / "retrospective.md").write_text("\n".join(lines))


def main() -> int:
    res = results_mod.load_results()
    matches = uncovered_matches(res)
    if not matches:
        print("every played match has a scored forecast; nothing to do")
        return 0
    rows = evaluate(res, matches)
    write_md(rows)
    hits = sum(r["hit"] for r in rows)
    print(f"\ndocs/retrospective.md: {len(rows)} matches, right side in {hits}")
    for r in rows:
        print(f"  {r['date']} {r['home']} {r['score']} {r['away']}: "
              f"{'RIGHT' if r['hit'] else 'wrong'} ({r['side']} {r['side_p']:.0%}), brier {r['brier']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

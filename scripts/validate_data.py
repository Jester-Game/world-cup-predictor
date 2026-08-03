"""Data gate: load every source the model reads, check hard invariants, report.

Exit code 1 on any failure so this can gate CI or a daily run. The model reads
two sources, both fetched by `worldcup setup`: martj42 international results and
the openfootball 2026 schedule.

Run: uv run worldcup validate
"""

import sys

import polars as pl

from worldcup.ingest import results, schedule

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str) -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        FAILURES.append(name)


def main() -> int:
    print("=== worldcup data gate ===\n")

    print("martj42 international results")
    res = results.load_results()
    pld = results.played(res)
    fx = results.wc2026_fixtures(res)
    wc = res.filter(pl.col("tournament") == "FIFA World Cup")
    wc_played = pld.filter(
        (pl.col("tournament") == "FIFA World Cup") & (pl.col("date") >= pl.date(2026, 6, 1))
    )
    wc_total = fx.height + wc_played.height
    check("results rows", res.height > 49_000, f"{res.height} total, {pld.height} played")
    check("date range", str(pld["date"].max()) >= "2026-06-01",
          f"{pld['date'].min()} to {pld['date'].max()}")
    # Group stage is 72 matches; knockout fixtures join martj42 as the bracket sets.
    check("2026 schedule embedded", wc_total >= 70,
          f"{wc_total} matches ({wc_played.height} played, {fx.height} upcoming)")
    check("historical World Cups", wc.height > 900,
          f"{wc.height} World Cup matches on record, back to {wc['date'].min()}")
    gs = results.load_goalscorers()
    check("goalscorer minutes", gs["minute"].null_count() < gs.height * 0.1,
          f"{gs.height} goals, {gs['minute'].null_count()} without a minute")
    so = results.load_shootouts()
    check("shootouts", so.height > 600, f"{so.height} shootouts")

    print("\nopenfootball 2026 schedule")
    m = schedule.load_matches()
    g = schedule.load_groups()
    st = schedule.load_stadiums()
    t = schedule.load_teams()
    check("104 matches", m.height == 104, f"{m.height} matches")
    ko = m["kickoff_utc"].null_count()
    check("kickoff times parsed", ko < m.height * 0.2, f"{ko} unparsed kickoffs")
    check("12 groups of 4", g.height == 48 and g["group"].n_unique() == 12,
          f"{g['group'].n_unique()} groups, {g.height} team slots")
    check("16 stadiums", st.height == 16, f"{st.height} stadiums")
    check("stadium coordinates", st["lat"].null_count() == 0,
          f"{st['lat'].null_count()} missing coordinates")
    check("48 teams", t.height == 48, f"{t.height} teams")

    print(f"\n=== {'ALL CHECKS PASSED' if not FAILURES else 'FAILED: ' + ', '.join(FAILURES)} ===")
    if FAILURES:
        print("If data is missing, run: uv run worldcup setup")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())

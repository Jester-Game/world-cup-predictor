"""Data room validation: load every source, check hard invariants, print a report.

Exit code 1 on any hard failure so this can gate CI / daily runs.
Run: uv run python scripts/validate_data.py
"""

import sys

import polars as pl

from octopaul.ingest import results, schedule, squads, statsbomb, transfermarkt

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str) -> None:
    mark = "PASS" if ok else "FAIL"
    print(f"  [{mark}] {name}: {detail}")
    if not ok:
        FAILURES.append(name)


def main() -> int:
    print("=== octopaul data room validation ===\n")

    print("martj42 results")
    res = results.load_results()
    pld = results.played(res)
    fx = results.wc2026_fixtures(res)
    wc_played = pld.filter(
        (pl.col("tournament") == "FIFA World Cup") & (pl.col("date") >= pl.date(2026, 6, 1))
    )
    wc_total = fx.height + wc_played.height
    dmin, dmax = pld["date"].min(), pld["date"].max()
    check("results rows", res.height > 49_000, f"{res.height} total, {pld.height} played")
    check("date range", str(dmax) >= "2026-06-01", f"{dmin} -> {dmax}")
    # Total WC2026 schedule, robust as the tournament plays out (future shrinks,
    # played grows). Group stage is 72 matches; knockouts join martj42 later.
    check("2026 WC schedule embedded", wc_total >= 70,
          f"{wc_total} total ({wc_played.height} played, {fx.height} upcoming)")
    gs = results.load_goalscorers()
    check("goalscorers minutes", gs["minute"].null_count() < gs.height * 0.1,
          f"{gs.height} goals, {gs['minute'].null_count()} null minutes")
    so = results.load_shootouts()
    check("shootouts", so.height > 600, f"{so.height} shootouts")

    print("\nopenfootball schedule")
    m = schedule.load_matches()
    g = schedule.load_groups()
    st = schedule.load_stadiums()
    t = schedule.load_teams()
    check("104 matches", m.height == 104, f"{m.height} matches")
    ko = m["kickoff_utc"].null_count()
    check("kickoff times parsed", ko < m.height * 0.2, f"{ko} unparsed kickoffs")
    check("12 groups x 4", g.height == 48 and g["group"].n_unique() == 12,
          f"{g['group'].n_unique()} groups, {g.height} team slots")
    check("16 stadiums", st.height == 16, f"{st.height} stadiums")
    check("stadium coords", st["lat"].null_count() == 0, f"{st['lat'].null_count()} missing coords")
    check("48 teams", t.height == 48, f"{t.height} teams")

    print("\nsquads")
    sq = squads.load_squads()
    per_team = sq.group_by("team").len()
    check("48 squads", sq["team"].n_unique() == 48, f"{sq['team'].n_unique()} teams")
    check("squad sizes", per_team["len"].min() >= 23 and per_team["len"].max() <= 26,
          f"sizes {per_team['len'].min()}-{per_team['len'].max()}, {sq.height} players total")
    check("DOBs parsed", sq["date_of_birth"].null_count() == 0,
          f"{sq['date_of_birth'].null_count()} null DOBs")

    print("\nstatsbomb (WC 2018 + 2022)")
    sb = statsbomb.load_matches()
    check("128 matches", sb.height == 128, f"{sb.height} matches")
    check("event files", statsbomb.available_event_files() == 128,
          f"{statsbomb.available_event_files()} files")
    check("lineup files", statsbomb.available_lineup_files() == 128,
          f"{statsbomb.available_lineup_files()} files")
    ev = statsbomb.events(sb["match_id"][0])
    check("events parse", len(ev) > 1000, f"{len(ev)} events in match {sb['match_id'][0]}")

    print("\ntransfermarkt")
    n_players = transfermarkt.players().select(pl.len()).collect().item()
    n_vals = transfermarkt.player_valuations().select(pl.len()).collect().item()
    last_val = (
        transfermarkt.player_valuations().select(pl.col("date").max()).collect().item()
    )
    n_apps = transfermarkt.appearances().select(pl.len()).collect().item()
    n_inj = transfermarkt.injuries().select(pl.len()).collect().item()
    check("players", n_players > 30_000, f"{n_players} players")
    check("valuations", n_vals > 400_000, f"{n_vals} valuations, latest {last_val}")
    check("appearances", n_apps > 1_500_000, f"{n_apps} appearances")
    check("injury history", n_inj > 50_000, f"{n_inj} injury records")

    print(f"\n=== {'ALL CHECKS PASSED' if not FAILURES else 'FAILED: ' + ', '.join(FAILURES)} ===")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())

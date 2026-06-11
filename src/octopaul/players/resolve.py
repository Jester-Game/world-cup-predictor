"""Entity resolution: FIFA squad players -> Transfermarkt player_ids.

Candidate pool is the union of the davidcariboo archive (major leagues,
DOB as datetime strings) and the salimt datalake profiles (92k players,
name carries an embedded "(<tm_id>)" suffix, DOB as plain dates). Both use
the same Transfermarkt id namespace, deduped on player_id.

Staged matching, conservative — no match beats a wrong match:
  1. exact normalized name + exact DOB
  1b. exact token-SORTED name + exact DOB (handles family-name-first vs
      given-name-first, e.g. "Hwang Hee-chan" vs "Hee-chan Hwang")
  2s. same DOB + token containment ("Bremer" <-> "Gleison Bremer")
  2. same DOB + fuzzy token-sorted name (ratio >= 0.85, unique best);
     the 0.70-0.85 band is written to review.csv with the suggested
     candidate — never auto-claimed
  3. unique exact name match where DOB is missing on the TM side
Everything else lands in unmatched.csv for manual review or the FBref
scrape; players from leagues outside both dumps stay legitimately unmatched.
"""

import difflib
import re
import unicodedata

import polars as pl

from octopaul.config import PROCESSED
from octopaul.ingest import squads as squads_mod
from octopaul.ingest import transfermarkt as tm

_PUNCT = re.compile(r"[^a-z0-9 ]")
_ID_SUFFIX = re.compile(r"\s*\(\d+\)\s*$")


def normalize(name: str | None) -> str:
    if not name:
        return ""
    s = _ID_SUFFIX.sub("", name)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = _PUNCT.sub(" ", s.lower().replace("-", " ").replace("'", ""))
    return " ".join(s.split())


def token_sort(norm: str) -> str:
    return " ".join(sorted(norm.split()))


def _candidates() -> pl.DataFrame:
    archive = (
        tm.players()
        .select("player_id", "name", "date_of_birth")
        .collect()
        .with_columns(
            pl.col("date_of_birth")
            .str.to_datetime("%Y-%m-%d %H:%M:%S", strict=False)
            .dt.date()
            .alias("dob"),
            pl.lit("archive").alias("source"),
        )
        .drop("date_of_birth")
    )
    datalake = (
        tm.profiles()
        .select("player_id", "player_name", "date_of_birth")
        .collect()
        .rename({"player_name": "name"})
        .with_columns(
            pl.col("date_of_birth").str.to_date("%Y-%m-%d", strict=False).alias("dob"),
            pl.lit("datalake").alias("source"),
        )
        .drop("date_of_birth")
        .with_columns(pl.col("player_id").cast(pl.Int64, strict=False))
    )
    pool = (
        pl.concat([archive, datalake.select(archive.columns)])
        .filter(pl.col("name").is_not_null() & pl.col("player_id").is_not_null())
        .unique(subset=["player_id"], keep="first")
    )
    return pool.with_columns(
        pl.col("name").map_elements(normalize, return_dtype=pl.Utf8).alias("norm_name")
    ).with_columns(
        pl.col("norm_name").map_elements(token_sort, return_dtype=pl.Utf8).alias("sorted_name")
    )


def resolve() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Returns (matched, unmatched, review). review = same-DOB fuzzy candidates needing a human eye."""
    sq = squads_mod.load_squads().with_columns(
        pl.col("player").map_elements(normalize, return_dtype=pl.Utf8).alias("norm_name")
    ).with_columns(
        pl.col("norm_name").map_elements(token_sort, return_dtype=pl.Utf8).alias("sorted_name")
    )
    pool = _candidates()

    matched_rows: list[dict] = []
    matched_keys: set[tuple] = set()
    review_rows: list[dict] = []

    def _claim(r: dict, cand: dict, stage: str, score: float) -> None:
        key = (r["team"], r["player"])
        if key not in matched_keys:
            matched_keys.add(key)
            matched_rows.append(
                {"team": r["team"], "player": r["player"], "pos": r["pos"],
                 "tm_player_id": cand["player_id"], "tm_name": _ID_SUFFIX.sub("", cand["name"]),
                 "tm_source": cand["source"], "stage": stage, "score": round(score, 3)}
            )

    by_dob: dict = {}
    by_norm: dict = {}
    by_sorted: dict = {}
    for c in pool.iter_rows(named=True):
        if c["dob"] is not None:
            by_dob.setdefault(c["dob"], []).append(c)
        by_norm.setdefault(c["norm_name"], []).append(c)
        by_sorted.setdefault(c["sorted_name"], []).append(c)

    for r in sq.iter_rows(named=True):
        dob = r["date_of_birth"]
        # Stage 1 / 1b: exact name (then token-sorted) + exact DOB
        exact = [c for c in by_norm.get(r["norm_name"], []) if c["dob"] == dob and dob]
        if exact:
            _claim(r, exact[0], "1", 1.0)
            continue
        sort_exact = [c for c in by_sorted.get(r["sorted_name"], []) if c["dob"] == dob and dob]
        if sort_exact:
            _claim(r, sort_exact[0], "1b", 1.0)
            continue
        # Stage 2s: same DOB + token containment ("Bremer" <-> "Gleison Bremer")
        if dob is not None:
            cands = by_dob.get(dob, [])
            rtok = set(r["sorted_name"].split())
            sub = [
                c for c in cands
                if rtok and (rtok <= set(c["sorted_name"].split()) or set(c["sorted_name"].split()) <= rtok)
            ]
            if len(sub) == 1:
                _claim(r, sub[0], "2s", 0.95)
                continue
            # Stage 2: same DOB + fuzzy token-sorted name
            scored = sorted(
                ((difflib.SequenceMatcher(None, r["sorted_name"], c["sorted_name"]).ratio(), c)
                 for c in cands),
                key=lambda x: -x[0],
            )
            if scored and scored[0][0] >= 0.85 and (
                len(scored) == 1 or scored[0][0] - scored[1][0] > 0.05
            ):
                _claim(r, scored[0][1], "2", scored[0][0])
                continue
            # 0.70-0.85: plausible (same birthday) but not certain — human review, never auto-claim
            if scored and 0.70 <= scored[0][0] < 0.85:
                review_rows.append(
                    {"team": r["team"], "player": r["player"], "dob": str(dob),
                     "candidate": _ID_SUFFIX.sub("", scored[0][1]["name"]),
                     "tm_player_id": scored[0][1]["player_id"], "ratio": round(scored[0][0], 3)}
                )
        # Stage 3: unique exact name, TM DOB missing
        cands = [c for c in by_norm.get(r["norm_name"], []) if c["dob"] is None]
        if len(cands) == 1:
            _claim(r, cands[0], "3", 0.9)

    matched = pl.DataFrame(matched_rows)
    unmatched = sq.filter(
        ~pl.struct(["team", "player"]).map_elements(
            lambda s: (s["team"], s["player"]) in matched_keys, return_dtype=pl.Boolean
        )
    ).select("team", "player", "pos", "date_of_birth")
    review = pl.DataFrame(review_rows) if review_rows else pl.DataFrame(
        schema={"team": pl.Utf8, "player": pl.Utf8, "dob": pl.Utf8,
                "candidate": pl.Utf8, "tm_player_id": pl.Int64, "ratio": pl.Float64}
    )
    return matched, unmatched, review


def main() -> None:
    out = PROCESSED / "players"
    out.mkdir(parents=True, exist_ok=True)
    matched, unmatched, review = resolve()
    matched.write_csv(out / "player_ids.csv")
    unmatched.write_csv(out / "unmatched.csv")
    review.write_csv(out / "review.csv")
    n_total = matched.height + unmatched.height
    print(f"matched {matched.height}/{n_total} ({matched.height / n_total:.1%})")
    print(matched.group_by("stage").len().sort("stage"))
    print(matched.group_by("tm_source").len())
    print(f"unmatched: {unmatched.height} -> {out / 'unmatched.csv'} | review candidates: {review.height}")
    if unmatched.height:
        print(unmatched.group_by("team").len().sort("len", descending=True).head(8))


if __name__ == "__main__":
    main()

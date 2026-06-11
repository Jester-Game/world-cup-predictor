"""2026 knockout bracket: third-place ranking/allocation, R32 resolution, W/L chain.

Match numbering follows the openfootball schedule row order: 73-88 Round of 32,
89-96 Round of 16, 97-100 quarter-finals, 101-102 semi-finals, 103 third place
(L101 v L102), 104 final (W101 v W102). Loaders validate this layout at import
of the template and raise rather than guessing if the schedule ever drifts.

Third-place allocation uses the OFFICIAL table from Annexe C of the FIFA World
Cup 26 Regulations (May 2026 edition, digitalhub.fifa.com), embedded below as
495 rows - one per C(12,8) combination of qualified third-place groups. The
extraction was cross-validated: every row respects the allowed-groups set of
each R32 slot in the schedule, rows cover exactly all 495 combinations, and
each row assigns 8 distinct groups. A deterministic backtracking fallback
(slots in match order, candidates in the caller-supplied or alphabetical
order) exists ONLY for non-official slot definitions passed in by tests; real
tournament paths always hit the official table.

Approximation, stated honestly: FIFA ranks the twelve third-placed teams by
points, goal difference, goals scored, fair-play conduct points, then FIFA
ranking. We model the first three and break exact ties with the supplied rng
instead of conduct points / FIFA ranking (see groups.py for the same caveat).
"""

import functools
import re
from typing import Mapping, NamedTuple

import numpy as np

from octopaul.ingest.schedule import load_matches
from octopaul.tournament.groups import TeamRecord, _shuffled, _tied_buckets

GROUPS = "ABCDEFGHIJKL"
R32_FIRST, R32_LAST, FINAL = 73, 88, 104

_ROUND_BANDS = (
    (73, 88, "Round of 32"),
    (89, 96, "Round of 16"),
    (97, 100, "Quarter-final"),
    (101, 102, "Semi-final"),
    (103, 103, "Match for third place"),
    (104, 104, "Final"),
)
_KO_LABEL = re.compile(r"[12][A-L]|3[A-L](?:/[A-L])+|[WL]\d{2,3}")

# Annexe C columns: which group's third-placed team faces each seeded winner.
_ANNEX_C_COLS = ("A", "B", "D", "E", "G", "I", "K", "L")

_ANNEX_C_RAW = """
EFGHIJKL>EJIFHGLK DFGHIJKL>HGIDJFLK DEGHIJKL>EJIDHGLK DEFHIJKL>EJIDHFLK DEFGIJKL>EGIDJFLK
DEFGHJKL>EGJDHFLK DEFGHIKL>EGIDHFLK DEFGHIJL>EGJDHFLI DEFGHIJK>EGJDHFIK CFGHIJKL>HGICJFLK
CEGHIJKL>EJICHGLK CEFHIJKL>EJICHFLK CEFGIJKL>EGICJFLK CEFGHJKL>EGJCHFLK CEFGHIKL>EGICHFLK
CEFGHIJL>EGJCHFLI CEFGHIJK>EGJCHFIK CDGHIJKL>HGICJDLK CDFHIJKL>CJIDHFLK CDFGIJKL>CGIDJFLK
CDFGHJKL>CGJDHFLK CDFGHIKL>CGIDHFLK CDFGHIJL>CGJDHFLI CDFGHIJK>CGJDHFIK CDEHIJKL>EJICHDLK
CDEGIJKL>EGICJDLK CDEGHJKL>EGJCHDLK CDEGHIKL>EGICHDLK CDEGHIJL>EGJCHDLI CDEGHIJK>EGJCHDIK
CDEFIJKL>CJEDIFLK CDEFHJKL>CJEDHFLK CDEFHIKL>CEIDHFLK CDEFHIJL>CJEDHFLI CDEFHIJK>CJEDHFIK
CDEFGJKL>CGEDJFLK CDEFGIKL>CGEDIFLK CDEFGIJL>CGEDJFLI CDEFGIJK>CGEDJFIK CDEFGHKL>CGEDHFLK
CDEFGHJL>CGJDHFLE CDEFGHJK>CGJDHFEK CDEFGHIL>CGEDHFLI CDEFGHIK>CGEDHFIK CDEFGHIJ>CGJDHFEI
BFGHIJKL>HJBFIGLK BEGHIJKL>EJIBHGLK BEFHIJKL>EJBFIHLK BEFGIJKL>EJBFIGLK BEFGHJKL>EJBFHGLK
BEFGHIKL>EGBFIHLK BEFGHIJL>EJBFHGLI BEFGHIJK>EJBFHGIK BDGHIJKL>HJBDIGLK BDFHIJKL>HJBDIFLK
BDFGIJKL>IGBDJFLK BDFGHJKL>HGBDJFLK BDFGHIKL>HGBDIFLK BDFGHIJL>HGBDJFLI BDFGHIJK>HGBDJFIK
BDEHIJKL>EJBDIHLK BDEGIJKL>EJBDIGLK BDEGHJKL>EJBDHGLK BDEGHIKL>EGBDIHLK BDEGHIJL>EJBDHGLI
BDEGHIJK>EJBDHGIK BDEFIJKL>EJBDIFLK BDEFHJKL>EJBDHFLK BDEFHIKL>EIBDHFLK BDEFHIJL>EJBDHFLI
BDEFHIJK>EJBDHFIK BDEFGJKL>EGBDJFLK BDEFGIKL>EGBDIFLK BDEFGIJL>EGBDJFLI BDEFGIJK>EGBDJFIK
BDEFGHKL>EGBDHFLK BDEFGHJL>HGBDJFLE BDEFGHJK>HGBDJFEK BDEFGHIL>EGBDHFLI BDEFGHIK>EGBDHFIK
BDEFGHIJ>HGBDJFEI BCGHIJKL>HJBCIGLK BCFHIJKL>HJBCIFLK BCFGIJKL>IGBCJFLK BCFGHJKL>HGBCJFLK
BCFGHIKL>HGBCIFLK BCFGHIJL>HGBCJFLI BCFGHIJK>HGBCJFIK BCEHIJKL>EJBCIHLK BCEGIJKL>EJBCIGLK
BCEGHJKL>EJBCHGLK BCEGHIKL>EGBCIHLK BCEGHIJL>EJBCHGLI BCEGHIJK>EJBCHGIK BCEFIJKL>EJBCIFLK
BCEFHJKL>EJBCHFLK BCEFHIKL>EIBCHFLK BCEFHIJL>EJBCHFLI BCEFHIJK>EJBCHFIK BCEFGJKL>EGBCJFLK
BCEFGIKL>EGBCIFLK BCEFGIJL>EGBCJFLI BCEFGIJK>EGBCJFIK BCEFGHKL>EGBCHFLK BCEFGHJL>HGBCJFLE
BCEFGHJK>HGBCJFEK BCEFGHIL>EGBCHFLI BCEFGHIK>EGBCHFIK BCEFGHIJ>HGBCJFEI BCDHIJKL>HJBCIDLK
BCDGIJKL>IGBCJDLK BCDGHJKL>HGBCJDLK BCDGHIKL>HGBCIDLK BCDGHIJL>HGBCJDLI BCDGHIJK>HGBCJDIK
BCDFIJKL>CJBDIFLK BCDFHJKL>CJBDHFLK BCDFHIKL>CIBDHFLK BCDFHIJL>CJBDHFLI BCDFHIJK>CJBDHFIK
BCDFGJKL>CGBDJFLK BCDFGIKL>CGBDIFLK BCDFGIJL>CGBDJFLI BCDFGIJK>CGBDJFIK BCDFGHKL>CGBDHFLK
BCDFGHJL>CGBDHFLJ BCDFGHJK>HGBCJFDK BCDFGHIL>CGBDHFLI BCDFGHIK>CGBDHFIK BCDFGHIJ>HGBCJFDI
BCDEIJKL>EJBCIDLK BCDEHJKL>EJBCHDLK BCDEHIKL>EIBCHDLK BCDEHIJL>EJBCHDLI BCDEHIJK>EJBCHDIK
BCDEGJKL>EGBCJDLK BCDEGIKL>EGBCIDLK BCDEGIJL>EGBCJDLI BCDEGIJK>EGBCJDIK BCDEGHKL>EGBCHDLK
BCDEGHJL>HGBCJDLE BCDEGHJK>HGBCJDEK BCDEGHIL>EGBCHDLI BCDEGHIK>EGBCHDIK BCDEGHIJ>HGBCJDEI
BCDEFJKL>CJBDEFLK BCDEFIKL>CEBDIFLK BCDEFIJL>CJBDEFLI BCDEFIJK>CJBDEFIK BCDEFHKL>CEBDHFLK
BCDEFHJL>CJBDHFLE BCDEFHJK>CJBDHFEK BCDEFHIL>CEBDHFLI BCDEFHIK>CEBDHFIK BCDEFHIJ>CJBDHFEI
BCDEFGKL>CGBDEFLK BCDEFGJL>CGBDJFLE BCDEFGJK>CGBDJFEK BCDEFGIL>CGBDEFLI BCDEFGIK>CGBDEFIK
BCDEFGIJ>CGBDJFEI BCDEFGHL>CGBDHFLE BCDEFGHK>CGBDHFEK BCDEFGHJ>HGBCJFDE BCDEFGHI>CGBDHFEI
AFGHIJKL>HJIFAGLK AEGHIJKL>EJIAHGLK AEFHIJKL>EJIFAHLK AEFGIJKL>EJIFAGLK AEFGHJKL>EGJFAHLK
AEFGHIKL>EGIFAHLK AEFGHIJL>EGJFAHLI AEFGHIJK>EGJFAHIK ADGHIJKL>HJIDAGLK ADFHIJKL>HJIDAFLK
ADFGIJKL>IGJDAFLK ADFGHJKL>HGJDAFLK ADFGHIKL>HGIDAFLK ADFGHIJL>HGJDAFLI ADFGHIJK>HGJDAFIK
ADEHIJKL>EJIDAHLK ADEGIJKL>EJIDAGLK ADEGHJKL>EGJDAHLK ADEGHIKL>EGIDAHLK ADEGHIJL>EGJDAHLI
ADEGHIJK>EGJDAHIK ADEFIJKL>EJIDAFLK ADEFHJKL>HJEDAFLK ADEFHIKL>HEIDAFLK ADEFHIJL>HJEDAFLI
ADEFHIJK>HJEDAFIK ADEFGJKL>EGJDAFLK ADEFGIKL>EGIDAFLK ADEFGIJL>EGJDAFLI ADEFGIJK>EGJDAFIK
ADEFGHKL>HGEDAFLK ADEFGHJL>HGJDAFLE ADEFGHJK>HGJDAFEK ADEFGHIL>HGEDAFLI ADEFGHIK>HGEDAFIK
ADEFGHIJ>HGJDAFEI ACGHIJKL>HJICAGLK ACFHIJKL>HJICAFLK ACFGIJKL>IGJCAFLK ACFGHJKL>HGJCAFLK
ACFGHIKL>HGICAFLK ACFGHIJL>HGJCAFLI ACFGHIJK>HGJCAFIK ACEHIJKL>EJICAHLK ACEGIJKL>EJICAGLK
ACEGHJKL>EGJCAHLK ACEGHIKL>EGICAHLK ACEGHIJL>EGJCAHLI ACEGHIJK>EGJCAHIK ACEFIJKL>EJICAFLK
ACEFHJKL>HJECAFLK ACEFHIKL>HEICAFLK ACEFHIJL>HJECAFLI ACEFHIJK>HJECAFIK ACEFGJKL>EGJCAFLK
ACEFGIKL>EGICAFLK ACEFGIJL>EGJCAFLI ACEFGIJK>EGJCAFIK ACEFGHKL>HGECAFLK ACEFGHJL>HGJCAFLE
ACEFGHJK>HGJCAFEK ACEFGHIL>HGECAFLI ACEFGHIK>HGECAFIK ACEFGHIJ>HGJCAFEI ACDHIJKL>HJICADLK
ACDGIJKL>IGJCADLK ACDGHJKL>HGJCADLK ACDGHIKL>HGICADLK ACDGHIJL>HGJCADLI ACDGHIJK>HGJCADIK
ACDFIJKL>CJIDAFLK ACDFHJKL>HJFCADLK ACDFHIKL>HFICADLK ACDFHIJL>HJFCADLI ACDFHIJK>HJFCADIK
ACDFGJKL>CGJDAFLK ACDFGIKL>CGIDAFLK ACDFGIJL>CGJDAFLI ACDFGIJK>CGJDAFIK ACDFGHKL>HGFCADLK
ACDFGHJL>CGJDAFLH ACDFGHJK>HGJCAFDK ACDFGHIL>HGFCADLI ACDFGHIK>HGFCADIK ACDFGHIJ>HGJCAFDI
ACDEIJKL>EJICADLK ACDEHJKL>HJECADLK ACDEHIKL>HEICADLK ACDEHIJL>HJECADLI ACDEHIJK>HJECADIK
ACDEGJKL>EGJCADLK ACDEGIKL>EGICADLK ACDEGIJL>EGJCADLI ACDEGIJK>EGJCADIK ACDEGHKL>HGECADLK
ACDEGHJL>HGJCADLE ACDEGHJK>HGJCADEK ACDEGHIL>HGECADLI ACDEGHIK>HGECADIK ACDEGHIJ>HGJCADEI
ACDEFJKL>CJEDAFLK ACDEFIKL>CEIDAFLK ACDEFIJL>CJEDAFLI ACDEFIJK>CJEDAFIK ACDEFHKL>HEFCADLK
ACDEFHJL>HJFCADLE ACDEFHJK>HJECAFDK ACDEFHIL>HEFCADLI ACDEFHIK>HEFCADIK ACDEFHIJ>HJECAFDI
ACDEFGKL>CGEDAFLK ACDEFGJL>CGJDAFLE ACDEFGJK>CGJDAFEK ACDEFGIL>CGEDAFLI ACDEFGIK>CGEDAFIK
ACDEFGIJ>CGJDAFEI ACDEFGHL>HGFCADLE ACDEFGHK>HGECAFDK ACDEFGHJ>HGJCAFDE ACDEFGHI>HGECAFDI
ABGHIJKL>HJBAIGLK ABFHIJKL>HJBAIFLK ABFGIJKL>IJBFAGLK ABFGHJKL>HJBFAGLK ABFGHIKL>HGBAIFLK
ABFGHIJL>HJBFAGLI ABFGHIJK>HJBFAGIK ABEHIJKL>EJBAIHLK ABEGIJKL>EJBAIGLK ABEGHJKL>EJBAHGLK
ABEGHIKL>EGBAIHLK ABEGHIJL>EJBAHGLI ABEGHIJK>EJBAHGIK ABEFIJKL>EJBAIFLK ABEFHJKL>EJBFAHLK
ABEFHIKL>EIBFAHLK ABEFHIJL>EJBFAHLI ABEFHIJK>EJBFAHIK ABEFGJKL>EJBFAGLK ABEFGIKL>EGBAIFLK
ABEFGIJL>EJBFAGLI ABEFGIJK>EJBFAGIK ABEFGHKL>EGBFAHLK ABEFGHJL>HJBFAGLE ABEFGHJK>HJBFAGEK
ABEFGHIL>EGBFAHLI ABEFGHIK>EGBFAHIK ABEFGHIJ>HJBFAGEI ABDHIJKL>IJBDAHLK ABDGIJKL>IJBDAGLK
ABDGHJKL>HJBDAGLK ABDGHIKL>IGBDAHLK ABDGHIJL>HJBDAGLI ABDGHIJK>HJBDAGIK ABDFIJKL>IJBDAFLK
ABDFHJKL>HJBDAFLK ABDFHIKL>HIBDAFLK ABDFHIJL>HJBDAFLI ABDFHIJK>HJBDAFIK ABDFGJKL>FJBDAGLK
ABDFGIKL>IGBDAFLK ABDFGIJL>FJBDAGLI ABDFGIJK>FJBDAGIK ABDFGHKL>HGBDAFLK ABDFGHJL>HGBDAFLJ
ABDFGHJK>HGBDAFJK ABDFGHIL>HGBDAFLI ABDFGHIK>HGBDAFIK ABDFGHIJ>HGBDAFIJ ABDEIJKL>EJBAIDLK
ABDEHJKL>EJBDAHLK ABDEHIKL>EIBDAHLK ABDEHIJL>EJBDAHLI ABDEHIJK>EJBDAHIK ABDEGJKL>EJBDAGLK
ABDEGIKL>EGBAIDLK ABDEGIJL>EJBDAGLI ABDEGIJK>EJBDAGIK ABDEGHKL>EGBDAHLK ABDEGHJL>HJBDAGLE
ABDEGHJK>HJBDAGEK ABDEGHIL>EGBDAHLI ABDEGHIK>EGBDAHIK ABDEGHIJ>HJBDAGEI ABDEFJKL>EJBDAFLK
ABDEFIKL>EIBDAFLK ABDEFIJL>EJBDAFLI ABDEFIJK>EJBDAFIK ABDEFHKL>HEBDAFLK ABDEFHJL>HJBDAFLE
ABDEFHJK>HJBDAFEK ABDEFHIL>HEBDAFLI ABDEFHIK>HEBDAFIK ABDEFHIJ>HJBDAFEI ABDEFGKL>EGBDAFLK
ABDEFGJL>EGBDAFLJ ABDEFGJK>EGBDAFJK ABDEFGIL>EGBDAFLI ABDEFGIK>EGBDAFIK ABDEFGIJ>EGBDAFIJ
ABDEFGHL>HGBDAFLE ABDEFGHK>HGBDAFEK ABDEFGHJ>HGBDAFEJ ABDEFGHI>HGBDAFEI ABCHIJKL>IJBCAHLK
ABCGIJKL>IJBCAGLK ABCGHJKL>HJBCAGLK ABCGHIKL>IGBCAHLK ABCGHIJL>HJBCAGLI ABCGHIJK>HJBCAGIK
ABCFIJKL>IJBCAFLK ABCFHJKL>HJBCAFLK ABCFHIKL>HIBCAFLK ABCFHIJL>HJBCAFLI ABCFHIJK>HJBCAFIK
ABCFGJKL>CJBFAGLK ABCFGIKL>IGBCAFLK ABCFGIJL>CJBFAGLI ABCFGIJK>CJBFAGIK ABCFGHKL>HGBCAFLK
ABCFGHJL>HGBCAFLJ ABCFGHJK>HGBCAFJK ABCFGHIL>HGBCAFLI ABCFGHIK>HGBCAFIK ABCFGHIJ>HGBCAFIJ
ABCEIJKL>EJBAICLK ABCEHJKL>EJBCAHLK ABCEHIKL>EIBCAHLK ABCEHIJL>EJBCAHLI ABCEHIJK>EJBCAHIK
ABCEGJKL>EJBCAGLK ABCEGIKL>EGBAICLK ABCEGIJL>EJBCAGLI ABCEGIJK>EJBCAGIK ABCEGHKL>EGBCAHLK
ABCEGHJL>HJBCAGLE ABCEGHJK>HJBCAGEK ABCEGHIL>EGBCAHLI ABCEGHIK>EGBCAHIK ABCEGHIJ>HJBCAGEI
ABCEFJKL>EJBCAFLK ABCEFIKL>EIBCAFLK ABCEFIJL>EJBCAFLI ABCEFIJK>EJBCAFIK ABCEFHKL>HEBCAFLK
ABCEFHJL>HJBCAFLE ABCEFHJK>HJBCAFEK ABCEFHIL>HEBCAFLI ABCEFHIK>HEBCAFIK ABCEFHIJ>HJBCAFEI
ABCEFGKL>EGBCAFLK ABCEFGJL>EGBCAFLJ ABCEFGJK>EGBCAFJK ABCEFGIL>EGBCAFLI ABCEFGIK>EGBCAFIK
ABCEFGIJ>EGBCAFIJ ABCEFGHL>HGBCAFLE ABCEFGHK>HGBCAFEK ABCEFGHJ>HGBCAFEJ ABCEFGHI>HGBCAFEI
ABCDIJKL>IJBCADLK ABCDHJKL>HJBCADLK ABCDHIKL>HIBCADLK ABCDHIJL>HJBCADLI ABCDHIJK>HJBCADIK
ABCDGJKL>CJBDAGLK ABCDGIKL>IGBCADLK ABCDGIJL>CJBDAGLI ABCDGIJK>CJBDAGIK ABCDGHKL>HGBCADLK
ABCDGHJL>HGBCADLJ ABCDGHJK>HGBCADJK ABCDGHIL>HGBCADLI ABCDGHIK>HGBCADIK ABCDGHIJ>HGBCADIJ
ABCDFJKL>CJBDAFLK ABCDFIKL>CIBDAFLK ABCDFIJL>CJBDAFLI ABCDFIJK>CJBDAFIK ABCDFHKL>HFBCADLK
ABCDFHJL>CJBDAFLH ABCDFHJK>HJBCAFDK ABCDFHIL>HFBCADLI ABCDFHIK>HFBCADIK ABCDFHIJ>HJBCAFDI
ABCDFGKL>CGBDAFLK ABCDFGJL>CGBDAFLJ ABCDFGJK>CGBDAFJK ABCDFGIL>CGBDAFLI ABCDFGIK>CGBDAFIK
ABCDFGIJ>CGBDAFIJ ABCDFGHL>CGBDAFLH ABCDFGHK>HGBCAFDK ABCDFGHJ>HGBCAFDJ ABCDFGHI>HGBCAFDI
ABCDEJKL>EJBCADLK ABCDEIKL>EIBCADLK ABCDEIJL>EJBCADLI ABCDEIJK>EJBCADIK ABCDEHKL>HEBCADLK
ABCDEHJL>HJBCADLE ABCDEHJK>HJBCADEK ABCDEHIL>HEBCADLI ABCDEHIK>HEBCADIK ABCDEHIJ>HJBCADEI
ABCDEGKL>EGBCADLK ABCDEGJL>EGBCADLJ ABCDEGJK>EGBCADJK ABCDEGIL>EGBCADLI ABCDEGIK>EGBCADIK
ABCDEGIJ>EGBCADIJ ABCDEGHL>HGBCADLE ABCDEGHK>HGBCADEK ABCDEGHJ>HGBCADEJ ABCDEGHI>HGBCADEI
ABCDEFKL>CEBDAFLK ABCDEFJL>CJBDAFLE ABCDEFJK>CJBDAFEK ABCDEFIL>CEBDAFLI ABCDEFIK>CEBDAFIK
ABCDEFIJ>CJBDAFEI ABCDEFHL>HFBCADLE ABCDEFHK>HEBCAFDK ABCDEFHJ>HJBCAFDE ABCDEFHI>HEBCAFDI
ABCDEFGL>CGBDAFLE ABCDEFGK>CGBDAFEK ABCDEFGJ>CGBDAFEJ ABCDEFGI>CGBDAFEI ABCDEFGH>HGBCAFDE
"""


class ThirdSlot(NamedTuple):
    match_no: int
    seed_group: str
    allowed: frozenset[str]


@functools.lru_cache(maxsize=1)
def knockout_template() -> dict[int, tuple[str, str]]:
    """match_no -> (team1 label, team2 label) for matches 73-104, validated
    against the layout this module assumes."""
    matches = load_matches()
    if matches.height != 104:
        raise ValueError(f"expected 104 schedule rows, got {matches.height}")
    template: dict[int, tuple[str, str]] = {}
    for idx, row in enumerate(matches.iter_rows(named=True)):
        match_no = idx + 1
        if match_no < R32_FIRST:
            continue
        band = next(b for b in _ROUND_BANDS if b[0] <= match_no <= b[1])
        if row["round"] != band[2]:
            raise ValueError(f"match {match_no}: round {row['round']!r} != {band[2]!r}")
        for label in (row["team1"], row["team2"]):
            if not _KO_LABEL.fullmatch(label):
                raise ValueError(f"match {match_no}: unexpected label {label!r}")
        template[match_no] = (row["team1"], row["team2"])
    return template


@functools.lru_cache(maxsize=1)
def third_place_slots() -> tuple[ThirdSlot, ...]:
    slots = []
    for match_no, (team1, team2) in knockout_template().items():
        if match_no > R32_LAST:
            continue
        if team1.startswith("3"):
            raise ValueError(f"match {match_no}: third-place label in team1 slot")
        if team2.startswith("3"):
            slots.append(
                ThirdSlot(match_no, team1[1:], frozenset(team2[1:].split("/")))
            )
    slots.sort()
    seeds = [s.seed_group for s in slots]
    if len(set(seeds)) != len(seeds) or set(seeds) != set(_ANNEX_C_COLS):
        raise ValueError(f"third-place slot seeds {seeds} do not match Annexe C columns")
    return tuple(slots)


@functools.lru_cache(maxsize=1)
def _annex_c() -> dict[str, str]:
    table = {}
    for token in _ANNEX_C_RAW.split():
        qualified, assignment = token.split(">")
        table[qualified] = assignment
    if len(table) != 495:
        raise ValueError(f"Annexe C table has {len(table)} rows, expected 495")
    return table


def rank_third_place(
    thirds: list[tuple[str, TeamRecord]], rng: np.random.Generator
) -> list[tuple[str, TeamRecord]]:
    """Order (group, record) entries by points, GD, GF; exact ties broken by
    rng (not fair play / FIFA ranking - see module docstring). Top 8 qualify."""
    if len({g for g, _ in thirds}) != len(thirds):
        raise ValueError("duplicate group among third-place entries")
    by_team = {rec.team: (g, rec) for g, rec in thirds}
    ranked: list[tuple[str, TeamRecord]] = []
    for bucket in _tied_buckets([rec for _, rec in thirds]):
        if len(bucket) > 1:
            bucket = _shuffled(bucket, rng)
        ranked.extend(by_team[rec.team] for rec in bucket)
    return ranked


def _backtrack(
    candidates: list[str], slots: tuple[ThirdSlot, ...], used: frozenset[str]
) -> dict[int, str] | None:
    if not slots:
        return {}
    slot = slots[0]
    for group in candidates:
        if group in used or group not in slot.allowed:
            continue
        rest = _backtrack(candidates, slots[1:], used | {group})
        if rest is not None:
            return {slot.match_no: group, **rest}
    return None


def allocate_thirds(
    qualified_groups, r32_slots: tuple[ThirdSlot, ...] | None = None
) -> dict[int, str]:
    """match_no -> qualified third-place group for each third-place R32 slot.

    With the real slots (r32_slots omitted) the official Annexe C row for the
    qualified combination is used. Custom slots fall back to deterministic
    backtracking: slots in match order, candidates in the order given (sets
    are sorted alphabetically first).
    """
    candidates = (
        sorted(qualified_groups)
        if isinstance(qualified_groups, (set, frozenset))
        else list(qualified_groups)
    )
    if len(set(candidates)) != len(candidates):
        raise ValueError(f"duplicate group in {candidates}")
    if not set(candidates) <= set(GROUPS):
        raise ValueError(f"unknown group in {candidates}")
    slots = third_place_slots() if r32_slots is None else tuple(
        s if isinstance(s, ThirdSlot) else ThirdSlot(*s) for s in r32_slots
    )
    if len(candidates) != len(slots):
        raise ValueError(f"{len(candidates)} qualified groups for {len(slots)} slots")
    key = "".join(sorted(candidates))
    if slots == third_place_slots() and key in _annex_c():
        by_seed = {s.seed_group: s.match_no for s in slots}
        return {
            by_seed[seed]: group
            for seed, group in zip(_ANNEX_C_COLS, _annex_c()[key])
        }
    assignment = _backtrack(candidates, tuple(sorted(slots)), frozenset())
    if assignment is None:
        raise ValueError(f"no feasible third-place assignment for {candidates}")
    return assignment


def resolve_r32(
    group_standings: Mapping[str, list[TeamRecord]], rng: np.random.Generator
) -> list[tuple[int, str, str]]:
    """(match_no, team1, team2) for matches 73-88 from settled group standings
    keyed by group letter 'A'..'L', each a ranking best-first."""
    if set(group_standings) != set(GROUPS):
        raise ValueError(f"need standings for groups {GROUPS}, got {sorted(group_standings)}")
    seen: set[str] = set()
    for group in GROUPS:
        ranking = group_standings[group]
        if len(ranking) < 3:
            raise ValueError(f"group {group}: need at least 3 ranked teams")
        names = {r.team for r in ranking}
        if len(names) != len(ranking) or names & seen:
            raise ValueError(f"group {group}: duplicate team in standings")
        seen |= names
    thirds = [(g, group_standings[g][2]) for g in GROUPS]
    ranked = rank_third_place(thirds, rng)
    allocation = allocate_thirds({g for g, _ in ranked[:8]})

    matches = []
    for match_no, (label1, label2) in knockout_template().items():
        if match_no > R32_LAST:
            continue

        def team(label: str) -> str:
            if label[0] == "1":
                return group_standings[label[1]][0].team
            if label[0] == "2":
                return group_standings[label[1]][1].team
            return group_standings[allocation[match_no]][2].team

        matches.append((match_no, team(label1), team(label2)))
    return matches


def participants(
    match_no: int,
    r32_teams: Mapping[int, tuple[str, str]],
    results_so_far: Mapping[int, str],
) -> tuple[str, str]:
    """Real (team1, team2) for any knockout match, chasing W/L references
    recursively. Raises if an upstream match is undecided."""
    if not R32_FIRST <= match_no <= FINAL:
        raise ValueError(f"match {match_no} is not a knockout match")
    if match_no <= R32_LAST:
        return r32_teams[match_no]
    label1, label2 = knockout_template()[match_no]

    def resolve(label: str) -> str:
        ref = int(label[1:])
        team1, team2 = participants(ref, r32_teams, results_so_far)
        winner = results_so_far.get(ref)
        if winner is None:
            raise ValueError(f"match {match_no} needs undecided match {ref}")
        if winner not in (team1, team2):
            raise ValueError(f"recorded winner {winner!r} not in match {ref} ({team1}, {team2})")
        if label[0] == "W":
            return winner
        return team2 if winner == team1 else team1

    return resolve(label1), resolve(label2)


def advance(
    results_so_far: dict[int, str],
    match_no: int,
    winner: str,
    r32_teams: Mapping[int, tuple[str, str]],
) -> dict[int, str]:
    """Record `winner` for `match_no`, returning a new results dict. Validates
    that the match is undecided and the winner actually contests it."""
    if match_no in results_so_far:
        raise ValueError(f"match {match_no} already decided")
    team1, team2 = participants(match_no, r32_teams, results_so_far)
    if winner not in (team1, team2):
        raise ValueError(f"{winner!r} is not in match {match_no} ({team1}, {team2})")
    return {**results_so_far, match_no: winner}

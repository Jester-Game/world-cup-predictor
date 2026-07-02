"""Regenerate docs/ledger.svg and docs/timeline.svg from the scores ledger.

Plain black and white, one figure style: white ground, black ink, thin grey
grid. One row per match, the first pre-kickoff forecast for that match, the
same convention as the dashboard. Only matches with a market comparison are
plotted so both sides face identical fixtures.
"""

import sys

import polars as pl

from octopaul.config import PREDICTIONS, PROJECT_ROOT
from octopaul.ingest.schedule import load_matches
from octopaul.tournament.names import to_martj42

OUT = PROJECT_ROOT / "docs"
FONT = "Helvetica, Arial, sans-serif"
INK = "#111111"
GREY = "#888888"
GRID = "#dddddd"
W, H = 1000, 420
L, R, T, B = 64, 20, 66, 60


def per_match_rows() -> list[dict]:
    """One ledger row per match, first pre-kickoff forecast, kickoff order."""
    led = pl.read_csv(PREDICTIONS / "scores_ledger.csv")
    per_match = (
        led.sort("prediction_ts")
        .group_by(["date", "home", "away"], maintain_order=True)
        .first()
        .filter(pl.col("market_brier").is_not_null())
    )
    kickoff = {}
    for m in load_matches().iter_rows(named=True):
        try:
            pair = frozenset({to_martj42(m["team1"]), to_martj42(m["team2"])})
        except Exception:
            continue
        if m["kickoff_utc"]:
            kickoff[pair] = m["kickoff_utc"]
    rows = per_match.to_dicts()
    rows.sort(key=lambda r: (kickoff.get(frozenset({r["home"], r["away"]}), r["date"]), r["date"]))
    return rows


def _text(x, y, s, size=11, fill=INK, anchor="start", extra=""):
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" fill="{fill}" font-size="{size}" '
        f'text-anchor="{anchor}" {extra}>{s}</text>'
    )


def _date_ticks(rows, x_of, y):
    """Sparse date labels: first bar of a date, at least 70 px apart."""
    parts = []
    last_x = -1e9
    for i, r in enumerate(rows):
        if i > 0 and rows[i - 1]["date"] == r["date"]:
            continue
        x = x_of(i)
        if x - last_x < 70:
            continue
        last_x = x
        parts.append(f'<line x1="{x:.1f}" y1="{y}" x2="{x:.1f}" y2="{y + 4}" stroke="{GREY}" stroke-width="1"/>')
        parts.append(_text(x, y + 16, r["date"][5:], 10, GREY, "middle"))
    return parts


def ledger_chart(rows) -> str:
    """Per-match Brier gap, market minus model. Above the line, the model was better."""
    gaps = [r["market_brier"] - r["brier"] for r in rows]
    lim = max(0.25, max(abs(g) for g in gaps))
    n = len(rows)
    plot_w, plot_h = W - L - R, H - T - B
    mid = T + plot_h / 2

    def y_of(v):
        return mid - (v / lim) * (plot_h / 2)

    def x_of(i):
        return L + (i + 0.5) * plot_w / n

    bar_w = max(2.0, plot_w / n - 3.0)
    model_better = sum(1 for g in gaps if g > 0)
    mean_gap = sum(gaps) / n

    p = [
        f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" font-family="{FONT}" '
        f'role="img" aria-label="Brier score gap per scored match, market minus model">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        _text(L, 26, "Brier gap per scored match, market minus model", 15, INK, "start", 'font-weight="600"'),
        _text(
            L, 44,
            f"{n} matches with a market price. A bar above the line is a match the model "
            f"called better than the de-vigged market. Model better in {model_better} of {n}.",
            11, GREY,
        ),
    ]
    step = 0.25
    v = -lim + (lim % step)
    ticks = []
    t = 0.0
    while t <= lim + 1e-9:
        ticks.extend([t, -t] if t > 0 else [0.0])
        t += step
    for tv in sorted(set(round(x, 4) for x in ticks)):
        yy = y_of(tv)
        if tv == 0.0:
            continue
        p.append(f'<line x1="{L}" y1="{yy:.1f}" x2="{W - R}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        p.append(_text(L - 8, yy + 3.5, f"{tv:+.2f}", 10, GREY, "end"))
    p.append(f'<line x1="{L}" y1="{mid:.1f}" x2="{W - R}" y2="{mid:.1f}" stroke="{INK}" stroke-width="1"/>')
    p.append(_text(L - 8, mid + 3.5, "0", 10, GREY, "end"))

    for i, (r, g) in enumerate(zip(rows, gaps)):
        x = x_of(i) - bar_w / 2
        y0, y1 = sorted((mid, y_of(g)))
        h = max(0.75, y1 - y0)
        fill, stroke = (INK, "none") if g > 0 else ("#ffffff", INK)
        p.append(
            f'<rect x="{x:.1f}" y="{y0:.1f}" width="{bar_w:.1f}" height="{h:.1f}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="0.75">'
            f'<title>{r["date"]} {r["home"]} v {r["away"]} {r["actual_score"]}: '
            f'model {r["brier"]:.3f}, market {r["market_brier"]:.3f}</title></rect>'
        )

    p.extend(_date_ticks(rows, x_of, H - B + 8))
    p.append(_text(L, H - 14, "filled bar: model better    outlined bar: market better", 10.5, GREY))
    p.append(_text(W - R, H - 14, f"mean gap {mean_gap:+.4f} (positive favors the model)", 10.5, GREY, "end"))
    p.append("</svg>")
    return "\n".join(p) + "\n"


def timeline_chart(rows) -> str:
    """Running mean Brier for model and market across the same matches."""
    n = len(rows)
    model, market = [], []
    ms = ks = 0.0
    for i, r in enumerate(rows, 1):
        ms += r["brier"]
        ks += r["market_brier"]
        model.append(ms / i)
        market.append(ks / i)
    # The first two means swing wildly, so the plot starts at the third match.
    start = 2
    lo = min(min(model[start:]), min(market[start:])) - 0.04
    hi = max(max(model[start:]), max(market[start:])) + 0.04
    plot_w, plot_h = W - L - R, H - T - B

    def x_of(i):
        return L + (i - start) * plot_w / (n - 1 - start)

    def y_of(v):
        return T + (hi - v) / (hi - lo) * plot_h

    def path(series):
        return "M" + " L".join(
            f"{x_of(i):.1f},{y_of(v):.1f}" for i, v in enumerate(series) if i >= start
        )

    p = [
        f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" font-family="{FONT}" '
        f'role="img" aria-label="Running mean Brier score, model versus market, across scored matches">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        _text(L, 26, "Running mean Brier, model and market", 15, INK, "start", 'font-weight="600"'),
        _text(
            L, 44,
            f"Cumulative mean over the same {n} matches, drawn from the third match on. "
            f"Lower is the better forecaster so far.",
            11, GREY,
        ),
    ]
    tick = 0.02 if hi - lo < 0.16 else 0.05
    tv = (int(lo / tick) + 1) * tick
    while tv < hi:
        yy = y_of(tv)
        p.append(f'<line x1="{L}" y1="{yy:.1f}" x2="{W - R}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        p.append(_text(L - 8, yy + 3.5, f"{tv:.2f}", 10, GREY, "end"))
        tv += tick
    p.append(f'<line x1="{L}" y1="{T + plot_h}" x2="{W - R}" y2="{T + plot_h}" stroke="{INK}" stroke-width="1"/>')

    p.append(f'<path d="{path(market)}" fill="none" stroke="{INK}" stroke-width="1.4" stroke-dasharray="5 4"/>')
    p.append(f'<path d="{path(model)}" fill="none" stroke="{INK}" stroke-width="1.8"/>')
    p.append(_text(W - R - 4, y_of(model[-1]) - 6, f"model {model[-1]:.4f}", 11, INK, "end", 'font-weight="600"'))
    p.append(_text(W - R - 4, y_of(market[-1]) + 14, f"market {market[-1]:.4f}", 11, GREY, "end"))

    p.extend(_date_ticks(rows[start:], lambda i: x_of(i + start), T + plot_h + 4))
    p.append(_text(L, H - 14, "solid: model    dashed: de-vigged market", 10.5, GREY))
    p.append("</svg>")
    return "\n".join(p) + "\n"


def main() -> int:
    rows = per_match_rows()
    if len(rows) < 3:
        print("not enough scored matches with markets to chart")
        return 1
    (OUT / "ledger.svg").write_text(ledger_chart(rows))
    (OUT / "timeline.svg").write_text(timeline_chart(rows))
    n = len(rows)
    mb = sum(r["brier"] for r in rows) / n
    kb = sum(r["market_brier"] for r in rows) / n
    wins = sum(1 for r in rows if r["brier"] < r["market_brier"])
    print(f"charts rebuilt from {n} matches: model {mb:.4f} vs market {kb:.4f}, model better in {wins}/{n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

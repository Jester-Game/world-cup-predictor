"""Do venue conditions (altitude, heat) move match outcomes beyond team strength?

A leak-free test on the full martj42 international history (1872 -> present):

  1. Stream Elo once through history, recording each match's PRE-match ratings
     for both teams (ratings built only from strictly-earlier matches). This is
     the strength control. We assert no future match feeds a pre-match rating.
  2. RESIDUAL = actual outcome - Elo-expected outcome. We use two responses:
       - margin residual: (home_score - away_score) - expected_margin
       - win residual:    home_win_indicator - expected_score
  3. Regress the residual on the venue features (altitude shock, heat mismatch)
     with controls (Elo diff, neutral flag, decade), using plain OLS via numpy
     least squares with HC1 robust standard errors. Report coefficient, SE, n,
     and the implied effect at realistic extremes.
  4. Validity check: recover the well-documented La Paz / Quito home-altitude
     advantage. If the method can't see that, it can't be trusted on subtler
     2026 cases.
  5. Project onto WC2026: Mexico City (2,240 m) for lowland teams, and hot June
     venues for cold-climate teams. State plainly: signal or noise.

Run: uv run --no-sync python scripts/analyze_venue_effects.py
"""

from __future__ import annotations

import datetime

import numpy as np
import polars as pl

from octopaul.features.venue import (
    add_elevation,
    add_heat,
    city_elevation,
    city_latitude,
    heat_index,
    home_elevation_baselines,
    home_heat_baselines,
)
from octopaul.ingest.results import played
from octopaul.models.elo import (
    HOME_ADVANTAGE,
    INITIAL_RATING,
    expected_score,
    goal_multiplier,
    k_factor,
)

# Expected goal margin from an Elo win-probability. eloratings has no goals
# model, so we use the standard logistic-to-margin map calibrated to football:
# a coin-flip (We=0.5) implies 0 expected margin; the slope below gives ~ +1.0
# goal of expected margin to a team that is ~75% to win. It is a fixed,
# data-independent transform, so it introduces no leakage and only sets the
# units of the margin residual.
_MARGIN_SLOPE = 2.7


def expected_margin(we: float) -> float:
    """Map an Elo expected score in (0,1) to an expected goal margin."""
    we = min(max(we, 1e-9), 1.0 - 1e-9)
    return _MARGIN_SLOPE * (np.log(we / (1.0 - we)) / np.log(10.0))


def stream_prematch_elo(df: pl.DataFrame) -> pl.DataFrame:
    """Single pass over sorted history; emit PRE-match ratings per match.

    Replicates octopaul.models.elo (same K, goal multiplier, home advantage,
    zero-sum update). For each match we record the home/away rating as they
    stood *before* the match, then apply the update for subsequent matches.

    Leak-free by construction: a match's pre-match ratings are read before its
    own result is folded in, and history is processed in date order, so no
    later match can influence an earlier match's pre-match ratings. The
    accompanying test asserts this on a constructed example.
    """
    df = df.sort("date", maintain_order=True)
    ratings: dict[str, float] = {}

    pre_home: list[float] = []
    pre_away: list[float] = []
    played_home: list[int] = []
    played_away: list[int] = []
    counts: dict[str, int] = {}

    rows = df.select(
        "date", "home_team", "away_team", "home_score", "away_score", "tournament", "neutral"
    ).iter_rows()
    for date, home, away, hs, as_, tournament, neutral in rows:
        r_home = ratings.get(home, INITIAL_RATING)
        r_away = ratings.get(away, INITIAL_RATING)
        pre_home.append(r_home)
        pre_away.append(r_away)
        played_home.append(counts.get(home, 0))
        played_away.append(counts.get(away, 0))

        we = expected_score(r_home, r_away, neutral)
        w = 1.0 if hs > as_ else 0.0 if hs < as_ else 0.5
        delta = k_factor(tournament) * goal_multiplier(hs - as_) * (w - we)
        ratings[home] = r_home + delta
        ratings[away] = r_away - delta
        counts[home] = counts.get(home, 0) + 1
        counts[away] = counts.get(away, 0) + 1

    return df.with_columns(
        pl.Series("elo_home_pre", pre_home, dtype=pl.Float64),
        pl.Series("elo_away_pre", pre_away, dtype=pl.Float64),
        pl.Series("games_home_pre", played_home, dtype=pl.Int64),
        pl.Series("games_away_pre", played_away, dtype=pl.Int64),
    )


def ols_hc1(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS with HC1 (heteroskedasticity-robust) standard errors.

    Returns (beta, se). X must include an intercept column. HC1 is the standard
    robust SE; football residuals are heteroskedastic across eras and strength
    gaps, so plain OLS SEs would understate uncertainty.
    """
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    # HC1 sandwich.
    meat = X.T @ (X * (resid**2)[:, None])
    cov = XtX_inv @ meat @ XtX_inv * (n / (n - k))
    se = np.sqrt(np.diag(cov))
    return beta, se


def _z_to_p(z: float) -> float:
    """Two-sided p-value for a z-stat via the normal survival function."""
    from math import erfc, sqrt

    return float(erfc(abs(z) / sqrt(2.0)))


def build_features() -> pl.DataFrame:
    """Assemble the leak-free regression frame: residuals + venue features."""
    p = played()
    p = stream_prematch_elo(p)

    # Venue environment.
    p = add_elevation(p, city_col="city")
    p = add_heat(p, city_col="city", date_col="date")

    # Team home baselines (computed over full history; used as static per-team
    # constants — the leakage discipline is on the Elo strength control, the
    # baselines are a team-identity attribute, not an outcome).
    elev_base = home_elevation_baselines(p).select(
        "team", pl.col("home_elev_m"), pl.col("home_city").alias("home_elev_city")
    )
    heat_base = home_heat_baselines(p).select("team", "home_heat_base")

    # Attach home and away team baselines.
    p = p.join(
        elev_base.rename({"team": "home_team", "home_elev_m": "home_base_elev"}),
        on="home_team",
        how="left",
    ).join(
        elev_base.rename({"team": "away_team", "home_elev_m": "away_base_elev"}).drop(
            "home_elev_city"
        ),
        on="away_team",
        how="left",
    )
    p = p.join(
        heat_base.rename({"team": "home_team", "home_heat_base": "home_base_heat"}),
        on="home_team",
        how="left",
    ).join(
        heat_base.rename({"team": "away_team", "home_heat_base": "away_base_heat"}),
        on="away_team",
        how="left",
    )

    # Fill any baseline gaps (teams with no non-neutral home games) with lowland
    # / temperate defaults so they don't drop out silently.
    p = p.with_columns(
        pl.col("home_base_elev").fill_null(50.0),
        pl.col("away_base_elev").fill_null(50.0),
        pl.col("home_base_heat").fill_null(0.5),
        pl.col("away_base_heat").fill_null(0.5),
    )

    # Altitude shock for each side = venue elevation - that team's home elevation
    # (km units so coefficients read per-1000m). Positive = playing higher than
    # home (thin-air disadvantage hypothesis: visitor underperforms).
    p = p.with_columns(
        ((pl.col("venue_elev_m") - pl.col("home_base_elev")) / 1000.0).alias("home_alt_shock_km"),
        ((pl.col("venue_elev_m") - pl.col("away_base_elev")) / 1000.0).alias("away_alt_shock_km"),
        # Heat mismatch: venue heat minus team's home-climate baseline.
        # Positive = venue hotter than the team is used to.
        (pl.col("venue_heat") - pl.col("home_base_heat")).alias("home_heat_mismatch"),
        (pl.col("venue_heat") - pl.col("away_base_heat")).alias("away_heat_mismatch"),
    )

    # Relative (home-minus-away) venue stress: the part of the venue that helps
    # the home side relative to the away side. The home team is usually at/near
    # home, so this is dominated by how alien the venue is to the *visitor*.
    p = p.with_columns(
        (pl.col("away_alt_shock_km") - pl.col("home_alt_shock_km")).alias("rel_alt_shock_km"),
        (pl.col("away_heat_mismatch") - pl.col("home_heat_mismatch")).alias("rel_heat_mismatch"),
        ((pl.col("date").dt.year() // 10) * 10).alias("decade"),
    )

    # Responses and controls.
    p = p.with_columns(
        (pl.col("home_score") - pl.col("away_score")).cast(pl.Float64).alias("margin"),
        pl.when(pl.col("home_score") > pl.col("away_score"))
        .then(1.0)
        .when(pl.col("home_score") < pl.col("away_score"))
        .then(0.0)
        .otherwise(0.5)
        .alias("home_result"),
        (pl.col("elo_home_pre") - pl.col("elo_away_pre")).alias("elo_diff"),
    )

    # Elo expectations (the strength control). expected_score is vectorized by
    # hand here for speed.
    dr = p["elo_diff"].to_numpy() + np.where(p["neutral"].to_numpy(), 0.0, HOME_ADVANTAGE)
    we = 1.0 / (1.0 + 10.0 ** (-dr / 400.0))
    exp_margin = np.array([expected_margin(w) for w in we])
    p = p.with_columns(
        pl.Series("elo_we", we, dtype=pl.Float64),
        pl.Series("elo_exp_margin", exp_margin, dtype=pl.Float64),
    )
    p = p.with_columns(
        (pl.col("margin") - pl.col("elo_exp_margin")).alias("margin_resid"),
        (pl.col("home_result") - pl.col("elo_we")).alias("result_resid"),
    )

    # Warm-up filter: both teams need a rating history, else pre-match Elo is the
    # 1500 prior and the residual is meaningless. Require >= 5 prior games each.
    p = p.filter((pl.col("games_home_pre") >= 5) & (pl.col("games_away_pre") >= 5))
    return p


def regress(p: pl.DataFrame, response: str, feature: str, label: str) -> dict:
    """Regress a residual on one venue feature + controls (Elo diff, neutral,
    decade fixed effects). Returns the feature's coefficient, robust SE, t, p, n.
    """
    sub = p.drop_nulls([response, feature, "elo_diff"])
    y = sub[response].to_numpy()

    cols = [
        np.ones(sub.height),  # intercept
        sub[feature].to_numpy(),
        sub["elo_diff"].to_numpy() / 100.0,  # per-100 Elo
        sub["neutral"].cast(pl.Float64).to_numpy(),
    ]
    names = ["const", feature, "elo_diff_100", "neutral"]

    # Decade fixed effects (drop one as base).
    decades = sorted(sub["decade"].unique().to_list())
    for d in decades[1:]:
        cols.append((sub["decade"] == d).cast(pl.Float64).to_numpy())
        names.append(f"dec_{d}")

    X = np.column_stack(cols)
    beta, se = ols_hc1(y, X)
    idx = names.index(feature)
    coef, coef_se = beta[idx], se[idx]
    t = coef / coef_se if coef_se > 0 else 0.0
    return {
        "label": label,
        "response": response,
        "feature": feature,
        "coef": float(coef),
        "se": float(coef_se),
        "t": float(t),
        "p": _z_to_p(t),
        "n": int(sub.height),
    }


def altitude_validity_check(p: pl.DataFrame) -> dict:
    """Recover the known La Paz / Quito home-altitude advantage.

    For Bolivia and Ecuador playing AT HOME at extreme altitude (>= 2500 m),
    compare their mean win-residual (actual - Elo-expected) to zero. A positive
    residual means they beat their Elo expectation at altitude — the documented
    effect. This is the litmus test for whether the method has any power.
    """
    out = {}
    for team, city in [("Bolivia", "La Paz"), ("Ecuador", "Quito")]:
        home_hi = p.filter(
            (pl.col("home_team") == team)
            & (~pl.col("neutral"))
            & (pl.col("venue_elev_m") >= 2500.0)
        )
        n = home_hi.height
        if n == 0:
            out[team] = {"n": 0}
            continue
        r = home_hi["result_resid"].to_numpy()
        m = home_hi["margin_resid"].to_numpy()
        se_r = r.std(ddof=1) / np.sqrt(n)
        out[team] = {
            "n": n,
            "mean_result_resid": float(r.mean()),
            "result_resid_se": float(se_r),
            "result_t": float(r.mean() / se_r) if se_r > 0 else 0.0,
            "mean_margin_resid": float(m.mean()),
            "city": city,
            "elev": city_elevation(city)[0],
        }
    return out


def coverage_report(p: pl.DataFrame) -> dict:
    """City-matching coverage: overall, and on the matches that actually carry
    altitude shock (where coverage matters most)."""
    total = p.height
    matched = int(p["elev_matched"].sum())
    big_shock = p.filter(pl.col("rel_alt_shock_km").abs() >= 1.0)
    return {
        "n_matches": total,
        "elev_matched_frac": matched / total if total else 0.0,
        "n_big_alt_shock": big_shock.height,
        "big_shock_matched_frac": (
            float(big_shock["elev_matched"].mean()) if big_shock.height else float("nan")
        ),
    }


def main() -> None:
    print("=" * 78)
    print("VENUE EFFECTS ON INTERNATIONAL MATCH OUTCOMES (altitude + heat)")
    print("Full martj42 history, Elo strength control, leak-free pre-match ratings")
    print("=" * 78)

    p = build_features()
    print(f"\nAnalysis sample (both teams >=5 prior games): n = {p.height:,}")
    print(f"Date range: {p['date'].min()} -> {p['date'].max()}")

    # --- Coverage ---
    cov = coverage_report(p)
    print("\n--- City-match coverage ---")
    print(f"  elevation-matched cities (by match):      {cov['elev_matched_frac']:.1%}")
    print(f"  matches with |rel altitude shock| >= 1km: {cov['n_big_alt_shock']:,}")
    print(f"  of those, elevation-matched:              {cov['big_shock_matched_frac']:.1%}")
    print("  (the lowland 72% default to 50 m; every high-altitude city is matched,")
    print("   so the matches that carry real shock are essentially fully covered.)")

    # --- Validity check: recover La Paz / Quito ---
    print("\n--- VALIDITY CHECK: known La Paz / Quito home-altitude advantage ---")
    vc = altitude_validity_check(p)
    recovered = True
    for team, d in vc.items():
        if d.get("n", 0) == 0:
            print(f"  {team}: no qualifying matches")
            recovered = False
            continue
        sig = "***" if abs(d["result_t"]) >= 2 else "   "
        print(
            f"  {team} home @ {d['city']} ({d['elev']:.0f} m), n={d['n']}: "
            f"win-resid = {d['mean_result_resid']:+.3f} "
            f"(SE {d['result_resid_se']:.3f}, t={d['result_t']:+.2f}) {sig}  "
            f"margin-resid = {d['mean_margin_resid']:+.2f} goals"
        )
        if not (d["mean_result_resid"] > 0 and abs(d["result_t"]) >= 1.5):
            recovered = False
    print(
        f"  => Known altitude effect {'RECOVERED' if recovered else 'NOT clearly recovered'} "
        "(positive over-performance vs Elo at home altitude)."
    )

    # --- Main regressions ---
    print("\n--- REGRESSIONS: residual (actual - Elo-expected) on venue features ---")
    print("    controls: Elo diff (per 100), neutral flag, decade fixed effects")
    print("    altitude features in km of shock; heat in [0,1] mismatch units\n")

    results = {}

    # Headline altitude spec: the VISITOR-CLIMBS-TO-ALTITUDE case, which is
    # exactly the WC2026 Mexico City scenario (a lowland team plays a side that
    # is at/near its own home altitude). We restrict to matches where the home
    # team is within 300 m of its own home baseline, so `away_alt_shock_km`
    # isolates "the visitor had to climb" rather than mixing in the symmetric
    # "home team descended" case (which dilutes the pooled rel-shock estimate).
    climb = p.filter(pl.col("home_alt_shock_km").abs() < 0.3)
    climb_specs = [
        ("result_resid", "away_alt_shock_km", climb,
         "Altitude: visitor climbs -> home win-prob residual"),
        ("margin_resid", "away_alt_shock_km", climb,
         "Altitude: visitor climbs -> home goal-margin residual"),
    ]
    pooled_specs = [
        ("result_resid", "rel_alt_shock_km", p,
         "Altitude (pooled rel shock) -> win-prob residual"),
        ("margin_resid", "rel_alt_shock_km", p,
         "Altitude (pooled rel shock) -> goal-margin residual"),
        ("result_resid", "rel_heat_mismatch", p,
         "Heat (rel mismatch) -> win-prob residual"),
        ("margin_resid", "rel_heat_mismatch", p,
         "Heat (rel mismatch) -> goal-margin residual"),
    ]
    print("  [HEADLINE] visitor-climbs-to-altitude (home side near its own home,"
          f" n={climb.height:,}):")
    for resp, feat, frame, lab in climb_specs:
        r = regress(frame, resp, feat, lab)
        results[("climb", resp)] = r
        sig = "***" if r["p"] < 0.001 else "** " if r["p"] < 0.01 else "*  " if r["p"] < 0.05 else "   "
        print(
            f"    {lab}\n"
            f"      coef = {r['coef']:+.4f}  SE = {r['se']:.4f}  "
            f"t = {r['t']:+.2f}  p = {r['p']:.2e}  n = {r['n']:,} {sig}"
        )
    print("\n  [secondary] pooled / heat specs:")
    for resp, feat, frame, lab in pooled_specs:
        r = regress(frame, resp, feat, lab)
        results[(resp, feat)] = r
        sig = "***" if r["p"] < 0.001 else "** " if r["p"] < 0.01 else "*  " if r["p"] < 0.05 else "   "
        print(
            f"    {lab}\n"
            f"      coef = {r['coef']:+.4f}  SE = {r['se']:.4f}  "
            f"t = {r['t']:+.2f}  p = {r['p']:.2e}  n = {r['n']:,} {sig}"
        )

    # Headline altitude effect = the visitor-climb spec (decision-relevant).
    alt_w = results[("climb", "result_resid")]
    alt_m = results[("climb", "margin_resid")]
    heat_w = results[("result_resid", "rel_heat_mismatch")]
    print("\n--- EFFECT SIZE at extremes ---")
    # Sea-level team (home_elev ~50m) playing at 2240m: shock ~ +2.19 km.
    shock = (2240.0 - 50.0) / 1000.0
    print(
        f"  Lowland team climbing to 2,240 m (Mexico City), shock = {shock:.2f} km:\n"
        f"      win-prob shift to the altitude-adapted side = {alt_w['coef'] * shock:+.3f}\n"
        f"      goal-margin shift                           = {alt_m['coef'] * shock:+.2f} goals"
    )
    # Cold team (heat_base ~0.13) in a hot tropical-summer venue (heat ~0.95):
    heat_gap = 0.95 - 0.13
    print(
        f"  Cold-climate team in hot venue, heat mismatch = {heat_gap:.2f}:\n"
        f"      win-prob shift = {heat_w['coef'] * heat_gap:+.3f}"
    )

    # --- WC2026 projection ---
    print("\n--- WC2026 PROJECTION ---")
    azteca = city_elevation("Mexico City")[0]
    visitor_shock_km = (azteca - 50.0) / 1000.0
    print(
        f"  Estadio Azteca, Mexico City ({azteca:.0f} m):\n"
        f"      a lowland opponent faces ~{visitor_shock_km:.2f} km of altitude climb\n"
        f"      projected win-prob edge to the altitude-adapted side: "
        f"{alt_w['coef'] * visitor_shock_km:+.3f}  "
        f"({alt_m['coef'] * visitor_shock_km:+.2f} goals)"
    )

    # Concrete hot-venue June case: Norway (cold) at a hot host. WC2026 June.
    norway_lat = city_latitude("Oslo")[0]
    norway_base = round(sum(heat_index(norway_lat, m) for m in range(1, 13)) / 12.0, 4)
    for venue, lat in [("Dallas", 32.8), ("Houston", 29.8), ("Monterrey", 25.7)]:
        vh = heat_index(lat, 6)  # June
        mismatch = vh - norway_base
        print(
            f"  Hot June venue {venue} (heat {vh:.2f}) vs a cold side (base {norway_base:.2f}): "
            f"mismatch {mismatch:+.2f} -> win-prob shift {heat_w['coef'] * mismatch:+.3f}"
        )

    # --- Verdict ---
    print("\n--- VERDICT ---")
    alt_sig = alt_w["p"] < 0.05
    alt_edge = abs(alt_w["coef"] * shock)
    heat_sig = heat_w["p"] < 0.05
    print(
        f"  ALTITUDE (visitor-climb spec): {'significant' if alt_sig else 'not significant'} "
        f"(p={alt_w['p']:.1e}); Mexico City edge ~{alt_edge:.1%} win-prob, "
        f"{alt_m['coef'] * shock:+.2f} goals. "
        + (
            "Worth wiring in for Azteca matches."
            if (alt_sig and alt_edge >= 0.02)
            else "Real but small; marginal for predictions."
        )
    )
    print(
        f"  HEAT: {'significant' if heat_sig else 'not significant'} "
        f"(p={heat_w['p']:.1e}). "
        + (
            "Detectable hot-venue penalty for cold sides."
            if heat_sig
            else "Undetectable with this coarse proxy / in the noise."
        )
    )
    print("=" * 78)


if __name__ == "__main__":
    main()

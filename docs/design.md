# World Cup Predictor, design spec

*Agreed 2026-06-10 (tournament eve). Target: full layered system live before the
Round of 32 on June 28. Baselines live during group stage to accumulate scored matches.*

## Goal

Forecast every WC 2026 match and the full tournament, with calibration
(Brier, log loss, RPS) as the success metric, not accuracy, and not betting profit.
Public, timestamped predictions; ablation-proven layers.

## Architecture (data flows one direction, L0 → L5)

| Layer | Contents |
|---|---|
| L0 ingestion | martj42 results (incl. 2026 fixtures), StatsBomb WC '18/'22 events, Transfermarkt (davidcariboo 12-table archive + salimt injuries/profiles), openfootball schedule/squads/stadiums, FIFA squads PDF (cross-check), ESPN hidden API (live, no key), The Odds API (daily snapshot), LLM intelligence reports |
| L1 player models | M1 ratings (club form, league-adjusted, age-curved, recency-weighted; sanity-checked vs market value). M2 expected-XI/minutes. M3 availability (injury status + tournament fatigue). Entity resolution FIFA↔FBref↔TM with `unmatched.csv` for manual review, never silent drops |
| L2 team synthesis | expected-XI aggregate attack/defense ratings, shrunk toward team Elo with a **learned** blend weight; injuries enter as starter-minus-replacement deltas |
| L3 match engine | minute-level Markov sim. State: (minute, scoreline, man-advantage, XIs). Intensities = L2 base × multipliers: score-state, red cards (empirical hazard), subs (rating delta + fresh legs at empirical sub times), fatigue/rest, venue (altitude/heat). Knockouts: extra-time module + shootout model (≈50/50 prior, no pretend edge) |
| L4 tournament MC | per-fixture scoreline distributions cached from 10k vectorized engine runs → 100k bracket sims sample from cache. Full FIFA tiebreakers + 495-combination third-place mapping (exhaustively unit-tested) |
| L5 evaluation | Brier / log loss / RPS per match; reliability curves; ablation ladder B0 Elo-only → B1 Dixon-Coles → B2 +player layer → B3 event engine, all on identical matches; de-vigged market odds as the public benchmark |

## LLM roles (boundary: reads, never computes)

1. **Intelligence officer**, scheduled web searches (injuries, suspensions, leaked
   lineups, camp news) → structured JSON `{player, status, source_url, confidence, date}`
   → feeds M3 like any other logged input. NIM proxy (DeepSeek V4 Flash) primary,
   Claude Haiku fallback.
2. **Critic**, post-run face-validity review; flags anomalies for human review,
   never overrides numbers.
3. **Explainer**, dashboard match previews citing the model's actual outputs.

No LLM-generated number enters the probability chain.

## System access

- Saved schedule state (104 matches, venues, kickoffs) updated as results arrive
- ESPN hidden API polled on matchdays: scores, status, lineups ~1h pre-kickoff
  (grades M2; triggers final pre-match run)
- Periodic LLM web intelligence (daily + pre-matchday)
- Daily odds snapshot (market baseline)
- **No path to edit history**: predictions commit pre-kickoff, eval reads git timestamps

## Validation plan

- 2022 backtest: simulate WC 2022 using only pre-2022 data; check calibration
- Tournament-format logic: exhaustive unit tests before any simulation is trusted
- Data gate: `scripts/validate_data.py` must pass before every modeling run

## Timeline

- **June 10–11**: repo, L0, B0/B1 baselines, tournament MC, first committed predictions
- **June 11–15**: FBref priority-queue scrape (predicted starters first), entity
  resolution, M1–M3
- **June 16–21**: minute-level engine, StatsBomb calibration, ablation harness
- **June 22–27**: dashboard, daily auto-update loop, 2022 backtest, lock before R32

## Open items

- The Odds API key (user signup pending)
- FIFA PDF ↔ squads.json cross-validation
- Venue altitude column (hand-built, 16 rows)
- Repo public flip before kickoff (timestamps only count in public)

# octopaul 🐙⚽

A layered, auditable World Cup 2026 forecasting system — the computational successor
to Paul the Octopus, who called the 2010 World Cup armed with nothing but mussels.
Ours has eight arms too:

1. **Ingestion** — historical results (49k matches, 1872→), StatsBomb event data
   (WC '18/'22), Transfermarkt values/injuries, FIFA squads, live schedule
2. **Player models** — club-form ratings, expected-XI prediction, availability
3. **Team synthesis** — player aggregates shrunk toward team Elo (the blend is *learned*)
4. **Match engine** — minute-by-minute Markov simulation: score-state effects, subs,
   red cards, fatigue, altitude (Estadio Azteca sits at 2,240 m), extra time, shootouts
5. **Tournament Monte Carlo** — 100k bracket sims with full FIFA tiebreakers and the
   495-combination third-place mapping
6. **Evaluation** — Brier / log loss / RPS per match, reliability curves, scored
   against de-vigged market odds
7. **LLM intelligence officer** — reads injury news and leaked lineups into structured,
   source-attributed inputs. *The LLM reads; it never computes probabilities.*
8. **Dashboard** — probabilities, trajectories, and all the math shown

## Honesty rules

- Predictions are committed **before kickoff**; git history is the timestamp.
  No retroactive edits, ever.
- Every model layer must *earn* its place: the ablation ladder
  (Elo-only → Dixon-Coles → +players → event engine) is scored on identical matches,
  and if a layer doesn't improve calibration, the results say so.
- Failed data pulls are logged, never silently imputed.

## Layout

```
src/octopaul/ingest/   L0 loaders (this is built)
src/octopaul/...       models, engine, tournament, eval, intel (in progress)
scripts/               validate_data.py — data room gate
predictions/           timestamped, committed forecasts
docs/design.md         the full architecture spec
```

Raw data lives outside the repo in the "data room"
(`OCTOPAUL_DATA_ROOM`, default `~/Documents/#36 World Cup`).

## Quickstart

```bash
uv sync
uv run octopaul show       # latest forecast + ledger summary
uv run octopaul live       # live ESPN scoreboard
uv run octopaul daily      # the full routine: update -> predict -> score -> sheet
uv run octopaul validate   # data room gate
uv run pytest
```

`octopaul daily` is the autonomous loop: refresh results (incl. same-day ESPN
finals), regenerate the 20k-sim forecast, score every finished match into the
Brier ledger, rebuild the paper money sheet. Commit `predictions/` afterwards —
the git timestamp is the audit trail.

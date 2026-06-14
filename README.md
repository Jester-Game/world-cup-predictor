# octopaul

A layered, auditable forecasting system for the 2026 World Cup. It is the
computational successor to Paul the Octopus, who famously called the 2010
tournament with nothing but two boxes of mussels. octopaul replaces the mussels
with a transparent statistical pipeline — and, unlike Paul, it shows its work
and keeps score of how wrong it was.

## What octopaul is (and what it is honestly trying to do)

octopaul produces a probability for every World Cup match (chance the home side
wins, the match is drawn, or the away side wins) and for the tournament as a
whole (each team's chance of reaching every round and lifting the trophy).

The goal is **calibrated** forecasts, not flashy ones. "Calibrated" means: when
octopaul says an outcome has a 30% chance, that kind of outcome should actually
happen about 30% of the time over the long run. Calibration is measured with
proper scoring rules (defined below), not with how many results it called
"correctly" — anyone can look smart picking favourites.

The honest bar is modest and stated up front:

- **This is not a get-rich tool.** The betting market (the de-vigged consensus
  odds, i.e. bookmaker prices with their built-in margin removed) aggregates
  enormous information and is very hard to beat. octopaul's aim is to be
  *competitive* with the market and to beat it only on the narrow matches where
  it holds a genuinely *orthogonal* signal — information the market underweights,
  such as altitude — rather than to systematically out-predict it everywhere.
- **Every prediction is timestamped and committed before kickoff.** The git
  history is the audit trail. There are no retroactive edits, ever.
- **Failed data pulls are logged, never silently filled in.** A missing number
  stays missing and visible.
- **A null result is a result.** If a feature does not improve the forecast, it
  is reported as a failure and left out. Most of the ideas we tried fell into
  this bucket (see the track record below).

The success metric is calibration measured against the market — not accuracy,
and not profit.

## How it works: the layered pipeline

Data flows in one direction, from raw inputs to published forecast. Each stage
has one job.

```mermaid
flowchart TD
    A["Ingestion (L0)<br/>match results 1872 to date<br/>StatsBomb WC 2018/2022 events<br/>Transfermarkt values and injuries<br/>schedule, squads, live ESPN, market odds"]
    B["Team strength models (L1/L2)<br/>Elo ratings + Dixon-Coles<br/>(goal-scoring rates per team)"]
    C["Match engine (L3)<br/>per-fixture score distributions<br/>+ altitude adjustment, extra time, shootouts"]
    D["Tournament Monte Carlo (L4)<br/>tens of thousands of simulated brackets<br/>full FIFA tiebreakers + 3rd-place mapping"]
    E["Evaluation (L5)<br/>Brier / log loss / RPS per match<br/>scored vs de-vigged market odds"]
    F["Intel + Dashboard<br/>LLM scouting (reads, never computes)<br/>web dashboard, paper-money sheet"]

    A --> B --> C --> D --> E --> F
    A -. live results .-> E
```

In plain terms:

1. **Ingestion** gathers the raw material: roughly 49,000 historical
   international results going back to 1872, detailed event data from the 2018
   and 2022 World Cups (StatsBomb), squad market values and injury records
   (Transfermarkt), the 2026 schedule and squads, the live ESPN scoreboard, and
   a daily snapshot of market odds. All of it is reached only through the loaders
   in `src/octopaul/ingest/` — nothing reads the raw files directly.

2. **Team strength** is estimated two ways and combined. **Elo** is the familiar
   chess-style rating where beating a strong team earns more points than beating
   a weak one. **Dixon-Coles** is a football-specific model that estimates each
   team's attacking and defensive rates and turns a fixture into a full
   distribution over scorelines (not just a win/draw/loss split), with a
   home-field bonus and a correction for the correlation in low-scoring games.
   Recent matches count more than old ones (a time-decay weight).

3. **The match engine** converts those rates into per-fixture scoreline
   probabilities and layers on the few effects that survived testing — most
   notably altitude — plus the knockout machinery (extra time and a roughly
   even-odds shootout model, with no pretend edge).

4. **Tournament Monte Carlo** plays the whole bracket out tens of thousands of
   times. "Monte Carlo" just means estimating the odds of complex events by
   simulating them many times and counting how often each thing happens. Each
   simulation respects the real FIFA group tiebreakers and the 495-combination
   rule for ranking third-placed teams. Counting across all runs gives each
   team's chance of advancing from its group, reaching each round, and winning.

5. **Evaluation** scores every finished match against what actually happened and
   against the market, and keeps a running ledger.

6. **Intel and dashboard** sit on top. An LLM "intelligence officer" reads injury
   and lineup news into structured, source-attributed inputs — it *reads*, it
   never computes a probability. The dashboard and a paper-money sheet present
   the output.

## The no-bullshit method: every layer is ablation-gated

An **ablation** is a controlled experiment that adds one ingredient to a baseline
and checks, out of sample, whether it actually helps. The baseline here is
Dixon-Coles. The test is run on held-out World Cups (2018 and 2022), scored on
the same matches and the same outcome rules as the live system, with strict
no-leakage checks so a feature can never peek at the result it is trying to
predict. Each candidate is also run as a **placebo** — the same machinery with
the new signal switched off — so any apparent gain from merely re-calibrating the
numbers is separated from real new information.

The rule is simple: **if a layer does not improve calibration against
Dixon-Coles, it does not ship.** We kept the nulls and are reporting them
honestly.

**Tested and rejected** (no out-of-sample improvement over Dixon-Coles):

- **Player / squad market value** — total Transfermarkt squad value as a strength
  signal. Null. (`scripts/ablate_value.py`)
- **Attack / defence value split** — splitting squad value into forward, defensive
  and midfield units instead of one total. Still null. (`scripts/ablate_situational.py`)
- **Dead-rubber / stakes asymmetry** — whether a team has already qualified or been
  eliminated going into its final group game. No usable lift. (`ablate_situational.py`)
- **Fatigue** — club minutes played in the ~10 months before the cutoff. Hurt by
  thin, Europe-biased coverage; no reliable signal. (`ablate_situational.py`)
- **Travel / rest** — distance from a team's previous venue and days of rest.
  Only the spread-out 2018 host (Russia) even varied; null. (`ablate_situational.py`)
- **Heat mismatch** — a coarse climate-stress proxy for hot venues. Did not move
  outcomes beyond team strength. (`scripts/analyze_venue_effects.py`)
- **Post-hoc calibration layers** — temperature scaling, shrinkage toward base
  rates, and matrix-Platt scaling on top of Dixon-Coles. None beat the
  uncalibrated model out of sample. (`scripts/ablate_calibration.py`)

**Tested and kept:**

- **Altitude** — the thin-air advantage at high-elevation venues (Mexico City's
  Estadio Azteca sits at about 2,240 m). This survived a leak-free test on full
  match history, recovered the known La Paz / Quito home-altitude effect, and is
  the one venue effect wired into the live forecast. It is gated to apply only at
  venues above 1,000 m. (`scripts/analyze_venue_effects.py`, `src/octopaul/features/venue.py`)

So the live model is, deliberately, close to a well-tuned Dixon-Coles plus an
altitude adjustment plus the tournament simulation around it. That is not a
disappointment — it is the honest finding.

## Live track record vs the market

Predictions are committed before each match and scored afterwards into
`predictions/scores_ledger.csv`. Each match is scored three ways:

- **Brier score** — squared error between the predicted probabilities and the
  one-hot actual outcome. Ranges 0 (perfect) to 2 (worst) for a three-way
  outcome. Lower is better.
- **Log loss** — punishes confident wrong calls harshly. Lower is better.
- **RPS** (ranked probability score) — like Brier but rewards being "close" on an
  ordered outcome (a home win missed as a draw hurts less than missed as an away
  win). Lower is better.

Every match is scored against octopaul's own forecast and against the de-vigged
market on the identical outcome.

**As of the latest scored fixtures (5 group-stage matches, 11–13 June 2026):**

| Source            | Mean Brier | Verdict        |
|-------------------|:----------:|----------------|
| octopaul model    |   0.813    | trails         |
| de-vigged market  |   0.676    | **leads**      |

**The market is currently ahead.** octopaul matched or narrowly beat the market
on the two clearest favourites (Mexico vs South Africa, South Korea vs Czech
Republic) and lost ground on the surprises (a USA rout of Paraguay, two draws the
model under-weighted). This is a tiny sample early in the group stage and is
reported exactly as it stands — no cherry-picking. The chart below is generated
directly from the ledger:

![Model vs market Brier per scored match](docs/ledger.svg)

For the live console summary, `octopaul show` prints the running mean across all
ledger entries (including re-scored matches from intermediate runs), so its
headline number will differ slightly from the de-duplicated per-match figures
above; both come from the same CSV.

## How to run it

```bash
uv sync
uv run octopaul <command>
```

| Command | What it does |
|---|---|
| `octopaul show` | latest tournament table, upcoming match probabilities, and the ledger summary (model vs market) |
| `octopaul serve` | run the local interactive dashboard server at `http://127.0.0.1:8765` |
| `octopaul dashboard` | build `dashboard/index.html` from the latest artifacts and open it |
| `octopaul daily` | the full autonomous routine: update results -> predict -> score -> rebuild the paper-money sheet -> rebuild the dashboard, stopping at the first failure |
| `octopaul predict` | run the Monte Carlo and write a new timestamped `predictions/<UTC>/` directory (`--sims`, `--seed`) |
| `octopaul scout <team>` | LLM intelligence officer: web-search injury and lineup news for a team into structured, source-attributed records |

Other helpers: `octopaul update` (refresh source CSVs), `octopaul score` (score
finished fixtures into the ledger), `octopaul sheet` (rebuild the paper-money
sheet), `octopaul validate` (run the data-room gate), and `octopaul live` (print
the live ESPN scoreboard).

After a `daily` run, commit `predictions/` — the git timestamp is the audit
trail that proves the forecast was published before kickoff.

## Layout

```
src/octopaul/ingest/      data loaders (the only path to the raw data room)
src/octopaul/models/      Elo, Dixon-Coles
src/octopaul/features/    venue (altitude/heat), situational features
src/octopaul/eval/        scoring metrics, market check, ablation harness
src/octopaul/intel/       LLM intelligence officer (reads, never computes)
scripts/                  prediction runner, backtests, ablations, dashboard
predictions/              timestamped, committed forecasts + scores_ledger.csv
docs/design.md            the full architecture spec
docs/ledger.svg           model-vs-market Brier chart (regenerated from the ledger)
```

Raw data lives outside the repo in the "data room"
(`OCTOPAUL_DATA_ROOM`, default `~/Documents/#36 World Cup`) and is reached only
through the loaders in `src/octopaul/ingest/`.

## Tests

```bash
uv run pytest
```

The tournament-format logic (group tiebreakers, the third-place mapping, extra
time and shootouts) is exhaustively unit-tested before any simulation is trusted,
and the data gate must pass before every modeling run.

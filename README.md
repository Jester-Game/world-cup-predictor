# World Cup Predictor

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Jester-Game/world-cup-predictor/blob/main/notebooks/00_start_here.ipynb)

A working football forecasting system, taken apart so you can see how it is
built. It rates every international team, turns any fixture into a probability,
simulates a whole tournament, and then grades itself honestly against the
betting market.

It was run live through the 2026 World Cup. Every forecast was committed to git
before kickoff, so the record cannot be edited after the fact. Over 75 matches
it finished level with the market, and the team it made favourite won the
tournament.

You can point it at any tournament in the data and watch it forecast matches it
has never seen.

**New here? Start with [the notebooks](#the-guided-path).** They go from the raw
data to building your own idea, explaining the maths as it comes up.

---

![Brier gap per match against the betting market](docs/img/ledger.png)

*Per-match Brier gap against the de-vigged betting market over 75 scored matches. The model was better in 37 of 75, and the mean gap was +0.0004.*

## Fifteen minutes to your first forecast

You need Python 3.12 and [uv](https://docs.astral.sh/uv/). The first download is
about 7 MB.

```bash
git clone <this-repo>
cd world-cup-predictor
uv sync
uv run worldcup setup core
uv run worldcup backtest --year 2018
```

That last command fits the model on everything up to the day before the 2018
World Cup, forecasts all 64 matches it has never seen, and scores itself.

**Prefer notebooks?**

```bash
uv run jupyter lab notebooks/
```

**On Colab?** Click the badge at the top, or open any notebook from `notebooks/`.
The first cell clones the project, installs it and downloads the data, so there
is nothing to set up locally.

Colab reads this repository over plain HTTPS with no credentials, so the
notebooks only work once the repository is public. While it is private the first
cell stops with a message saying exactly that, rather than failing obscurely.

---

## The guided path

Six notebooks, in order. Each ends where the next begins. Every import is
explained the first time it appears, and the maths arrives when you need it
rather than up front.

| # | Notebook | What you build | Maths and ideas |
|---|---|---|---|
| 0 | `00_start_here.ipynb` | Setup, and a forecast of the 2018 final it has never seen | the shareable entry point |
| 1 | `01_the_data.ipynb` | Load 49,000 matches, measure home advantage yourself | dataframes, base rates |
| 2 | `02_rating_teams.ipynb` | One strength number per team | logistic function, learning from prediction error |
| 3 | `03_predicting_a_match.ipynb` | Full scoreline probabilities for any fixture | Poisson processes, maximum likelihood, exponential decay |
| 4 | `04_simulating_a_tournament.ipynb` | Championship odds for 48 teams | Monte Carlo, law of large numbers, standard error |
| 5 | `05_was_it_any_good.ipynb` | Grade your own forecasts | proper scoring rules, cross-entropy, calibration |
| 6 | `06_test_your_own_idea.ipynb` | Add a feature without fooling yourself | leakage, placebo controls, statistical power |

Notebook 2 is where the machine-learning connection lands. The Elo update is
`new = old + K x (what happened - what we expected)`, the same shape as the
gradient step that trains a neural network, with `K` playing the part of the
learning rate. Notebook 5 covers log loss, which is cross-entropy, the loss
function behind most classifiers you have met.

---

## Where to go next

Once the notebooks make sense, the project branches. Take whichever you like.

### Forecast past tournaments

The archive holds 201 tournaments going back to 1872.

```bash
uv run worldcup backtest --list "cup"                        # what is available
uv run worldcup backtest --year 2014                         # one World Cup
uv run worldcup backtest                                     # all of them, 1930 to 2026
uv run worldcup backtest --tournament "Copa América" --year 2024
```

Each run fits before the tournament starts, scores every match, compares Elo
against three decay settings and a uniform baseline, and prints a calibration
table.

Pooled over every World Cup from 1930 to 2026, that is 1,049 scoreable matches,
the goals model beats Elo on Brier by 0.0092 with a standard error of 0.0063,
wins on RPS, and loses narrowly on log loss. Real, small and mixed, which is the
honest summary of most of this project.

### Read the experiments

`experiments/` holds the eight ideas that were tested, seven of which failed,
with the code and the evidence for each.
[`experiments/README.md`](experiments/README.md) says what each one tried, what
data it needs, and why it did or did not survive.

They are kept rather than deleted because a rejected idea you can re-run is
worth more than a claim that it failed. Several failed for fixable reasons.

### See the 2026 record

`predictions/` holds every forecast in its own timestamped directory, committed
before the matches it covers. `predictions/scores_ledger.csv` is the scorecard.
`docs/retrospective.md` covers the twelve matches that were never forecast,
clearly labelled as computed after the fact.

```bash
uv run worldcup dashboard   # builds and opens a local summary page
```

---

## Getting more data

Only the core tier is needed to run the model. The rest is for experiments.

```bash
uv run worldcup setup --list          # what you have and what it unlocks
uv run worldcup setup core            # 7 MB, required
uv run worldcup setup statsbomb       # 380 MB, for the xG and engine experiments
uv run worldcup setup transfermarkt   # instructions, Kaggle needs an account
```

Downloads resume, so an interrupted statsbomb fetch picks up where it stopped.
Set `WORLDCUP_DATA_ROOM` to keep data outside the repo, which is worth doing on
Colab if you mount Drive.

---

## How the pieces fit

```mermaid
flowchart TD
    A["Match archive<br/>every international since 1872"]
    B["Team strength<br/>Elo, Dixon-Coles"]
    C["One match<br/>probability per scoreline"]
    D["One tournament<br/>Monte Carlo over the bracket"]
    E["Scoring<br/>Brier, log loss, calibration"]

    A --> B --> C --> D
    C --> E
    A -. what actually happened .-> E
```

Data flows one way. Each stage has one job, and each stage is a notebook.

---

## Layout

```
notebooks/            the guided path, start here
experiments/          the eight ideas that were tested, and their verdicts
src/worldcup/
  ingest/             the only code that touches raw files
  models/             Elo and Dixon-Coles
  features/           venue elevation and the altitude adjustment
  tournament/         group tiebreakers, third-place table, bracket
  eval/               scoring metrics and the experiment harness
  intel/              an optional language-model news reader
scripts/              setup, backtest, forecast runner, dashboard
data/schedule/        2026 fixtures, committed, 40 KB
data/raw/             downloaded, gitignored
predictions/          the committed 2026 forecasts and the scorecard
docs/design.md        the architecture spec, written before any of it existed
```

---

## What it actually found

Worth stating plainly, because write-ups of projects like this usually skip it.

**Kept:** altitude. Thin air at high venues hurts the side that climbed to get
there. It survived a leak-free test and recovered the known effect at La Paz and
Quito without being told about them.

**Rejected:** squad market value, attack and defence splits, dead-rubber
motivation, fatigue, travel and rest, heat, a minute-by-minute match engine, and
post-hoc calibration. Seven ideas, no gain.

**Unproven but promising:** expected goals beat plain goal counts on every
out-of-sample estimate and never cleared significance, because the event data
covers only 128 matches. The best starting point if you want to extend this.

So the live model is a well-tuned goals model plus one venue adjustment. That is
not a disappointment, it is the finding.

---

## Tests

```bash
uv run pytest
```

The tournament-format logic, meaning group tiebreakers, the third-place mapping,
extra time and shootouts, is tested exhaustively before any simulation is
trusted. A wrong tiebreaker silently corrupts every number downstream.

---

## Data sources

- International results: [martj42/international_results](https://github.com/martj42/international_results), CC0
- 2026 fixtures and venues: [openfootball](https://github.com/openfootball/worldcup), public domain
- Event data, optional: [StatsBomb open-data](https://github.com/statsbomb/open-data), free with attribution
- Player data, optional: [davidcariboo/player-scores](https://www.kaggle.com/datasets/davidcariboo/player-scores) on Kaggle

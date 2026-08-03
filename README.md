# octopaul

octopaul forecast the 2026 World Cup. It gave a probability to every match, simulated
the whole 48-team tournament, committed each forecast to git before kickoff, and kept
an honest scorecard against the betting market. It finished level with the market over
75 matches, and the team it made favourite won the thing.

It is named after Paul the Octopus, who called the 2010 World Cup from a tank with
two boxes of mussels. octopaul swaps the mussels for statistics, and unlike Paul it
shows its work.

The tournament is over, so the forecasting record is closed and cannot change. What
you can still do is point it at any past tournament in the archive and watch it
forecast matches it has never seen. That takes three commands and no API keys, and
[Getting it running](#getting-it-running) is the whole of it.

## Getting it running

Three commands, no API keys, about 13 MB of download. Tested from a clean clone.

```bash
uv sync
uv run octopaul setup
uv run octopaul backtest --year 2018
```

`setup` downloads the international match archive and checks it. The 2026 fixture
list ships with the repo. If you already keep the archive somewhere else, point
`OCTOPAUL_DATA_ROOM` at it and skip the download.

## Testing it against past tournaments

The interesting thing to do with a forecaster is aim it at matches it has never
seen. `octopaul backtest` fits the model on everything up to the day before a
tournament starts, then scores every match of it. Nothing after the cutoff is
visible to the fit, and a leakage assert re-checks that after the filter runs.

```bash
uv run octopaul backtest --list "cup"        # what is available
uv run octopaul backtest --year 2014         # one World Cup
uv run octopaul backtest --year 2018 2022    # several, plus a pooled summary
uv run octopaul backtest                     # every World Cup, 1930 to 2026
uv run octopaul backtest --tournament "Copa América" --year 2024
```

The archive holds 201 tournaments, so Euros, Copa América, the Asian Cup and the
Africa Cup of Nations all work the same way. Each run compares Elo against three
Dixon-Coles decay settings and a uniform baseline, prints a calibration table,
and writes the per-match scores to `data/processed/backtests/`.

Pooled over every World Cup from 1930 to 2026, that is 1,049 scoreable matches,
Dixon-Coles finishes ahead of Elo on Brier by 0.0092 with a standard error of
0.0063, ahead on RPS, and fractionally behind on log loss. Real but small, which
is the honest summary of most of this project.

Early editions field teams with no prior international record. No model can price
those matches, so they are dropped and the count is printed rather than quietly
absorbed.

## The honest goal

The point is not to get rich. The betting market is very good, it folds in a huge
amount of information, and beating it consistently is hard. octopaul's aim is more
modest and more honest:

- **Be well calibrated.** When it says an outcome has a 30 percent chance, that kind
  of outcome should happen about 30 percent of the time over the long run.
- **Find value only where it has a real edge.** It tries to beat the market on the
  narrow set of matches where it holds a signal the market underweights, not
  everywhere.
- **Never edit the record.** Every forecast is timestamped and committed to git
  before kickoff. The git history is the audit trail. There are no retroactive edits.
- **Treat a null as a result.** If an idea does not improve the forecast, it gets
  reported as a failure and left out. Most ideas we tried landed here.

Each forecast is scored against the betting market, specifically the de-vigged
consensus odds. De-vigging means taking the bookmaker prices and removing their
built-in margin so what is left is a fair probability. That is the bar to clear.

## How octopaul compares to the market

The tournament is over. Spain won it, beating Argentina 1-0 in extra time in the
final on July 19. The last committed forecast before we stepped away had Spain as
title favorite at 28.5 percent with Argentina second at 26.5, and those two were
also the model's top two by chance of reaching the final. The number one pick
lifted the trophy against the number two. That is one tournament, not proof of
anything, but it is the record.

Predictions were committed before each match and scored afterward into
[`predictions/scores_ledger.csv`](predictions/scores_ledger.csv). Counting each
match once, on its first pre-kickoff forecast, and only matches where a market
price exists, the final tally is 75 matches:

| Source | Mean Brier | Individual matchups |
|---|:---:|:---:|
| octopaul model | 0.5125 | won 37 of 75 |
| de-vigged market | 0.5128 | won 38 of 75 |

Brier score measures how well calibrated a probability was, ranging from 0 for a
perfect call to 2 for the worst possible one. Lower is better.

The honest framing is that this ended a coin flip. The model finished a hair ahead
on the mean, the market won one more individual matchup, and the lead changed
hands almost daily from the opener to the end. Here is why it swung:

- **On upset days the model pulls ahead.** When favorites get held, octopaul gains
  ground because it never overcommits to a strong team the way the market does. On
  15 June, 🇪🇸 Spain, 🇧🇪 Belgium, and 🇺🇾 Uruguay were all held to draws, and the
  model came out ahead on those.
- **On chalk days the market wins.** When the favorites win comfortably, the
  market's extra confidence pays off. On 16 June, 🇫🇷 France, 🇳🇴 Norway, and
  🇦🇷 Argentina all won, and the market scored better on those.

Over 75 matches those two patterns roughly cancelled. We do not claim octopaul
beat the market. It finished neck and neck with it, which against the best
public forecaster in the world is the result we set out to defend.

Twelve matches, including both semi-finals and the final, fell on days when
nothing was committed before kickoff. They are never scored and never backfilled;
[`docs/retrospective.md`](docs/retrospective.md) shows what the specification
would have said for each, clearly labeled as computed after the fact.

The chart shows every scored match as the gap between the two Brier scores. A
filled bar above the line is a match the model called better than the market, an
outlined bar below it is one the market called better.

![Brier gap per scored match, market minus model](docs/ledger.svg)

The chart below tracks the running mean for each side after every match, so you can
watch the lead trade back and forth.

![Running mean Brier, model vs market, across scored matches](docs/timeline.svg)

Both images are rebuilt from the ledger by `scripts/build_charts.py`, which runs as
part of `octopaul daily`. The console summary from `octopaul show` reports a running
mean across every ledger entry, including re-scored matches from intermediate runs,
so its headline figure differs slightly from the de-duplicated per-match numbers
above. Both come from the same CSV.

## How it works

Data flows one direction, from raw inputs to a published forecast. Each stage has
one job.

```mermaid
flowchart TD
    A["Ingest<br/>historical results since 1872<br/>2026 schedule and venues<br/>live scores, daily market odds"]
    B["Team strength<br/>Elo ratings<br/>time-decayed Dixon-Coles"]
    C["Match engine<br/>scoreline distribution per fixture<br/>altitude adjustment"]
    D["Tournament Monte Carlo<br/>thousands of full 48-team brackets<br/>FIFA tiebreakers"]
    E["Scoring<br/>Brier, log loss, RPS<br/>vs de-vigged market"]
    F["Dashboard<br/>tables, previews, paper-money sheet"]

    A --> B --> C --> D --> F
    C --> E
    A -. live results .-> E
```

In plain language:

1. **Pull the history.** octopaul gathers tens of thousands of historical
   international results going back to 1872, plus the 2026 schedule and squads, the
   live scoreboard, and a daily snapshot of market odds.

2. **Rate the teams two ways.** Elo is a team strength rating in the style chess
   uses, where beating a strong team earns more than beating a weak one. Dixon-Coles
   is a standard goals-based football model that estimates each team's attacking and
   defensive rates and turns a fixture into a full distribution over scorelines, not
   just a win, draw, or loss split. Recent matches count more than old ones, which is
   the time decay.

3. **Build each match.** The match engine turns those rates into scoreline
   probabilities and applies the one context adjustment that survived testing,
   altitude, since thin air at a high venue like Mexico City measurably helps the
   side adapted to it. The knockout machinery adds extra time and a roughly even-odds
   shootout, with no pretend edge.

4. **Simulate the tournament.** A Monte Carlo runs the entire bracket many thousands
   of times. Monte Carlo just means estimating the odds of complex events by
   simulating them over and over and counting how often each thing happens. Counting
   across all runs gives each team its chance of advancing, reaching each round, and
   winning the trophy.

5. **Keep score.** Every finished match is scored against what actually happened and
   against the de-vigged market, then logged to the ledger that never gets edited.

A dashboard and a paper-money sheet sit on top and present the output.

## The honest method

This is the part we are proudest of. Every idea was tested out of sample against
Dixon-Coles as the baseline, on held-out World Cups, with strict checks so a feature
could never peek at the result it was trying to predict. An idea was kept only if it
actually helped. If it did not, we wrote down that it did not and moved on.

### What we tested and rejected

Each of these failed to improve calibration over Dixon-Coles out of sample:

- **Total squad market value.** Using a team's combined transfer value as a strength
  signal. No gain.
- **Attack and defence value split.** Breaking that value into forward, midfield, and
  defensive units instead of one total. No gain.
- **Dead-rubber motivation.** Whether a team had already qualified or been eliminated
  before its last group game. No usable lift.
- **Fatigue.** Club minutes played in the months before the cutoff. Coverage was too
  thin and Europe-biased to give a reliable signal.
- **Travel and rest.** Distance from a team's previous venue and days off. No gain.
- **Heat.** A climate-stress proxy for hot venues. Did not move outcomes beyond plain
  team strength.
- **A full event-simulation engine.** A minute-by-minute match simulator that nests
  Dixon-Coles exactly. It matched the baseline but did not beat it, so it does not
  ship.
- **Probability calibration and shrinkage.** Temperature scaling and shrinkage toward
  base rates layered on top of the model. The model was already well calibrated, so
  these added nothing.

### What we kept

- **Altitude.** The thin-air advantage at high-elevation venues. It survived a
  leak-free test on the full match history, recovered the known home-altitude effect
  at places like La Paz and Quito, and is the one venue effect wired into the live
  forecast. It only applies above 1,000 metres.

### Promising but unproven

- **Expected goals (xG).** Rating teams on the quality of chances they create rather
  than on goals alone beat plain goals on every out-of-sample estimate we ran. The
  sample was too small to confirm, so we are watching it but not relying on it yet.

So the live model is, deliberately, a well-tuned Dixon-Coles plus an altitude
adjustment plus the tournament simulation around it. That is not a letdown. It is the
honest finding.

Most of those experiments needed roughly 1.2 GB of squad, transfer and event data
that the model itself never touches. Carrying that here would mean every reader
downloads a gigabyte to run code that was tested and set aside, so the experiment
scripts are not in this tree. They are in the history: `git show v1.0-tournament`
lists them, and each null result has its own commit explaining what was tried and
what came back. The ablation harness they all ran through, `eval/ablation.py`, is
still here, because `backtest` uses it.

## Everything else

| Command | What it does |
|---|---|
| `octopaul setup` | download the match archive and check it, run this first |
| `octopaul backtest` | score the model against a past tournament |
| `octopaul show` | the latest forecast and the track record against the market |
| `octopaul predict` | run the Monte Carlo and write a new timestamped forecast |
| `octopaul score` | score finished fixtures into the ledger |
| `octopaul validate` | run the data gate that must pass before a modeling run |
| `octopaul dashboard` | build the static dashboard and open it |
| `octopaul serve` | a local interactive web dashboard at `http://127.0.0.1:8765` |
| `octopaul sim` | an exploratory simulation, for poking at scenarios |
| `octopaul live` | the live scoreboard |
| `octopaul daily` | the full routine: refresh data, forecast, score, rebuild the dashboard |
| `octopaul scout <team>` | the LLM injury-news reader for a team |
| `octopaul update` | refresh the match archive to the latest upstream |
| `octopaul keys` | check which optional API keys are set |

After a `daily` run, commit the `predictions/` directory. The git timestamp is the
proof that the forecast was published before kickoff.

## Bring your own API keys

Core forecasting needs no keys. Two optional features use keys you supply yourself in
a `.env` file in the repo root:

- **`GROQ_API_KEY`** turns on `octopaul scout`, the web-search reader that pulls
  injury and lineup news into structured records. Free key at
  [console.groq.com](https://console.groq.com).
- **`THE_ODDS_API_KEY`** turns on live market odds in the money sheet. Free key at
  [the-odds-api.com](https://the-odds-api.com).

Copy [`.env.example`](.env.example) to `.env` and fill in whichever you want. The
`.env` file is gitignored and keys are never committed.

## Layout

```
src/octopaul/ingest/      the only path to the data, plus live scores
src/octopaul/models/      Elo and Dixon-Coles
src/octopaul/features/    venue elevation and the altitude adjustment
src/octopaul/eval/        scoring metrics, market check, ablation harness
src/octopaul/tournament/  group tiebreakers, third-place table, bracket
src/octopaul/intel/       the LLM scout, which reads news and never computes a number
scripts/                  setup, backtest, prediction runner, dashboard, charts
data/schedule/            the 2026 fixture list, committed, 40 KB
data/raw/                 the match archive, downloaded by setup, gitignored
predictions/              every committed forecast and scores_ledger.csv
docs/design.md            the architecture spec written before any of it existed
docs/retrospective.md     post-hoc reads on the matches never forecast, labelled
docs/ledger.svg           per-match Brier gap chart, rebuilt by build_charts.py
docs/timeline.svg         the running-mean lead-change chart, same script
```

## Tests

```bash
uv run pytest
```

The tournament-format logic, meaning the group tiebreakers, the third-place mapping,
extra time, and shootouts, is exhaustively unit-tested before any simulation is
trusted. The data gate must pass before every modeling run.

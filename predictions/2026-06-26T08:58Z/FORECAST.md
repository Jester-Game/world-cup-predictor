# octopaul forecast: 2026-06-26T08:58Z

`git 1588a6cd95` · data through **2026-06-25** · 20,000 simulations · seed 42

Model: Dixon-Coles (time-decayed, xi=0.0018, trained on martj42 >= 2015) score matrices for all matches; group stage settled with FIFA tiebreakers and official Annexe C third-place allocation; knockouts neutral-ground except when a venue-country host nation (per the fixed per-match schedule venues) is playing, in which case the host gets DC home advantage; 90-minute draws resolved by an Elo-expected-score Bernoulli coin (eloratings.net-style Elo through today).

## Tournament: top 12 by championship probability

| team | p_advance_r32 | p_qf | p_sf | p_final | p_champion |
|---|---|---|---|---|---|
| Argentina | 100.0% | 79.4% | 63.4% | 48.1% | 35.5% |
| Spain | 100.0% | 50.3% | 41.7% | 27.9% | 15.0% |
| France | 100.0% | 51.8% | 32.5% | 17.0% | 7.8% |
| Portugal | 100.0% | 43.3% | 23.7% | 12.8% | 5.5% |
| England | 100.0% | 40.3% | 23.2% | 10.1% | 5.1% |
| Brazil | 100.0% | 35.7% | 21.4% | 8.4% | 4.6% |
| Colombia | 100.0% | 44.5% | 19.8% | 10.5% | 4.5% |
| Netherlands | 100.0% | 39.1% | 20.1% | 9.6% | 3.4% |
| Morocco | 100.0% | 37.1% | 19.0% | 9.2% | 3.4% |
| Germany | 100.0% | 35.4% | 19.4% | 9.2% | 3.3% |
| Norway | 100.0% | 33.4% | 17.1% | 6.3% | 2.4% |
| Japan | 100.0% | 22.9% | 12.0% | 4.0% | 1.8% |

## Upcoming matches (next 72h)

| date | home | away | dc_p_home | dc_p_draw | dc_p_away | top_scorelines | p_over_2_5 |
|---|---|---|---|---|---|---|---|
| 2026-06-26 | Cape Verde | Saudi Arabia | 33.8% | 34.2% | 32.0% | 0-0:16.2%|1-1:14.6%|1-0:13.4% | 29.4% |
| 2026-06-26 | Egypt | Iran | 30.7% | 34.7% | 34.6% | 0-0:17.0%|1-1:14.6%|0-1:14.0% | 28.0% |
| 2026-06-26 | New Zealand | Belgium | 5.5% | 15.9% | 78.7% | 0-2:16.1%|0-1:13.1%|0-3:12.7% | 54.1% |
| 2026-06-26 | Norway | France | 30.1% | 26.0% | 43.9% | 1-1:12.1%|1-2:9.2%|0-1:7.4% | 57.1% |
| 2026-06-26 | Senegal | Iraq | 63.4% | 24.7% | 11.9% | 1-0:15.8%|2-0:14.3%|1-1:11.1% | 41.3% |
| 2026-06-26 | Uruguay | Spain | 14.8% | 28.4% | 56.8% | 0-1:17.1%|0-2:13.3%|0-0:13.3% | 34.9% |
| 2026-06-27 | Algeria | Austria | 31.9% | 31.6% | 36.6% | 1-1:14.6%|0-0:12.5%|0-1:11.7% | 37.0% |
| 2026-06-27 | Colombia | Portugal | 32.6% | 27.4% | 40.0% | 1-1:13.0%|1-2:8.8%|0-1:8.2% | 52.1% |
| 2026-06-27 | Croatia | Ghana | 56.8% | 27.2% | 16.0% | 1-0:15.0%|2-0:12.5%|1-1:12.4% | 40.0% |
| 2026-06-27 | DR Congo | Uzbekistan | 40.4% | 39.1% | 20.6% | 0-0:25.1%|1-0:20.2%|1-1:12.5% | 17.2% |
| 2026-06-27 | Jordan | Argentina | 1.9% | 9.1% | 89.0% | 0-2:16.8%|0-3:16.3%|0-4:11.9% | 62.7% |
| 2026-06-27 | Panama | England | 5.1% | 15.6% | 79.3% | 0-2:16.5%|0-1:13.4%|0-3:12.9% | 53.7% |

## Track record

111 matches scored. Model mean Brier **0.5576** vs market **0.5699** (lower is better; both scored on identical fixtures, market de-vigged).

## Honest notes

Probabilities are Monte Carlo estimates (s.e. ~0.3pp at p=25%). Knockout
extra-time/penalties use an Elo-weighted coin pending the match engine.
Player-level information is NOT yet wired in (pending ablation evidence).
This file was committed to git before the listed kickoffs; the commit
timestamp is the audit trail.

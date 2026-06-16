# octopaul forecast — 2026-06-16T06:44Z

`git cb36a89f2c` · data through **2026-06-15** · 20,000 simulations · seed 42

Model: Dixon-Coles (time-decayed, xi=0.0018, trained on martj42 >= 2015) score matrices for all matches; group stage settled with FIFA tiebreakers and official Annexe C third-place allocation; knockouts neutral-ground except when a venue-country host nation (per the fixed per-match schedule venues) is playing, in which case the host gets DC home advantage; 90-minute draws resolved by an Elo-expected-score Bernoulli coin (eloratings.net-style Elo through today).

## Tournament — top 12 by championship probability

| team | p_advance_r32 | p_qf | p_sf | p_final | p_champion |
|---|---|---|---|---|---|
| Argentina | 97.4% | 63.9% | 50.1% | 37.0% | 26.4% |
| Spain | 94.4% | 44.6% | 33.2% | 22.4% | 13.5% |
| England | 97.4% | 42.1% | 26.3% | 14.3% | 8.0% |
| France | 90.6% | 39.3% | 24.1% | 12.7% | 6.4% |
| Brazil | 97.1% | 38.1% | 21.7% | 10.9% | 5.2% |
| Portugal | 90.0% | 36.6% | 19.6% | 10.5% | 5.0% |
| Colombia | 88.7% | 33.6% | 17.5% | 9.0% | 4.2% |
| Germany | 99.7% | 35.9% | 20.1% | 9.5% | 4.1% |
| Morocco | 94.5% | 34.4% | 18.8% | 9.1% | 4.1% |
| Japan | 92.3% | 29.6% | 15.7% | 7.2% | 3.1% |
| Netherlands | 93.6% | 29.9% | 15.9% | 7.3% | 3.1% |
| Norway | 87.3% | 28.1% | 14.3% | 6.4% | 2.6% |

## Upcoming matches (next 72h)

| date | home | away | dc_p_home | dc_p_draw | dc_p_away | top_scorelines | p_over_2_5 |
|---|---|---|---|---|---|---|---|
| 2026-06-16 | Argentina | Algeria | 55.8% | 30.9% | 13.4% | 1-0:20.5%|0-0:17.3%|2-0:14.0% | 27.2% |
| 2026-06-16 | Austria | Jordan | 66.9% | 21.3% | 11.7% | 2-0:12.9%|1-0:11.9%|1-1:10.2% | 52.6% |
| 2026-06-16 | France | Senegal | 48.1% | 28.3% | 23.6% | 1-1:13.4%|1-0:11.7%|0-0:9.6% | 44.4% |
| 2026-06-16 | Iraq | Norway | 8.2% | 20.6% | 71.2% | 0-2:16.0%|0-1:15.4%|0-3:10.5% | 45.7% |
| 2026-06-17 | England | Croatia | 49.9% | 30.7% | 19.4% | 1-0:16.1%|0-0:14.0%|1-1:13.4% | 33.5% |
| 2026-06-17 | Ghana | Panama | 38.7% | 29.9% | 31.5% | 1-1:14.1%|1-0:10.6%|0-0:10.3% | 42.7% |
| 2026-06-17 | Portugal | DR Congo | 56.3% | 30.0% | 13.7% | 1-0:19.6%|0-0:16.0%|2-0:13.9% | 29.3% |
| 2026-06-17 | Uzbekistan | Colombia | 9.5% | 23.2% | 67.4% | 0-1:16.9%|0-2:15.8%|0-0:10.6% | 40.9% |
| 2026-06-18 | Canada | Qatar | 77.3% | 16.3% | 6.4% | 2-0:14.9%|1-0:11.9%|3-0:11.8% | 56.4% |
| 2026-06-18 | Czech Republic | South Africa | 49.3% | 28.3% | 22.5% | 1-1:13.4%|1-0:12.2%|0-0:9.9% | 43.5% |
| 2026-06-18 | Mexico | South Korea | 52.7% | 27.6% | 19.7% | 1-0:13.0%|1-1:13.0%|2-0:10.8% | 43.1% |
| 2026-06-18 | Switzerland | Bosnia and Herzegovina | 66.1% | 22.2% | 11.7% | 2-0:13.5%|1-0:13.0%|1-1:10.5% | 49.2% |

## Track record

47 matches scored. Model mean Brier **0.6891** vs market **0.7244** (lower is better; both scored on identical fixtures, market de-vigged).

## Honest notes

Probabilities are Monte Carlo estimates (s.e. ~0.3pp at p=25%). Knockout
extra-time/penalties use an Elo-weighted coin pending the match engine.
Player-level information is NOT yet wired in (pending ablation evidence).
This file was committed to git before the listed kickoffs; the commit
timestamp is the audit trail.

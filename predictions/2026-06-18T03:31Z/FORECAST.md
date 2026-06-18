# octopaul forecast: 2026-06-18T03:31Z

`git c25d851e64` · data through **2026-06-17** · 20,000 simulations · seed 42

Model: Dixon-Coles (time-decayed, xi=0.0018, trained on martj42 >= 2015) score matrices for all matches; group stage settled with FIFA tiebreakers and official Annexe C third-place allocation; knockouts neutral-ground except when a venue-country host nation (per the fixed per-match schedule venues) is playing, in which case the host gets DC home advantage; 90-minute draws resolved by an Elo-expected-score Bernoulli coin (eloratings.net-style Elo through today).

## Tournament: top 12 by championship probability

| team | p_advance_r32 | p_qf | p_sf | p_final | p_champion |
|---|---|---|---|---|---|
| Argentina | 99.9% | 71.0% | 58.1% | 43.0% | 32.2% |
| Spain | 94.6% | 45.4% | 34.4% | 23.0% | 12.5% |
| England | 99.8% | 47.8% | 29.3% | 14.5% | 8.1% |
| France | 99.2% | 45.5% | 28.4% | 14.9% | 7.2% |
| Brazil | 97.2% | 36.7% | 20.3% | 9.6% | 4.7% |
| Colombia | 88.5% | 37.3% | 17.1% | 8.4% | 3.9% |
| Portugal | 85.0% | 34.6% | 17.1% | 8.6% | 3.9% |
| Germany | 99.8% | 34.8% | 19.1% | 9.3% | 3.7% |
| Morocco | 94.1% | 33.3% | 17.7% | 8.6% | 3.7% |
| Norway | 98.3% | 34.2% | 17.7% | 7.5% | 3.0% |
| Netherlands | 93.4% | 30.7% | 15.7% | 7.2% | 2.9% |
| Japan | 91.7% | 27.4% | 14.3% | 6.4% | 2.5% |

## Upcoming matches (next 72h)

| date | home | away | dc_p_home | dc_p_draw | dc_p_away | top_scorelines | p_over_2_5 |
|---|---|---|---|---|---|---|---|
| 2026-06-18 | Canada | Qatar | 77.5% | 16.2% | 6.3% | 2-0:15.0%|1-0:11.9%|3-0:11.9% | 56.5% |
| 2026-06-18 | Czech Republic | South Africa | 50.0% | 28.1% | 21.9% | 1-1:13.3%|1-0:12.3%|2-0:10.0% | 43.7% |
| 2026-06-18 | Mexico | South Korea | 52.7% | 27.6% | 19.7% | 1-0:13.0%|1-1:13.0%|2-0:10.9% | 43.0% |
| 2026-06-18 | Switzerland | Bosnia and Herzegovina | 65.9% | 22.3% | 11.8% | 2-0:13.5%|1-0:13.1%|1-1:10.5% | 49.0% |
| 2026-06-19 | Brazil | Haiti | 87.9% | 8.8% | 3.3% | 3-0:11.7%|2-0:10.3%|4-0:9.9% | 76.6% |
| 2026-06-19 | Scotland | Morocco | 16.2% | 33.1% | 50.8% | 0-1:20.0%|0-0:18.6%|1-1:12.4% | 25.1% |
| 2026-06-19 | Turkey | Paraguay | 39.8% | 29.6% | 30.7% | 1-1:14.0%|1-0:10.5%|0-0:10.0% | 43.5% |
| 2026-06-19 | United States | Australia | 31.5% | 28.5% | 40.0% | 1-1:13.6%|0-1:9.4%|1-2:8.7% | 47.6% |
| 2026-06-20 | Ecuador | Curaçao | 84.5% | 12.9% | 2.6% | 2-0:19.6%|3-0:15.8%|1-0:15.8% | 50.8% |
| 2026-06-20 | Germany | Ivory Coast | 51.3% | 28.4% | 20.3% | 1-0:13.4%|1-1:13.2%|2-0:10.7% | 41.2% |
| 2026-06-20 | Netherlands | Sweden | 62.9% | 19.3% | 17.9% | 2-1:9.1%|1-1:7.9%|3-1:7.6% | 73.2% |
| 2026-06-20 | Tunisia | Japan | 9.2% | 23.5% | 67.3% | 0-1:17.6%|0-2:16.1%|0-0:11.3% | 39.2% |

## Track record

52 matches scored. Model mean Brier **0.6753** vs market **0.6949** (lower is better; both scored on identical fixtures, market de-vigged).

## Honest notes

Probabilities are Monte Carlo estimates (s.e. ~0.3pp at p=25%). Knockout
extra-time/penalties use an Elo-weighted coin pending the match engine.
Player-level information is NOT yet wired in (pending ablation evidence).
This file was committed to git before the listed kickoffs; the commit
timestamp is the audit trail.

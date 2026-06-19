# octopaul forecast: 2026-06-19T22:25Z

`git 2ad0fc1fdc` · data through **2026-06-19** · 20,000 simulations · seed 42

Model: Dixon-Coles (time-decayed, xi=0.0018, trained on martj42 >= 2015) score matrices for all matches; group stage settled with FIFA tiebreakers and official Annexe C third-place allocation; knockouts neutral-ground except when a venue-country host nation (per the fixed per-match schedule venues) is playing, in which case the host gets DC home advantage; 90-minute draws resolved by an Elo-expected-score Bernoulli coin (eloratings.net-style Elo through today).

## Tournament: top 12 by championship probability

| team | p_advance_r32 | p_qf | p_sf | p_final | p_champion |
|---|---|---|---|---|---|
| Argentina | 99.9% | 71.1% | 57.4% | 43.0% | 31.8% |
| Spain | 95.0% | 45.9% | 35.0% | 23.1% | 12.7% |
| France | 99.2% | 45.8% | 28.7% | 15.5% | 7.8% |
| England | 99.8% | 44.6% | 26.7% | 12.8% | 7.2% |
| Colombia | 98.5% | 43.8% | 20.4% | 10.5% | 4.7% |
| Brazil | 97.5% | 36.4% | 19.8% | 9.2% | 4.4% |
| Portugal | 86.9% | 34.1% | 17.2% | 8.7% | 3.8% |
| Germany | 99.8% | 33.7% | 18.7% | 8.9% | 3.7% |
| Norway | 98.5% | 33.5% | 17.4% | 7.8% | 3.2% |
| Morocco | 94.2% | 31.5% | 16.4% | 7.6% | 3.1% |
| Netherlands | 93.4% | 28.4% | 14.5% | 6.5% | 2.8% |
| Japan | 91.7% | 27.4% | 13.8% | 6.3% | 2.5% |

## Upcoming matches (next 72h)

| date | home | away | dc_p_home | dc_p_draw | dc_p_away | top_scorelines | p_over_2_5 |
|---|---|---|---|---|---|---|---|
| 2026-06-19 | Brazil | Haiti | 87.9% | 8.8% | 3.3% | 3-0:11.7%|2-0:10.3%|4-0:9.9% | 76.7% |
| 2026-06-19 | Scotland | Morocco | 16.2% | 33.2% | 50.6% | 0-1:20.0%|0-0:18.7%|1-1:12.5% | 25.1% |
| 2026-06-19 | Turkey | Paraguay | 39.2% | 29.6% | 31.2% | 1-1:14.0%|1-0:10.4%|0-0:10.0% | 43.6% |
| 2026-06-20 | Ecuador | Curaçao | 84.7% | 12.8% | 2.6% | 2-0:19.6%|3-0:15.9%|1-0:15.7% | 51.0% |
| 2026-06-20 | Germany | Ivory Coast | 51.4% | 28.4% | 20.2% | 1-0:13.5%|1-1:13.2%|0-0:10.8% | 41.0% |
| 2026-06-20 | Netherlands | Sweden | 62.4% | 19.5% | 18.1% | 2-1:9.1%|1-1:8.0%|3-1:7.5% | 72.7% |
| 2026-06-20 | Tunisia | Japan | 9.3% | 23.7% | 67.1% | 0-1:17.7%|0-2:16.1%|0-0:11.4% | 38.8% |
| 2026-06-21 | Belgium | Iran | 56.2% | 24.8% | 19.0% | 1-1:11.8%|1-0:10.4%|2-0:10.2% | 52.5% |
| 2026-06-21 | New Zealand | Egypt | 15.3% | 33.4% | 51.3% | 0-1:20.8%|0-0:19.5%|0-2:12.7% | 23.8% |
| 2026-06-21 | Spain | Saudi Arabia | 81.3% | 14.3% | 4.4% | 2-0:16.5%|3-0:13.6%|1-0:12.9% | 55.6% |
| 2026-06-21 | Uruguay | Cape Verde | 57.3% | 30.9% | 11.8% | 1-0:21.9%|0-0:18.4%|2-0:14.7% | 25.4% |

## Track record

75 matches scored. Model mean Brier **0.5977** vs market **0.6089** (lower is better; both scored on identical fixtures, market de-vigged).

## Honest notes

Probabilities are Monte Carlo estimates (s.e. ~0.3pp at p=25%). Knockout
extra-time/penalties use an Elo-weighted coin pending the match engine.
Player-level information is NOT yet wired in (pending ablation evidence).
This file was committed to git before the listed kickoffs; the commit
timestamp is the audit trail.

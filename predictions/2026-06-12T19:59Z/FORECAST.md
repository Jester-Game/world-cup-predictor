# octopaul forecast — 2026-06-12T19:59Z

`git 7054fa88d7` · data through **2026-06-10** · 20,000 simulations · seed 42

Model: Dixon-Coles (time-decayed, xi=0.0018, trained on martj42 >= 2015) score matrices for all matches; group stage settled with FIFA tiebreakers and official Annexe C third-place allocation; knockouts neutral-ground except when a venue-country host nation (per the fixed per-match schedule venues) is playing, in which case the host gets DC home advantage; 90-minute draws resolved by an Elo-expected-score Bernoulli coin (eloratings.net-style Elo through today).

## Tournament — top 12 by championship probability

| team | p_advance_r32 | p_qf | p_sf | p_final | p_champion |
|---|---|---|---|---|---|
| Argentina | 97.7% | 61.3% | 47.2% | 34.5% | 24.2% |
| Spain | 99.2% | 49.4% | 37.5% | 25.7% | 15.5% |
| England | 97.9% | 44.8% | 27.8% | 15.1% | 8.3% |
| France | 91.0% | 39.3% | 23.6% | 12.2% | 6.2% |
| Brazil | 97.1% | 39.7% | 23.1% | 11.5% | 5.7% |
| Portugal | 90.5% | 36.1% | 18.8% | 9.9% | 4.8% |
| Colombia | 89.1% | 33.4% | 17.3% | 8.6% | 3.9% |
| Morocco | 93.7% | 32.5% | 17.4% | 7.9% | 3.6% |
| Germany | 98.2% | 33.7% | 18.2% | 8.5% | 3.6% |
| Japan | 90.3% | 29.6% | 15.6% | 7.3% | 3.3% |
| Ecuador | 94.1% | 30.1% | 15.9% | 7.5% | 3.2% |
| Netherlands | 91.3% | 29.9% | 15.8% | 7.2% | 3.2% |

## Upcoming matches (next 72h)

| date | home | away | dc_p_home | dc_p_draw | dc_p_away | top_scorelines | p_over_2_5 |
|---|---|---|---|---|---|---|---|
| 2026-06-12 | Canada | Bosnia and Herzegovina | 60.3% | 26.0% | 13.7% | 1-0:15.9%|2-0:13.6%|1-1:11.7% | 39.6% |
| 2026-06-12 | United States | Paraguay | 30.6% | 29.0% | 40.4% | 1-1:13.8%|0-1:10.2%|0-0:9.4% | 45.1% |
| 2026-06-13 | Australia | Turkey | 31.3% | 29.9% | 38.7% | 1-1:14.1%|0-1:10.8%|0-0:10.5% | 41.9% |
| 2026-06-13 | Brazil | Morocco | 32.7% | 34.1% | 33.2% | 0-0:16.2%|1-1:14.6%|0-1:13.3% | 29.3% |
| 2026-06-13 | Haiti | Scotland | 11.8% | 19.2% | 69.0% | 0-2:11.3%|1-2:9.7%|0-1:9.2% | 60.8% |
| 2026-06-13 | Qatar | Switzerland | 2.8% | 8.0% | 89.3% | 0-3:12.2%|0-4:10.6%|0-2:10.6% | 76.8% |
| 2026-06-14 | Germany | Curaçao | 94.8% | 4.1% | 1.1% | 4-0:12.2%|3-0:11.4%|5-0:10.3% | 84.9% |
| 2026-06-14 | Ivory Coast | Ecuador | 18.4% | 41.5% | 40.2% | 0-0:29.3%|0-1:22.1%|1-0:12.1% | 13.3% |
| 2026-06-14 | Netherlands | Japan | 32.3% | 31.6% | 36.1% | 1-1:14.5%|0-0:12.7%|0-1:11.9% | 36.5% |
| 2026-06-14 | Sweden | Tunisia | 45.5% | 27.8% | 26.7% | 1-1:13.3%|1-0:10.3%|2-1:9.2% | 47.6% |

## Track record

2 matches scored. Model mean Brier **0.3792** vs market **0.3972** (lower is better; both scored on identical fixtures, market de-vigged).

## Honest notes

Probabilities are Monte Carlo estimates (s.e. ~0.3pp at p=25%). Knockout
extra-time/penalties use an Elo-weighted coin pending the match engine.
Player-level information is NOT yet wired in (pending ablation evidence).
This file was committed to git before the listed kickoffs; the commit
timestamp is the audit trail.

# octopaul forecast — 2026-06-13T19:54Z

`git 058487a041` · data through **2026-06-12** · 20,000 simulations · seed 42

Model: Dixon-Coles (time-decayed, xi=0.0018, trained on martj42 >= 2015) score matrices for all matches; group stage settled with FIFA tiebreakers and official Annexe C third-place allocation; knockouts neutral-ground except when a venue-country host nation (per the fixed per-match schedule venues) is playing, in which case the host gets DC home advantage; 90-minute draws resolved by an Elo-expected-score Bernoulli coin (eloratings.net-style Elo through today).

## Tournament — top 12 by championship probability

| team | p_advance_r32 | p_qf | p_sf | p_final | p_champion |
|---|---|---|---|---|---|
| Argentina | 97.7% | 60.8% | 47.2% | 34.9% | 24.8% |
| Spain | 99.2% | 49.3% | 37.6% | 26.3% | 16.0% |
| England | 98.0% | 43.2% | 26.3% | 14.1% | 7.6% |
| France | 91.2% | 38.8% | 22.9% | 11.8% | 5.7% |
| Brazil | 96.9% | 38.7% | 22.8% | 11.3% | 5.3% |
| Portugal | 90.7% | 35.8% | 19.3% | 10.3% | 5.1% |
| Colombia | 89.7% | 33.2% | 17.2% | 8.8% | 4.0% |
| Germany | 98.3% | 33.7% | 18.6% | 8.6% | 3.9% |
| Morocco | 93.5% | 32.0% | 17.2% | 7.7% | 3.5% |
| Japan | 90.7% | 30.4% | 16.3% | 7.4% | 3.3% |
| Netherlands | 91.6% | 30.6% | 16.5% | 7.4% | 3.1% |
| Ecuador | 94.0% | 29.7% | 15.5% | 7.1% | 3.1% |

## Upcoming matches (next 72h)

| date | home | away | dc_p_home | dc_p_draw | dc_p_away | top_scorelines | p_over_2_5 |
|---|---|---|---|---|---|---|---|
| 2026-06-13 | Australia | Turkey | 31.4% | 30.0% | 38.7% | 1-1:14.1%|0-1:10.8%|0-0:10.5% | 41.9% |
| 2026-06-13 | Brazil | Morocco | 32.5% | 34.2% | 33.3% | 0-0:16.4%|1-1:14.6%|0-1:13.4% | 29.0% |
| 2026-06-13 | Haiti | Scotland | 11.9% | 19.3% | 68.8% | 0-2:11.3%|1-2:9.7%|0-1:9.3% | 60.6% |
| 2026-06-13 | Qatar | Switzerland | 2.7% | 7.9% | 89.3% | 0-3:12.2%|0-4:10.6%|0-2:10.6% | 76.9% |
| 2026-06-14 | Germany | Curaçao | 94.9% | 4.0% | 1.1% | 4-0:12.2%|3-0:11.4%|5-0:10.4% | 85.1% |
| 2026-06-14 | Ivory Coast | Ecuador | 18.5% | 41.6% | 39.9% | 0-0:29.4%|0-1:22.0%|1-0:12.1% | 13.2% |
| 2026-06-14 | Netherlands | Japan | 32.3% | 31.7% | 36.0% | 1-1:14.5%|0-0:12.7%|0-1:11.9% | 36.4% |
| 2026-06-14 | Sweden | Tunisia | 45.6% | 27.8% | 26.6% | 1-1:13.3%|1-0:10.3%|2-1:9.2% | 47.7% |
| 2026-06-15 | Belgium | Egypt | 53.5% | 29.2% | 17.3% | 1-0:16.3%|0-0:13.1%|1-1:12.8% | 35.2% |
| 2026-06-15 | Iran | New Zealand | 61.8% | 26.3% | 11.9% | 1-0:17.9%|2-0:14.8%|0-0:12.7% | 35.9% |
| 2026-06-15 | Saudi Arabia | Uruguay | 12.1% | 31.2% | 56.7% | 0-1:22.0%|0-0:18.7%|0-2:14.6% | 24.9% |
| 2026-06-15 | Spain | Cape Verde | 88.8% | 8.7% | 2.5% | 3-0:14.3%|2-0:13.5%|4-0:11.3% | 70.0% |

## Track record

7 matches scored. Model mean Brier **0.6878** vs market **0.5241** (lower is better; both scored on identical fixtures, market de-vigged).

## Honest notes

Probabilities are Monte Carlo estimates (s.e. ~0.3pp at p=25%). Knockout
extra-time/penalties use an Elo-weighted coin pending the match engine.
Player-level information is NOT yet wired in (pending ablation evidence).
This file was committed to git before the listed kickoffs; the commit
timestamp is the audit trail.

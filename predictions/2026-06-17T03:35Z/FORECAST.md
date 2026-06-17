# octopaul forecast — 2026-06-17T03:35Z

`git 3ded74c92c` · data through **2026-06-16** · 20,000 simulations · seed 42

Model: Dixon-Coles (time-decayed, xi=0.0018, trained on martj42 >= 2015) score matrices for all matches; group stage settled with FIFA tiebreakers and official Annexe C third-place allocation; knockouts neutral-ground except when a venue-country host nation (per the fixed per-match schedule venues) is playing, in which case the host gets DC home advantage; 90-minute draws resolved by an Elo-expected-score Bernoulli coin (eloratings.net-style Elo through today).

## Tournament — top 12 by championship probability

| team | p_advance_r32 | p_qf | p_sf | p_final | p_champion |
|---|---|---|---|---|---|
| Argentina | 99.9% | 70.6% | 56.2% | 42.0% | 31.1% |
| Spain | 95.0% | 45.3% | 34.1% | 22.4% | 12.7% |
| France | 99.1% | 46.4% | 29.6% | 15.9% | 7.9% |
| England | 97.9% | 43.4% | 27.0% | 13.9% | 7.5% |
| Brazil | 97.3% | 37.1% | 21.1% | 9.8% | 4.8% |
| Portugal | 90.7% | 38.6% | 19.0% | 9.8% | 4.7% |
| Germany | 99.8% | 34.3% | 19.1% | 9.3% | 3.9% |
| Colombia | 89.8% | 35.7% | 17.6% | 9.0% | 3.9% |
| Morocco | 94.2% | 33.7% | 17.9% | 8.3% | 3.5% |
| Norway | 98.3% | 33.7% | 17.3% | 7.5% | 3.0% |
| Japan | 92.3% | 28.1% | 14.4% | 6.5% | 2.7% |
| Netherlands | 93.4% | 29.8% | 15.1% | 6.7% | 2.6% |

## Upcoming matches (next 72h)

| date | home | away | dc_p_home | dc_p_draw | dc_p_away | top_scorelines | p_over_2_5 |
|---|---|---|---|---|---|---|---|
| 2026-06-17 | England | Croatia | 49.7% | 30.8% | 19.6% | 1-0:16.0%|0-0:14.0%|1-1:13.4% | 33.5% |
| 2026-06-17 | Ghana | Panama | 38.4% | 29.9% | 31.7% | 1-1:14.1%|1-0:10.5%|0-0:10.3% | 42.7% |
| 2026-06-17 | Portugal | DR Congo | 57.0% | 29.7% | 13.3% | 1-0:19.6%|0-0:15.9%|2-0:14.1% | 29.6% |
| 2026-06-17 | Uzbekistan | Colombia | 9.2% | 22.9% | 67.8% | 0-1:16.9%|0-2:15.9%|0-0:10.5% | 41.1% |
| 2026-06-18 | Canada | Qatar | 77.6% | 16.1% | 6.3% | 2-0:15.0%|1-0:11.9%|3-0:11.9% | 56.5% |
| 2026-06-18 | Czech Republic | South Africa | 50.0% | 28.1% | 21.9% | 1-1:13.3%|1-0:12.3%|2-0:10.0% | 43.8% |
| 2026-06-18 | Mexico | South Korea | 52.8% | 27.6% | 19.6% | 1-0:13.1%|1-1:13.0%|2-0:10.9% | 42.9% |
| 2026-06-18 | Switzerland | Bosnia and Herzegovina | 66.1% | 22.2% | 11.7% | 2-0:13.5%|1-0:13.0%|1-1:10.5% | 49.3% |
| 2026-06-19 | Brazil | Haiti | 88.0% | 8.7% | 3.3% | 3-0:11.6%|2-0:10.2%|4-0:9.9% | 76.8% |
| 2026-06-19 | Scotland | Morocco | 16.2% | 33.1% | 50.7% | 0-1:19.9%|0-0:18.6%|1-1:12.5% | 25.3% |
| 2026-06-19 | Turkey | Paraguay | 39.6% | 29.6% | 30.8% | 1-1:14.0%|1-0:10.5%|0-0:10.0% | 43.4% |
| 2026-06-19 | United States | Australia | 31.6% | 28.5% | 39.9% | 1-1:13.6%|0-1:9.4%|0-0:8.7% | 47.5% |

## Track record

49 matches scored. Model mean Brier **0.6993** vs market **0.7291** (lower is better; both scored on identical fixtures, market de-vigged).

## Honest notes

Probabilities are Monte Carlo estimates (s.e. ~0.3pp at p=25%). Knockout
extra-time/penalties use an Elo-weighted coin pending the match engine.
Player-level information is NOT yet wired in (pending ablation evidence).
This file was committed to git before the listed kickoffs; the commit
timestamp is the audit trail.

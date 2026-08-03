# worldcup forecast: 2026-06-23T07:25Z

`git 5d4da38283` · data through **2026-06-22** · 20,000 simulations · seed 42

Model: Dixon-Coles (time-decayed, xi=0.0018, trained on martj42 >= 2015) score matrices for all matches; group stage settled with FIFA tiebreakers and official Annexe C third-place allocation; knockouts neutral-ground except when a venue-country host nation (per the fixed per-match schedule venues) is playing, in which case the host gets DC home advantage; 90-minute draws resolved by an Elo-expected-score Bernoulli coin (eloratings.net-style Elo through today).

## Tournament: top 12 by championship probability

| team | p_advance_r32 | p_qf | p_sf | p_final | p_champion |
|---|---|---|---|---|---|
| Argentina | 100.0% | 80.1% | 65.2% | 49.1% | 35.7% |
| Spain | 100.0% | 56.2% | 45.9% | 29.7% | 15.9% |
| France | 100.0% | 49.3% | 30.4% | 16.5% | 7.7% |
| England | 99.8% | 45.9% | 27.4% | 11.6% | 6.2% |
| Germany | 100.0% | 37.4% | 21.5% | 11.2% | 4.2% |
| Colombia | 98.9% | 45.2% | 18.5% | 9.2% | 4.0% |
| Brazil | 100.0% | 34.5% | 19.2% | 8.2% | 3.8% |
| Portugal | 87.5% | 34.2% | 16.3% | 7.9% | 3.2% |
| Morocco | 100.0% | 33.9% | 17.3% | 7.8% | 3.1% |
| Netherlands | 100.0% | 32.6% | 15.9% | 7.3% | 2.9% |
| Japan | 100.0% | 30.1% | 15.6% | 6.8% | 2.7% |
| Norway | 100.0% | 33.8% | 17.1% | 6.6% | 2.6% |

## Upcoming matches (next 72h)

| date | home | away | dc_p_home | dc_p_draw | dc_p_away | top_scorelines | p_over_2_5 |
|---|---|---|---|---|---|---|---|
| 2026-06-23 | Colombia | DR Congo | 54.2% | 30.5% | 15.3% | 1-0:18.6%|0-0:15.6%|2-0:13.1% | 30.2% |
| 2026-06-23 | England | Ghana | 73.8% | 19.6% | 6.6% | 2-0:17.2%|1-0:16.5%|3-0:11.5% | 44.6% |
| 2026-06-23 | Panama | Croatia | 11.1% | 19.2% | 69.7% | 0-2:11.7%|1-2:9.6%|0-1:9.6% | 59.9% |
| 2026-06-23 | Portugal | Uzbekistan | 67.4% | 22.5% | 10.2% | 1-0:15.1%|2-0:14.9%|1-1:10.2% | 44.7% |
| 2026-06-24 | Bosnia and Herzegovina | Qatar | 58.0% | 24.6% | 17.4% | 1-1:11.8%|1-0:11.2%|2-0:10.9% | 50.7% |
| 2026-06-24 | Canada | Switzerland | 32.7% | 29.6% | 37.7% | 1-1:14.1%|0-1:10.1%|0-0:9.9% | 43.8% |
| 2026-06-24 | Mexico | Czech Republic | 63.7% | 23.0% | 13.2% | 2-0:12.7%|1-0:12.6%|1-1:10.9% | 49.4% |
| 2026-06-24 | Morocco | Haiti | 76.5% | 18.7% | 4.8% | 2-0:19.2%|1-0:18.8%|3-0:12.7% | 41.1% |
| 2026-06-24 | Scotland | Brazil | 15.9% | 23.2% | 60.8% | 1-1:11.1%|0-2:11.0%|0-1:10.5% | 53.9% |
| 2026-06-24 | South Africa | South Korea | 20.2% | 30.1% | 49.7% | 0-1:15.1%|1-1:13.5%|0-0:12.9% | 35.8% |
| 2026-06-25 | Curaçao | Ivory Coast | 5.3% | 17.2% | 77.5% | 0-2:17.6%|0-1:15.6%|0-3:12.8% | 48.1% |
| 2026-06-25 | Ecuador | Germany | 26.2% | 34.9% | 38.9% | 0-0:17.7%|0-1:15.7%|1-1:14.3% | 26.8% |
| 2026-06-25 | Japan | Sweden | 66.0% | 20.4% | 13.6% | 2-0:10.6%|2-1:9.8%|1-1:9.6% | 60.8% |
| 2026-06-25 | Paraguay | Australia | 30.8% | 35.9% | 33.3% | 0-0:18.8%|0-1:14.6%|1-1:14.4% | 25.2% |
| 2026-06-25 | Tunisia | Netherlands | 6.6% | 15.3% | 78.1% | 0-2:13.3%|0-3:11.3%|0-1:9.9% | 61.9% |
| 2026-06-25 | United States | Turkey | 38.5% | 24.6% | 36.9% | 1-1:10.8%|2-1:8.4%|1-2:8.2% | 64.6% |

## Track record

95 matches scored. Model mean Brier **0.5728** vs market **0.5874** (lower is better; both scored on identical fixtures, market de-vigged).

## Honest notes

Probabilities are Monte Carlo estimates (s.e. ~0.3pp at p=25%). Knockout
extra-time/penalties use an Elo-weighted coin pending the match engine.
Player-level information is NOT yet wired in (pending ablation evidence).
This file was committed to git before the listed kickoffs; the commit
timestamp is the audit trail.

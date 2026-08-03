# worldcup forecast: 2026-06-30T09:01Z

`git 9b1e2fdcac` · data through **2026-06-29** · 20,000 simulations · seed 42

Model: Dixon-Coles (time-decayed, xi=0.0018, trained on martj42 >= 2015) score matrices for all matches; group stage settled with FIFA tiebreakers and official Annexe C third-place allocation; knockouts neutral-ground except when a venue-country host nation (per the fixed per-match schedule venues) is playing, in which case the host gets DC home advantage; 90-minute draws resolved by an Elo-expected-score Bernoulli coin (eloratings.net-style Elo through today).

## Tournament: top 12 by championship probability

| team | p_advance_r32 | p_qf | p_sf | p_final | p_champion |
|---|---|---|---|---|---|
| Argentina | 100.0% | 85.7% | 66.5% | 48.6% | 34.0% |
| Spain | 100.0% | 54.9% | 43.2% | 28.4% | 15.2% |
| France | 100.0% | 68.9% | 45.7% | 25.6% | 11.8% |
| Brazil | 100.0% | 71.6% | 42.6% | 17.9% | 9.4% |
| England | 100.0% | 46.6% | 25.9% | 10.8% | 5.7% |
| Morocco | 100.0% | 70.3% | 34.0% | 15.6% | 5.6% |
| Portugal | 100.0% | 31.4% | 21.8% | 11.6% | 4.8% |
| Colombia | 100.0% | 58.7% | 19.3% | 9.5% | 4.4% |
| Belgium | 100.0% | 45.7% | 16.4% | 7.2% | 2.2% |
| Ecuador | 100.0% | 23.3% | 9.7% | 3.0% | 1.2% |
| Mexico | 100.0% | 25.8% | 9.9% | 2.8% | 1.1% |
| Switzerland | 100.0% | 26.8% | 7.1% | 2.7% | 0.9% |

## Upcoming matches

| date | home | away | dc_p_home | dc_p_draw | dc_p_away | top_scorelines | p_over_2_5 |
|---|---|---|---|---|---|---|---|
| 2026-06-30 | France | Sweden | 72.9% | 16.0% | 11.1% | 2-1:8.7%|2-0:8.2%|3-1:8.2% | 74.2% |
| 2026-06-30 | Ivory Coast | Norway | 25.5% | 30.2% | 44.3% | 1-1:14.1%|0-1:12.5%|0-0:11.5% | 39.6% |
| 2026-06-30 | Mexico | Ecuador | 30.9% | 40.7% | 28.4% | 0-0:26.1%|1-0:16.8%|0-1:15.7% | 16.3% |
| 2026-07-01 | Belgium | Senegal | 45.7% | 27.4% | 26.9% | 1-1:13.1%|1-0:9.4%|2-1:9.3% | 50.4% |
| 2026-07-01 | England | DR Congo | 52.1% | 34.7% | 13.3% | 1-0:22.9%|0-0:22.2%|2-0:13.3% | 20.3% |
| 2026-07-01 | United States | Bosnia and Herzegovina | 61.2% | 21.6% | 17.2% | 1-1:10.0%|2-1:9.9%|2-0:9.1% | 62.8% |
| 2026-07-02 | Portugal | Croatia | 55.2% | 25.5% | 19.3% | 1-1:12.2%|1-0:10.8%|2-0:10.3% | 50.6% |
| 2026-07-02 | Spain | Austria | 59.3% | 25.2% | 15.5% | 1-0:12.9%|2-0:12.1%|1-1:11.9% | 46.4% |
| 2026-07-02 | Switzerland | Algeria | 44.5% | 27.2% | 28.3% | 1-1:13.0%|2-1:9.2%|1-0:8.9% | 51.8% |
| 2026-07-03 | Argentina | Cape Verde | 83.4% | 14.0% | 2.5% | 2-0:20.7%|1-0:17.7%|3-0:15.7% | 46.4% |
| 2026-07-03 | Australia | Egypt | 34.8% | 38.2% | 27.0% | 0-0:22.4%|1-0:16.8%|0-1:13.9% | 20.3% |
| 2026-07-03 | Colombia | Ghana | 70.7% | 20.8% | 8.5% | 2-0:15.6%|1-0:14.9%|3-0:10.3% | 46.6% |
| 2026-07-04 | Canada | Morocco | 19.0% | 37.4% | 43.6% | 0-0:23.2%|0-1:20.3%|1-1:12.6% | 19.3% |

## Track record

123 matches scored. Model mean Brier **0.5418** vs market **0.5539** (lower is better; both scored on identical fixtures, market de-vigged).

## Honest notes

Probabilities are Monte Carlo estimates (s.e. ~0.3pp at p=25%). Knockout
extra-time/penalties use an Elo-weighted coin pending the match engine.
Player-level information is NOT yet wired in (pending ablation evidence).
This file was committed to git before the listed kickoffs; the commit
timestamp is the audit trail.

# worldcup forecast · 2026-07-05T07:12Z

Data through **2026-07-04** · 20,000 simulations · commit `8257280335`

**Round of 16 · 14 teams remain**

## Tournament outlook

Top 12 by title probability.

| Team | Reach R16 | Reach QF | Reach SF | Final | Champion |
|:--|--:|--:|--:|--:|--:|
| 🇦🇷 Argentina | 100% | 88% | 63% | 44% | **26.7%** |
| 🇪🇸 Spain | 100% | 64% | 51% | 31% | **18.0%** |
| 🇫🇷 France | 100% | 100% | 62% | 34% | **17.7%** |
| 🇧🇷 Brazil | 100% | 66% | 38% | 16% | **7.5%** |
| 🇲🇦 Morocco | 100% | 100% | 38% | 17% | **7.1%** |
| 🏴󠁧󠁢󠁥󠁮󠁧󠁿 England | 100% | 55% | 30% | 13% | **5.8%** |
| 🇵🇹 Portugal | 100% | 36% | 24% | 11% | **5.0%** |
| 🇨🇴 Colombia | 100% | 59% | 22% | 11% | **4.6%** |
| 🇧🇪 Belgium | 100% | 69% | 21% | 7% | **2.4%** |
| 🇲🇽 Mexico | 100% | 45% | 18% | 6% | **2.1%** |
| 🇨🇭 Switzerland | 100% | 41% | 12% | 5% | **1.7%** |
| 🇳🇴 Norway | 100% | 34% | 14% | 4% | **1.2%** |

## Upcoming matches

Knockout ties cannot end in a draw. A level score after 90 minutes goes to extra time, then penalties. **Advance** is each side's chance of going through, with that tiebreak folded in, so the two sum to 100 percent. **Likeliest** is the single most probable regulation scoreline. Where a host nation plays at its own venue it takes the home side, otherwise the ground is neutral.

| Date | Home | Away | Home advance | Away advance | Likeliest |
|:--|:--|:--|--:|--:|:-:|
| 2026-07-05 | 🇧🇷 Brazil | 🇳🇴 Norway | 70% | 30% | 1-1 |
| 2026-07-05 | 🇲🇽 Mexico | 🏴󠁧󠁢󠁥󠁮󠁧󠁿 England | 46% | 54% | 0-0 |
| 2026-07-06 | 🇦🇷 Argentina | 🇪🇬 Egypt | 92% | 8% | 1-0 |
| 2026-07-06 | 🇵🇹 Portugal | 🇪🇸 Spain | 33% | 67% | 1-1 |
| 2026-07-06 | 🇨🇭 Switzerland | 🇨🇴 Colombia | 40% | 60% | 1-1 |
| 2026-07-06 | 🇺🇸 United States | 🇧🇪 Belgium | 27% | 73% | 1-1 |
| 2026-07-09 | 🇫🇷 France | 🇲🇦 Morocco | 63% | 37% | 0-0 |

## Track record

154 matches scored. Model Brier **0.5008**, market **0.5539** (lower is better, both on the same fixtures with the market de-vigged). The model is ahead of the market.

## How to read this

- Numbers are Monte Carlo estimates, so expect a point or two of wobble around 25 percent.
- Method: time-decayed Dixon-Coles goal model, Elo-seeded, simulated through the bracket with the official FIFA tiebreakers. Altitude is the one contextual adjustment. Results already played are pinned, so eliminated teams sit at zero.
- Player availability (injuries, suspensions) is not in the model yet.
- Committed to git before kickoff. The commit time is the audit trail.

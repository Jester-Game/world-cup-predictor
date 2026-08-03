# worldcup forecast · 2026-07-06T04:50Z

Data through **2026-07-05** · 20,000 simulations · commit `049e52856e`

**Round of 16 · 12 teams remain**

## Tournament outlook

Top 12 by title probability.

| Team | Reach R16 | Reach QF | Reach SF | Final | Champion |
|:--|--:|--:|--:|--:|--:|
| 🇦🇷 Argentina | 100% | 88% | 63% | 43% | **26.2%** |
| 🇫🇷 France | 100% | 100% | 61% | 34% | **18.1%** |
| 🇪🇸 Spain | 100% | 65% | 51% | 31% | **18.0%** |
| 🏴󠁧󠁢󠁥󠁮󠁧󠁿 England | 100% | 100% | 62% | 27% | **12.4%** |
| 🇲🇦 Morocco | 100% | 100% | 39% | 17% | **7.4%** |
| 🇵🇹 Portugal | 100% | 35% | 24% | 11% | **4.9%** |
| 🇨🇴 Colombia | 100% | 59% | 22% | 11% | **4.6%** |
| 🇳🇴 Norway | 100% | 100% | 38% | 13% | **4.3%** |
| 🇧🇪 Belgium | 100% | 69% | 21% | 7% | **2.3%** |
| 🇨🇭 Switzerland | 100% | 41% | 12% | 5% | **1.6%** |
| 🇺🇸 United States | 100% | 31% | 5% | 1% | **0.2%** |
| 🇪🇬 Egypt | 100% | 12% | 3% | 1% | **0.1%** |

## Upcoming matches

Knockout ties cannot end in a draw. A level score after 90 minutes goes to extra time, then penalties. **Advance** is each side's chance of going through, with that tiebreak folded in, so the two sum to 100 percent. **Likeliest** is the single most probable regulation scoreline. Where a host nation plays at its own venue it takes the home side, otherwise the ground is neutral.

| Date | Home | Away | Home advance | Away advance | Likeliest |
|:--|:--|:--|--:|--:|:-:|
| 2026-07-06 | 🇦🇷 Argentina | 🇪🇬 Egypt | 92% | 8% | 1-0 |
| 2026-07-06 | 🇵🇹 Portugal | 🇪🇸 Spain | 33% | 67% | 1-1 |
| 2026-07-06 | 🇨🇭 Switzerland | 🇨🇴 Colombia | 40% | 60% | 1-1 |
| 2026-07-06 | 🇺🇸 United States | 🇧🇪 Belgium | 27% | 73% | 1-1 |
| 2026-07-09 | 🇫🇷 France | 🇲🇦 Morocco | 63% | 37% | 0-0 |
| 2026-07-11 | 🏴󠁧󠁢󠁥󠁮󠁧󠁿 England | 🇳🇴 Norway | 64% | 36% | 1-1 |

## Track record

157 matches scored. Model Brier **0.5070**, market **0.5607** (lower is better, both on the same fixtures with the market de-vigged). The model is ahead of the market.

## How to read this

- Numbers are Monte Carlo estimates, so expect a point or two of wobble around 25 percent.
- Method: time-decayed Dixon-Coles goal model, Elo-seeded, simulated through the bracket with the official FIFA tiebreakers. Altitude is the one contextual adjustment. Results already played are pinned, so eliminated teams sit at zero.
- Player availability (injuries, suspensions) is not in the model yet.
- Committed to git before kickoff. The commit time is the audit trail.

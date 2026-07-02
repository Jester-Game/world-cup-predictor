# octopaul forecast · 2026-07-02T06:50Z

Data through **2026-07-01** · 20,000 simulations · commit `fd2a9ecb66`

**Round of 32 · 22 teams remain**

## Tournament outlook

Top 12 by title probability.

| Team | Reach R16 | Reach QF | Reach SF | Final | Champion |
|:--|--:|--:|--:|--:|--:|
| 🇦🇷 Argentina | 97% | 86% | 67% | 49% | **33.3%** |
| 🇫🇷 France | 100% | 80% | 56% | 32% | **15.4%** |
| 🇪🇸 Spain | 81% | 55% | 42% | 26% | **13.9%** |
| 🇧🇷 Brazil | 100% | 67% | 38% | 16% | **8.0%** |
| 🏴󠁧󠁢󠁥󠁮󠁧󠁿 England | 100% | 54% | 29% | 12% | **6.2%** |
| 🇲🇦 Morocco | 100% | 70% | 29% | 13% | **4.9%** |
| 🇨🇴 Colombia | 90% | 58% | 20% | 10% | **4.8%** |
| 🇵🇹 Portugal | 71% | 32% | 21% | 10% | **4.2%** |
| 🇧🇪 Belgium | 100% | 69% | 25% | 10% | **3.2%** |
| 🇲🇽 Mexico | 100% | 46% | 19% | 5% | **2.0%** |
| 🇳🇴 Norway | 100% | 33% | 14% | 4% | **1.4%** |
| 🇨🇭 Switzerland | 62% | 27% | 7% | 2% | **0.9%** |

## Upcoming matches

Knockout ties cannot end in a draw. A level score after 90 minutes goes to extra time, then penalties. **Advance** is each side's chance of going through, with that tiebreak folded in, so the two sum to 100 percent. **Likeliest** is the single most probable regulation scoreline. Where a host nation plays at its own venue it takes the home side, otherwise the ground is neutral.

| Date | Home | Away | Home advance | Away advance | Likeliest |
|:--|:--|:--|--:|--:|:-:|
| 2026-07-02 | 🇵🇹 Portugal | 🇭🇷 Croatia | 71% | 29% | 1-1 |
| 2026-07-02 | 🇪🇸 Spain | 🇦🇹 Austria | 81% | 19% | 1-0 |
| 2026-07-02 | 🇨🇭 Switzerland | 🇩🇿 Algeria | 62% | 38% | 1-1 |
| 2026-07-03 | 🇦🇷 Argentina | 🇨🇻 Cape Verde | 97% | 3% | 2-0 |
| 2026-07-03 | 🇦🇺 Australia | 🇪🇬 Egypt | 57% | 43% | 0-0 |
| 2026-07-03 | 🇨🇴 Colombia | 🇬🇭 Ghana | 90% | 10% | 2-0 |
| 2026-07-04 | 🇨🇦 Canada | 🇲🇦 Morocco | 30% | 70% | 0-0 |
| 2026-07-04 | 🇵🇾 Paraguay | 🇫🇷 France | 19% | 81% | 0-1 |
| 2026-07-05 | 🇧🇷 Brazil | 🇳🇴 Norway | 67% | 33% | 1-1 |

## Track record

132 matches scored. Model Brier **0.5305**, market **0.5539** (lower is better, both on the same fixtures with the market de-vigged). The model is ahead of the market.

## How to read this

- Numbers are Monte Carlo estimates, so expect a point or two of wobble around 25 percent.
- Method: time-decayed Dixon-Coles goal model, Elo-seeded, simulated through the bracket with the official FIFA tiebreakers. Altitude is the one contextual adjustment. Results already played are pinned, so eliminated teams sit at zero.
- Player availability (injuries, suspensions) is not in the model yet.
- Committed to git before kickoff. The commit time is the audit trail.

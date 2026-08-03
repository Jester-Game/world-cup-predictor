# worldcup forecast · 2026-07-01T03:21Z

Data through **2026-06-30** · 20,000 simulations · commit `b8b098544a`

**Round of 32 · 26 teams remain**

## Tournament outlook

Top 12 by title probability.

| Team | Reach R16 | Reach QF | Reach SF | Final | Champion |
|:--|--:|--:|--:|--:|--:|
| 🇦🇷 Argentina | 97% | 86% | 66% | 48% | **33.1%** |
| 🇫🇷 France | 100% | 81% | 56% | 32% | **15.5%** |
| 🇪🇸 Spain | 81% | 55% | 44% | 28% | **14.5%** |
| 🇧🇷 Brazil | 100% | 67% | 40% | 17% | **8.8%** |
| 🏴󠁧󠁢󠁥󠁮󠁧󠁿 England | 81% | 47% | 26% | 11% | **5.3%** |
| 🇲🇦 Morocco | 100% | 70% | 30% | 14% | **5.0%** |
| 🇨🇴 Colombia | 90% | 59% | 20% | 10% | **4.8%** |
| 🇵🇹 Portugal | 70% | 30% | 21% | 11% | **4.4%** |
| 🇧🇪 Belgium | 62% | 45% | 16% | 7% | **2.0%** |
| 🇳🇴 Norway | 100% | 33% | 15% | 4% | **1.4%** |
| 🇪🇨 Ecuador | 48% | 23% | 9% | 3% | **1.1%** |
| 🇨🇭 Switzerland | 62% | 26% | 7% | 3% | **0.9%** |

## Upcoming matches

Knockout ties cannot end in a draw. A level score after 90 minutes goes to extra time, then penalties. **Advance** is each side's chance of going through, with that tiebreak folded in, so the two sum to 100 percent. **Likeliest** is the single most probable regulation scoreline. Where a host nation plays at its own venue it takes the home side, otherwise the ground is neutral.

| Date | Home | Away | Home advance | Away advance | Likeliest |
|:--|:--|:--|--:|--:|:-:|
| 2026-07-01 | 🇧🇪 Belgium | 🇸🇳 Senegal | 62% | 38% | 1-1 |
| 2026-07-01 | 🏴󠁧󠁢󠁥󠁮󠁧󠁿 England | 🇨🇩 DR Congo | 81% | 19% | 1-0 |
| 2026-07-01 | 🇺🇸 United States | 🇧🇦 Bosnia and Herzegovina | 77% | 23% | 1-1 |
| 2026-07-02 | 🇵🇹 Portugal | 🇭🇷 Croatia | 71% | 29% | 1-1 |
| 2026-07-02 | 🇪🇸 Spain | 🇦🇹 Austria | 81% | 19% | 1-0 |
| 2026-07-02 | 🇨🇭 Switzerland | 🇩🇿 Algeria | 62% | 38% | 1-1 |
| 2026-07-03 | 🇦🇷 Argentina | 🇨🇻 Cape Verde | 97% | 3% | 2-0 |
| 2026-07-03 | 🇦🇺 Australia | 🇪🇬 Egypt | 57% | 43% | 0-0 |
| 2026-07-03 | 🇨🇴 Colombia | 🇬🇭 Ghana | 90% | 10% | 2-0 |
| 2026-07-04 | 🇨🇦 Canada | 🇲🇦 Morocco | 30% | 70% | 0-0 |

## Track record

125 matches scored. Model Brier **0.5378**, market **0.5539** (lower is better, both on the same fixtures with the market de-vigged). The model is ahead of the market.

## How to read this

- Numbers are Monte Carlo estimates, so expect a point or two of wobble around 25 percent.
- Method: time-decayed Dixon-Coles goal model, Elo-seeded, simulated through the bracket with the official FIFA tiebreakers. Altitude is the one contextual adjustment. Results already played are pinned, so eliminated teams sit at zero.
- Player availability (injuries, suspensions) is not in the model yet.
- Committed to git before kickoff. The commit time is the audit trail.

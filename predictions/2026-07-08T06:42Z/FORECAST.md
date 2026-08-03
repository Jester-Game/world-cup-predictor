# worldcup forecast · 2026-07-08T06:42Z

Data through **2026-07-07** · 20,000 simulations · commit `0d9592cb7b`

**Quarter-finals · 8 teams remain**

## Tournament outlook

Top 12 by title probability.

| Team | Reach R16 | Reach QF | Reach SF | Final | Champion |
|:--|--:|--:|--:|--:|--:|
| 🇪🇸 Spain | 100% | 100% | 74% | 46% | **28.5%** |
| 🇦🇷 Argentina | 100% | 100% | 73% | 48% | **26.5%** |
| 🇫🇷 France | 100% | 100% | 62% | 30% | **16.1%** |
| 🏴󠁧󠁢󠁥󠁮󠁧󠁿 England | 100% | 100% | 62% | 27% | **11.6%** |
| 🇲🇦 Morocco | 100% | 100% | 38% | 14% | **5.9%** |
| 🇧🇪 Belgium | 100% | 100% | 26% | 10% | **3.9%** |
| 🇳🇴 Norway | 100% | 100% | 38% | 13% | **3.8%** |
| 🇨🇭 Switzerland | 100% | 100% | 27% | 12% | **3.7%** |
| 🇩🇿 Algeria | 0% | 0% | 0% | 0% | **0.0%** |
| 🇦🇺 Australia | 0% | 0% | 0% | 0% | **0.0%** |
| 🇦🇹 Austria | 0% | 0% | 0% | 0% | **0.0%** |
| 🇧🇦 Bosnia and Herzegovina | 0% | 0% | 0% | 0% | **0.0%** |

## Upcoming matches

Knockout ties cannot end in a draw. A level score after 90 minutes goes to extra time, then penalties. **Advance** is each side's chance of going through, with that tiebreak folded in, so the two sum to 100 percent. **Likeliest** is the single most probable regulation scoreline. Where a host nation plays at its own venue it takes the home side, otherwise the ground is neutral.

| Date | Home | Away | Home advance | Away advance | Likeliest |
|:--|:--|:--|--:|--:|:-:|
| 2026-07-09 | 🇫🇷 France | 🇲🇦 Morocco | 63% | 37% | 0-0 |
| 2026-07-10 | 🇪🇸 Spain | 🇧🇪 Belgium | 78% | 22% | 1-1 |
| 2026-07-11 | 🇦🇷 Argentina | 🇨🇭 Switzerland | 77% | 23% | 1-0 |
| 2026-07-11 | 🇳🇴 Norway | 🏴󠁧󠁢󠁥󠁮󠁧󠁿 England | 36% | 64% | 1-1 |

## Track record

165 matches scored. Model Brier **0.5016**, market **0.5552** (lower is better, both on the same fixtures with the market de-vigged). The model is ahead of the market.

## How to read this

- Numbers are Monte Carlo estimates, so expect a point or two of wobble around 25 percent.
- Method: time-decayed Dixon-Coles goal model, Elo-seeded, simulated through the bracket with the official FIFA tiebreakers. Altitude is the one contextual adjustment. Results already played are pinned, so eliminated teams sit at zero.
- Player availability (injuries, suspensions) is not in the model yet.
- Committed to git before kickoff. The commit time is the audit trail.

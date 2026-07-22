# Retrospective: the matches we never forecast

Twelve matches fell on days when nothing was committed before kickoff, so
they were never scored and never will be. For completeness, this file shows
what the model specification would have said for each one, fit only on data
available before that match (Elo and Dixon-Coles through the previous day,
same settings as the live runs).

**These numbers were computed after the results were known.** They are
labeled post-hoc, they sit outside `predictions/`, and they are excluded
from every headline figure. The provable record is the git-timestamped
forecasts and `scores_ledger.csv`, nothing else.

| Date | Match | Chances | Result | Read |
|:--|:--|--:|:-:|:--|
| 2026-06-22 | 🇫🇷 France v 🇮🇶 Iraq | 78% / 16% / 5% | 3-0 | Would have leaned France at 78%. Right, Brier 0.08. |
| 2026-06-22 | 🇳🇴 Norway v 🇸🇳 Senegal | 49% / 27% / 24% | 3-2 | Would have leaned Norway at 49%. Right, Brier 0.39. |
| 2026-06-22 | 🇦🇷 Argentina v 🇦🇹 Austria | 57% / 31% / 12% | 2-0 | Would have leaned Argentina at 57%. Right, Brier 0.29. |
| 2026-06-22 | 🇯🇴 Jordan v 🇩🇿 Algeria | 13% / 20% / 67% | 1-2 | Would have leaned Algeria at 67%. Right, Brier 0.17. |
| 2026-06-28 | 🇿🇦 South Africa v 🇨🇦 Canada | 27% / 73% to advance | 0-1 | Would have had Canada at 73%; Canada went through. Right side, Brier 0.38. |
| 2026-06-29 | 🇧🇷 Brazil v 🇯🇵 Japan | 58% / 42% to advance | 2-1 | Would have had Brazil at 58%; Brazil went through. Right side, Brier 0.57. |
| 2026-06-29 | 🇩🇪 Germany v 🇵🇾 Paraguay | 72% / 28% to advance | 1-1 | Would have had Germany at 72%; level after 90, Paraguay took the shootout. Wrong side, Brier 0.89. |
| 2026-06-29 | 🇳🇱 Netherlands v 🇲🇦 Morocco | 50% / 50% to advance | 1-1 | Would have had Morocco at 50%; level after 90, Morocco took the shootout. Right side, Brier 0.67. |
| 2026-07-14 | 🇫🇷 France v 🇪🇸 Spain | 43% / 57% to advance | 0-2 | Would have had Spain at 57%; Spain went through. Right side, Brier 0.54. |
| 2026-07-15 | 🏴󠁧󠁢󠁥󠁮󠁧󠁿 England v 🇦🇷 Argentina | 38% / 62% to advance | 1-2 | Would have had Argentina at 62%; Argentina went through. Right side, Brier 0.51. |
| 2026-07-18 | 🇫🇷 France v 🏴󠁧󠁢󠁥󠁮󠁧󠁿 England | 57% / 43% to advance | 4-6 | Would have had France at 57%; England went through. Wrong side, Brier 0.75. |
| 2026-07-19 | 🇪🇸 Spain v 🇦🇷 Argentina | 55% / 45% to advance | 1-0 | Would have had Spain at 55%; Spain went through. Right side, Brier 0.59. |

The specification would have taken the right side in 10 of 12,
mean Brier 0.4844. Treat that as color, not evidence: hindsight-run
numbers cannot be distinguished from a model quietly tuned on the answers,
which is exactly why the ledger only accepts pre-kickoff commits.

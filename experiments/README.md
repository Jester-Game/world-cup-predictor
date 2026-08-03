# Experiments

Eight ideas were tested against the model. One survived. The other seven are
here, working, with the evidence that killed them, because a rejected idea you
can re-run is worth more than a sentence claiming it failed.

Read this before assuming any of them is useless. "Did not help here" is not
"cannot work". Several failed for reasons you might be able to fix: too little
data, coverage skewed to Europe, a proxy standing in for something we could not
measure. Those are openings, not verdicts.

## How an idea gets judged

Every experiment runs through the same harness, `worldcup.eval.ablation`:

1. Pick a held-out tournament the model has never seen.
2. Fit on matches up to the day before it starts, and nothing after. A leakage
   assert re-checks this after filtering, because it is the mistake that makes
   a bad model look brilliant.
3. Score both the baseline and the baseline-plus-idea on the same matches.
4. Compare per match, paired, and report the mean difference with its standard
   error.

An idea has to beat Dixon-Coles out of sample. Beating it in-sample proves only
that you added parameters.

Two habits worth stealing. **Placebo controls**: feed the feature random values
and confirm the "improvement" disappears, otherwise you measured noise. **Report
the standard error**: a gain of 0.01 with an error of 0.02 is not a gain, and
saying so out loud is the difference between research and marketing.

## What is here

| Script | Idea | Needs | Result |
|---|---|---|---|
| `ablate_value.py` | Squad market value as team strength | transfermarkt | No gain |
| `ablate_situational.py` | Value split by attack/midfield/defence, dead rubbers, fatigue, travel and rest | transfermarkt | No gain on any |
| `analyze_venue_effects.py` | Altitude and heat | core | **Altitude kept**, heat rejected |
| `ablate_engine.py` | Minute-by-minute match simulator | statsbomb | Matched the baseline, never beat it |
| `ablate_xg.py` | Rate teams on chance quality, not goals | statsbomb | Better on every estimate, too few matches to confirm |
| `ablate_calibration.py` | Temperature scaling and shrinkage | core | No gain, model already calibrated |

Install what a script needs with `worldcup setup statsbomb` or
`worldcup setup transfermarkt`. Anything marked core already works.

## The one that worked

**Altitude.** Thin air at high venues measurably hurts the side that climbed to
get there. It survived a leak-free test on the full match history, recovered the
known home-field effect at La Paz and Quito without being told about them, and
is the only contextual adjustment wired into the live model. It applies above
1,000 metres and only to the climbing side.

Worth noticing why this one won: it is a physical mechanism with a direction
predicted in advance. We did not go looking for whatever correlated.

## The near miss

**Expected goals.** Rating teams on the quality of chances they create beat
plain goal counts on *every* out-of-sample estimate we ran. It never cleared
significance, because the event data only covers 128 matches. The literature
agrees xG carries more signal than goals. This is the idea most likely to work
if someone finds a bigger source of event data, and the most interesting thing
in this folder to pick up.

## The instructive failure

**The match engine** in `ablate_engine.py` simulates a match minute by minute
instead of drawing a final score. It is more detailed, more realistic-sounding,
and no better.

Symbolic algebra explains why: a constant-rate minute-by-minute simulation is
mathematically *identical* to the Poisson model it was meant to improve on. Same
distribution, more code, more compute. To actually beat the baseline it needed
either overdispersion or genuine state-dependence, and when overdispersion was
added it scored slightly worse.

There is also a killed hypothesis in here. The engine was supposed to model
teams "parking the bus" once ahead. Checking the real data, teams that are
leading score *faster* per minute, not slower. The intuition confused
per-shot quality with per-minute rate, and the data said no.

If you only run one thing here, run this one. Sophistication is not accuracy.

## Adding your own

The harness does not care what your idea is, only that it produces a
probability. Copy the shape of `ablate_value.py`: build the feature, fit
baseline and baseline-plus-feature on identical training data, score both on the
same held-out matches, report the paired difference and its standard error.

Then be willing to publish the null. Seven of these are nulls, and the project
is more trustworthy for saying so.

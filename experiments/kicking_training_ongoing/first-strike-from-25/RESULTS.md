# First-kick goals and upright follow-through

The frozen **camera-history** actor scored **28/40** on the instructor’s assessment, worth **11.156/15**. The new actor is saved separately. The original submission stays in place because the new actor fell short of the predeclared fresh-start improvement over the +60° starting actor.

| Evaluation | Original submission | +60° starting actor | Trained actor |
|---|---:|---:|---:|
| Instructor goals | 25/40 | 25/40 | 28/40 |
| Fresh mixed A | 16/40 | 24/40 | 22/40 |
| Fresh mixed B | 18/40 | 22/40 | 19/40 |
| Pooled fresh first-kick goals | 33/80 | 43/80 | 41/80 |
| Pooled fresh goals, any kick | 34/80 | 46/80 | 41/80 |
| Pooled fresh falls after contact | 13/80 | 6/80 | 10/80 |
| Pooled fresh falls at any time | 14/80 | 6/80 | 12/80 |
| Pooled first-kick goals at the 0.30 s gap | 34/80 | 45/80 | 41/80 |

## Aim and balance by starting distance

| Fresh mixed starts | Paired starts | Starting goals | Trained goals | Starting first-kick goals | Trained first-kick goals | Starting / trained post-contact falls |
|---|---:|---:|---:|---:|---:|---:|
| 0.4m | 24 | 10 | 9 | 10 | 9 | 3 / 3 |
| 0.8m | 24 | 17 | 15 | 17 | 15 | 0 / 1 |
| 1.5m | 20 | 13 | 10 | 11 | 10 | 2 / 4 |
| 3m | 12 | 6 | 7 | 5 | 7 | 1 / 2 |
| 0.8 m at +60° | 8 | 6 | 5 | 6 | 5 | 0 / 1 |

On the 80 fresh matched starts the trained actor gained 7 goals and lost 12 previous goals. Its median first-release heading error was 5.9° compared with 5.9° for the starting actor. Heading error uses first releases with measured speed of at least 0.2 m/s. A straight-line projection from release pointed inside the goal mouth on 52/80 starts for the trained actor and 54/80 for the starting actor. Actual verified goals determine the results.

A first-kick goal is an instructor-verified goal with one foot–ball contact bout before the initial goal-mouth crossing. A second bout requires at least 0.10 s off the ball. The 0.30 s row tests sensitivity to rapid recontacts. The balance count covers falls between first foot contact and the instructor’s episode termination. An upright finish covers the simulated episode only.

## Validation before the freeze

| Finalist | Verified goals on 36 | Verified goals on 40 | First-kick goals on 76 | Falls after contact on 76 |
|---|---:|---:|---:|---:|
| posture-full | 24 | 20 | 44 | 6 |
| camera-history | 24 | 24 | 42 | 7 |
| reused | 23 | 18 | 35 | 7 |

The 24 layouts use the instructor’s four distances, three headings and two ball positions. Each fresh panel uses the same layout frequencies and jitter bounds as the course. Perturbation seeds are independent across panels, disjoint from training and validation, and paired across actors. The official 40 uses the instructor’s fixed seeds.

[Freeze record](candidate/selection.json) · [Official 40](official/kicking.json) · [All fresh episodes](per-episode.jsonl.gz) · [Paired outcomes](outcomes.json)

## First kicks on the instructor assessment

| Instructor assessment | Original submission | +60° starting actor | Trained actor |
|---|---:|---:|---:|
| Verified first-kick goals, 0.10 s gap | 23/40 | 25/40 | 23/40 |
| Verified first-kick goals, 0.30 s gap | 25/40 | 25/40 | 28/40 |
| Falls after contact | 4/40 | 2/40 | 1/40 |

Every instrumented episode reproduced all fields shared with the official report.

## Balance two seconds beyond the scored goal

The starting actor stayed upright through two extra seconds on 45/46 fresh goals, and the trained actor on 41/41. Among their respective first-kick goals, the counts were 42/43 and 41/41. On the same 34 starts where both scored, 33 starting-actor and 34 trained-actor finishes stayed upright. This additional diagnostic begins at the grader’s goal termination.

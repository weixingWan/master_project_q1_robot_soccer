# Continuing the 25-goal kicking Actor

The frozen challenger **causal-recovery** scored **25/40** on the instructor’s assessment, worth **10.219/15**. The original 25/40 Actor remains the submission choice under the recorded promotion rule.

| Paired starts | Original goals | Trained goals | Original falls | Trained falls | Gained / lost goals |
|---|---:|---:|---:|---:|---:|
| Instructor assessment | 25/40 | 25/40 | 4 | 4 | 7 / 7 |
| Fresh course-frequency starts | 24/40 | 23/40 | 6 | 8 | 7 / 8 |
| Fresh 0.8 m starts | 6/24 | 13/24 | 2 | 1 | 8 / 1 |

## Finding the ball and staying upright

| Starts at 0.8 m and +60° | Sustained sight by 2 s | Foot contact | Verified goals | Falls |
|---|---:|---:|---:|---:|
| Original, two disjoint fresh draws | 0/12 | 2/12 | 0/12 | 4 |
| Trained, two disjoint fresh draws | 12/12 | 12/12 | 6/12 | 0 |

Sustained sighting requires three independent camera deliveries within a five-delivery window. Both actors received the same perturbations on each paired start. The 24-start focused draw gives equal weight to the three headings at 0.8 m. The 40-start mixed draw follows the instructor’s layout frequencies. Both use up to 5 cm position jitter and 5° yaw jitter.

## Recovery after contact

| Fresh panel | Post-contact falls, original → trained | Weak opening strikes, original → trained | Goals following any eligible later contact, original → trained | Goals following a distinct second strike, original → trained |
|---|---:|---:|---:|---:|
| 40 course-frequency | 3 → 7 | 4 → 9 | 2 → 1 | 0 → 0 |
| 24 close | 1 → 1 | 5 → 0 | 1 → 0 | 0 → 0 |

| Starts where both actors touched the ball | Paired episodes | Median peak tilt before impact, original → trained | Median within-start tilt change |
|---|---:|---:|---:|
| 40 course-frequency | 32 | 29.5° → 25.9° | -2.9° |
| 24 close | 18 | 30.8° → 27.8° | -2.4° |

Tilt uses the maximum body inclination during the last 0.30 s before first foot contact, computed from the student’s gravity measurement. Comparing only paired touches controls for the new contacts created by improved search.


An eligible later contact comes after a gap of 0.30 s and happens before the ball enters the goal. A distinct second strike additionally requires 0.50 s without contact, 0.10 m of separation and a 0.20 m/s change in ball velocity on recontact. A weak opening strike has horizontal release speed below 1 m/s.

## What was trained

- Replayed all 68 original pre-impact states exactly, including first-touch time, final outcome, step count and goalward ball travel. Short alternative motor commands turned 7 falls and 10 outs into verified goals. All 17 corrected runs were recollected from the original perturbed reset through the final goal and checked with the instructor’s trajectory validator. The student uses ordinary delayed observations and proprioception.
- Trained the search controller from causal camera and body histories. The launch-and-search candidate transfers this controller into the earlier range-sensitive launch policy descended from the protected Actor. The first-layer camera features and learned search actions use the course sensors. The 18/36 versus 13/36 common validation result includes 5/8 versus 0/8 close-right goals.
- Trained balance and second-strike corrections from matched native interventions, complete scoring trajectories and physically distinct reapproaches. Some trained components improved a narrow panel and regressed on another. The qualification table includes those results.

The [first-strike analysis](FIRST_STRIKE.md) quantifies first-release direction and the number of misses that still offered a playable ball.

## Selection and reproducibility

| Actor | Common validation, goals / 36 | Confirmation, goals / 40 | Close-right goals on common | Post-contact falls on common |
|---|---:|---:|---:|---:|
| causal-recovery | 18 | 25 | 4/8 | 5 |
| launch-search | 18 | 24 | 5/8 | 4 |
| settling | 15 | 21 | 0/8 | 2 |
| gaze | 14 | — | 2/8 | 8 |
| retry | 14 | — | 0/8 | 6 |
| frozen | 13 | 21 | 0/8 | 5 |
| graded-recovery | 13 | — | 2/8 | 7 |
| ranged | 9 | — | 3/8 | 7 |

Parent SHA-256 is `c3fde793f7b8dc39f4c9a48e3bcd90e7452784c58195bf46bfd0bebcb973977c`. Frozen challenger SHA-256 is `b9736b637fc232cb95c7b428d1f5022c1dd11c36f7f1bcb22fbff6a09b6acd79`. The two held-out candidate panels and the instructor assessment started after the selection record was written. The course uses revision `a16664cc2ff785dac42943b9ce3b55958f51cd3d`. The robot, ball dynamics, cameras, fall rules and instructor verification are the same throughout.

The single-file [trained Actor](candidate/actor.pt) loads in the standard student playback. [Freeze record](candidate/selection.json) · [Official grader report](official/kicking.json) · [Matched results](outcomes.json) · [Per-episode records](per-episode.jsonl.gz) · [Evaluation protocol](protocol.md) · [Complete training goal index](continuation/whole-goals/manifest.json).

# Kicking study with a target of 40 verified goals and 15 points

**The frozen Actor scored 25 verified goals in the instructor’s 40 episodes and earned 10.40625/15.** The teacher scored 8/40 and earned 3.46875/15. The previous best scored 9/40 and earned 3.84375/15. Compared on identical seeds, the new Actor recovered 20 misses from the previous best and lost four of its goals. It made 36 effective kicks and fell four times. Six episodes ended out of bounds and five reached the time limit. [Checkpoint](course-submission/actor.pt) · [Official JSON](course-submission/kicking.json) · [Official CSV](course-submission/kicking.csv)

| Cohort | Teacher goals | Frozen Actor goals | Teacher score | Frozen Actor score |
|---|---:|---:|---:|---:|
| Instructor’s 40 assessment episodes | 8/40 | **25/40** | 3.46875 | **10.40625** |
| New 40 starts, same instructor episode code and layout frequencies | 8/40 | **18/40** | 3.5 | **8.3125** |

On the additional 40 starts the Actor made 35 foot contacts, produced 34 effective kicks and fell seven times. The teacher made 15 contacts, produced 10 effective kicks and fell 12 times. The 25/40 result is the actual course score. The second draw shows how much scoring can vary across perturbations. The official score distribution by starting distance was 10/12 at 0.4 m, 3/12 at 0.8 m, 7/10 at 1.5 m and 5/6 at 3 m. The checkpoint and both reports use the same SHA-256, `c3fde793f7b8dc39f4c9a48e3bcd90e7452784c58195bf46bfd0bebcb973977c`. [Private paired results](experiment-register.json)

The extra 40 recovered 13 of the teacher’s misses and lost three of its goals. At 0.8 m the Actor again scored 3/12. This weakness repeated on both draws.

![Teacher failures by distance and matched frozen Actor comparison](kicking-results.png)

The short film shows two complete official episodes at normal speed. Episode 17 starts at 1.5 m with a +60° heading and scores. Episode 7 starts at 0.8 m with a −60° heading and sends the ball out. Both replays matched the original grader for the initial pose, perturbation, first-touch time, terminal event and physics step count. [Playable goal and miss](course-submission/goal-and-miss.mp4) · [Replay metadata](course-submission/goal-and-miss.json)

To reproduce the public assessment, run the following from the prepared instructor repository at the recorded revision, with `ACTOR_PATH` set to the supplied checkpoint.

```bash
python -m course_evaluation --task kicking --checkpoint "$ACTOR_PATH" --episodes 40 --output logs/frozen-kicking/kicking.json
```

The course score awards 10 points for the fraction of verified goals and 5 for mean episode progress. A goal earns full progress. A kick with at least 20 cm of post-contact progress earns three quarters, and a foot contact earns half. Achieving 15/15 requires all 40 verified goals. The course uses up to 5 cm of position jitter and 5 degrees of yaw jitter. All policy development here uses different seeds.

## Where the teacher fails

We reconstructed 96 whole teacher episodes, four from each of the 24 layouts. Every episode eventually produced a camera sighting. Thirty-three of 38 falls occurred in the first two seconds. Twenty-one kicks were effective and 16 were upright goals. The distance breakdown points to three distinct control problems.

| Start distance | Starts | Saw ball in first second | Falls | Foot contacts | Effective kicks | Upright goals |
|---|---:|---:|---:|---:|---:|---:|
| 0.4 m | 24 | 18 | 1 | 13 | 10 | 9 |
| 0.8 m | 24 | 18 | 9 | 15 | 5 | 1 |
| 1.5 m | 24 | 24 | 11 | 0 | 0 | 0 |
| 3.0 m | 24 | 24 | 17 | 6 | 6 | 6 |

At 3 m the teacher scored every time a foot reached the ball, but 17 falls prevented an attempt. At 1.5 m it saw the ball promptly and failed to reach it. At 0.8 m it usually reached the ball, yet only one of 15 touches scored. Across all distances the +60° starts produced zero goals in 32 attempts. A single loss averaged over the replay data hides these differences. The earlier goal-only collection supplied few 1.5 m examples because the teacher almost never succeeded there. Whole successful trajectories remain valuable for learning a demonstrated movement. Failed trajectories supplied the failure counts and state-distribution checks.

The audit records four observed outcomes for each layout and four pooled outcomes. The per-episode file also gives first sight, minimum ball distance, feet touching, termination and progress. [Layout audit](layout-audit.csv) · [96 episodes](teacher-failure-chain.json)

We also reconstructed the exact 50-frame input histories from 17 independently collected teacher goals and compared the teacher's predictions to the saved raw actions. The RMS difference was 0.00000013 at startup and later in the episode. At initialization, behavior cloning on those trajectories therefore supplies almost no correction to the Actor. Those goals can still train the world model and Critic. Scoring trajectories from the new launch controller supplied a measured 0.3102 RMS change during startup while preserving the teacher's later actions to 0.00000012. This distinction helps explain why adding thousands of successful teacher episodes did little for a teacher-initialized Actor. It tests the imitation term directly. [Action-label measurements](imitation-signal.json)

## Full-episode interventions

The first screen used one matched training seed per layout. Every entrant ran the native simulator until the normal terminal event or time limit. A goal in this screen required a verified foot contact and stable kick as well as the goal. A policy that merely moved the ball across the goal line could fail this test.

| Intervention | Upright goals / 24 | Foot contacts | Falls |
|---|---:|---:|---:|
| Instructor Actor | 3 | 7 | 13 |
| Neutral launch followed by a gradual release | 10 | 14 | 1 |
| Settled launch with a longer perceived run-up when close | 12 | 20 | 2 |
| Steer toward the sensed goal while the ball is temporarily unseen | 10 | 24 | 8 |
| Smooth successive joint commands | 8 | 11 | 5 |
| Remove absolute compass heading from the Actor input | 7 | 14 | 6 |
| Carry ball sightings through brief occlusions | 5 | 12 | 11 |
| Static crouch | 3 | 13 | 17 |
| Switch between original and mirrored gaits | 3 | 10 | 13 |
| Bias the approach toward one foot | 3 | 9 | 11 |
| Approach from behind the ball | 2 | 7 | 9 |
| Reduce the goal vector | 2 | 4 | 8 |
| Reduce perceived ball distance | 1 | 7 | 8 |

The longer run-up increased foot contacts to five of six at 1.5 m, but four of those six starts ended out of bounds. This exposes the shot-direction problem that the teacher’s frequent approach failures masked. On a second set of 24 starts, settled launch scored 8 goals with 4 falls against 5 goals with 10 falls for the teacher. On a third matched set it scored 8 goals with 4 falls against 5 with 9 falls. Each 24-start comparison has only one offset per layout. [Complete matched panels and paired outcomes](experiment-register.json)

We then tested the longer run-up against the settled-launch demonstrator on 120 paired, hash-held-out starts with the course layout frequencies. The longer run-up scored 48/120 against 35/120 and increased contacts from 69 to 93, with 17 falls for each. It recovered 17 goals and lost four (paired exact two-sided p = 0.0072). At 1.5 m it scored 14/30 against 3/30. At 0.8 m each scored 5/36. Moving through the approach more reliably supplied a useful source of 1.5 m training examples, while the same intervention made little difference to 0.8 m conversion. This is a research controller and its 120-run check is independent of the submission grade. [Full paired transfer study](approach/results.json)

## Can the grader load the behavior?

The instructor loads a standard 50-frame VisionPolicy. Research controllers can use an elapsed-step counter, so their raw screen results cannot serve as submission scores. We trained or compiled each submission candidate into the original network shape. Its deployment inputs consist of the same causal sensor history as the teacher's, with no simulator state, seed, layout label, future motion or extra runtime process.

The first imitation student reduced offline action error substantially and scored 3/24 with 15 falls on a fresh full-episode check. Increasing training to 4,000 steps yielded 2/24 with 17 falls. A controlled handoff localized this failure. The reference launch followed by the learned gait scored 8/24. The learned launch followed by the untouched teacher scored 9/24. The learned policy had difficulty recovering on states its own startup produced. This is a reason to test corrective trajectories in closed loop before trusting an offline loss.

A second approach used delayed proprioceptive readings in the standard Actor to recognize launch and hand control back to the original gait. On the first 24 training starts this model scored 10 verified upright goals, made 12 contacts and fell twice. Two other clock encodings scored 2/24 and 0/24 despite improving offline imitation error.

## Grader-equivalent checks

The historical native sampler and the instructor use the same fixed geometry. The instructor's playback consumes an extra random draw when constructing the initial spawn mixture. The final reset overwrites robot and ball placement but retains the sampled camera delay and the random sequence for later noisy observations.

On 24 matched seeds, all joint configurations and velocities matched exactly. Seventeen camera delays differed, and the subsequent random-generator state differed on 23 starts. This identifies a source of variation when reproducing individual episodes. It does not establish that the marginal training distribution caused the three-day plateau. We ran the instructor's original episode function and playback on fresh seeds to evaluate the frozen checkpoints under the instructor's full reset. [Reset comparison](exact-native/9333600-24/reset-audit.json) · [Independent starts](exact-native/9333600-24/starts.json)

| Frozen standard Actor on the same private starts | Verified goals / 24 | Foot contacts | Falls |
|---|---:|---:|---:|
| Teacher | 4 | 7 | 9 |
| Learned launch recognition | 8 | 14 | 3 |
| Fitted direction cue when the ball is unseen | 5 | 21 | 10 |
| Fixed forward cue | 3 | 8 | 13 |
| Change only the visibility indicator | 0 | 7 | 12 |
| Learned launch plus full direction cue | 3 | 19 | 6 |
| Learned launch plus direction cue on older frames | 9 | 17 | 3 |
| Learned launch plus a half-strength direction cue | **14** | **22** | **1** |

The selected checkpoint uses the instructor’s sensor stream and network architecture. The first learned part reads short-term changes in proprioception to reduce joint commands during launch. The second part blends an estimated search direction into the existing network weights. A half-strength blend preserved the strongest scoring behavior on this development panel. On a separate 24-start check with the historical sampler the same checkpoint scored 8 goals, had 21 contacts and fell 7 times. On the instructor-code development panel it scored all six starts at 1.5 m and none of six at 0.8 m. A follow-on striking experiment uses independent starts in the 0.8 m band. [Selection rule and model results](course-submission/selection.json)

The local library now indexes 129 complete training goals from 61 distinct perturbed starts across all 24 layouts. Several controllers scored on the same matched start. These are real trajectories for training and diagnosis. Deploying one policy that scores across all layouts still requires combining those skills. The metadata distinguishes every collecting controller and excludes the development confirmations and the official 40. [Training trajectory index](training-goals.json)

A portable example library contains one complete successful training trajectory from each layout, with its real initial conditions, observations, raw actions, control targets, contacts and outcome. Every example came from an intervention that could produce different actions from the original teacher. [24 trajectory examples](training-examples-24.tar.gz) · [Example index](training-examples-index.json)

The recovery collector initially saved observations alone for 32 of these training episodes. We replayed those exact starts and restored the complete 20-array format. Each restored file reproduced the original observations bit for bit, first-touch time, and terminal goal. All 129 training trajectories passed the course dataset validator before we rebuilt the example archive. [Recovery verification](portable/recovery-verification.json)

An extra strike correction trained on successful 0.8 m trajectories lowered held-out strike-action error from 0.0484 to 0.0272. In 12 new matched instructor-code episodes it scored 2 goals against 2 for the frozen Actor. It rescued one start and lost another. The submission keeps the frozen Actor. [Paired strike check](native_rl/strike-focus/summary.json)

We also optimized a foot-placement adjustment directly against complete simulated goals. Six corrections and the incumbent ran on the same six training starts at 0.8 m. A small rightward adjustment won the training comparison, 2 goals to 1. On twelve new starts both Actors contacted ten balls but the adjusted version scored 2 goals against the incumbent’s 4. We rejected the adjustment before any public grading. Finding ball contact already survives many perturbations. Converting those contacts into accurate shots remains the harder step. [Outcome-based search and confirmation](shot-search/decision.json)

As a separate ablation, a second learned launch mechanism scored 8/24 against its matched teacher’s 3/24 under the instructor’s episode code. Adding the selected direction correction to that different network produced 0/24. After changing the visual inputs, the startup action error rose from 0.024 to 0.188. Skills that work separately need a closed-loop test of their combination. [Ablation results](experiment-register.json)

The official 40 are used only for reporting. A frozen submission is copied with its original grade JSON, CSV and checkpoint identity. The software revision for the grading environment is `a16664cc2ff785dac42943b9ce3b55958f51cd3d`. Diagnostic studies used the original physical model, controller limits, native timestep, field and goal.

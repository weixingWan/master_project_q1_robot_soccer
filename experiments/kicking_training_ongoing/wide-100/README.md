# Kicking training, bounded wide continuation

The final selected Actor scored **3.3125/15** with **7/40 verified goals**, **13 falls**, and mean progress **0.3125** on the instructor's 40 fixed scenarios. The policy was selected at round **1,535**. The course assessment ran independently after training and supplied no training data or selection signal. [JSON](final/kicking.json) · [CSV](final/kicking.csv) · [Instructor grader](https://github.com/MohismLab/master_project_q1_robot_soccer/tree/a16664cc2ff785dac42943b9ce3b55958f51cd3d)

Checkpoint SHA-256 `2a2b144b68323f92d685b5b14d3ee142dcdece111215d9202e67b3646afe43a6`.

## Continuation

Run `q1-robot-supermimic-20261205-103145` resumed the [second training run](../second-run/README.md) at round 1,560 and ended at round 1,660 (requested continuation completed). The original run started with the instructor's `model_17800.pth`. [Linux training handoff](https://github.com/weixingWan/master_project_q1_robot_soccer/blob/9fc87796c211b02f9af325749e27ea7ef2c99427/docs/linux-kicking-training-prompt.zh-CN.md) · [Instructor checkpoint and setup](https://github.com/weixingWan/master_project_q1_robot_soccer/blob/9fc87796c211b02f9af325749e27ea7ef2c99427/courses/football-kicking/README.md#preparing-resources)

Three changes ran together. New training and development rollouts used course-style relative robot and ball placement. Expert world-model batches balanced approach, first contact and recovery windows. Verified goals collected with the course-style reset supplied one quarter of imagined Actor starts when available, while the imitation anchor used the original expert episodes. This combined run cannot isolate the effect of any of the three changes. [MIT Joga skill chaining](https://joga.csail.mit.edu/) · [Berkeley MBPO](https://bair.berkeley.edu/blog/2019/12/12/mbpo/)

The original six expert model error limits governed candidate eligibility and passed on 12/100 rounds. Wide acceptance required at least 20/22 reference goals and at most two falls, with paired progress checks. The baseline-relative recovery budget was 100 rounds.

| Continuation measure | Result |
| --- | ---: |
| Training rounds | 100 |
| Actor attempts | 6 |
| Accepted Actor updates | 0 |
| Accepted rounds | none |
| Imagined starts from course-style training rollouts | 192 across 6 attempts |
| Original expert training / reference validation / test used | 152 / 22 / 0 |
| Newly collected perturbed training episodes | 56 |
| Newly verified successes kept for replay | 10 |
| Legacy perturbed successes retained | 18 |
| Final replay episodes | 180 |

## Separate diagnostic pilots

- The retained round-1,535 Actor ran both reset methods on the same 24 development cases. Robot-only and course-style resets respectively produced 4 and 4 verified goals, 9 and 9 falls, 9 and 7 contacts, and 6 and 4 effective kicks. Goals came in 3 paired cases with both methods, 1 with robot-only, and 1 with course-style placement. Mean post-contact progress changed by -11.01 cm with the course-style reset.
- In a frozen-Actor world-model pilot from round 1,560, 24 rounds per arm used the same training batches and five fixed window layouts over 22 held-out expert episodes. Original loss versus twice the normalized joint-position loss yielded world RMSE 0.16234 and 0.16514, and joint RMSE 0.06153 and 0.06157 rad. Full expert gate passes were 0/5 and 0/5. The continuation kept the original loss.

### Does the reference result transfer?

The teacher and round-1,535 Actor both scored 21/22 with zero falls on the original reference starts. The Actor improved mean post-contact progress by 0.94 cm there. We then compared the same frozen policies on two independent development blocks. Each block covered all 24 distance, heading and ball-position combinations. The 96 native MuJoCo episodes used fresh perturbations and supplied no replay data. [Predeclared comparison](transfer-protocol.json) · [Paired outcomes](transfer-pairs.json)

| Independent development measure | Teacher | Round-1,535 Actor |
| --- | ---: | ---: |
| Verified goals, block 1 | 3/24 | 4/24 |
| Verified goals, block 2 | 4/24 | 5/24 |
| Ball contacts | 18/48 | 18/48 |
| Effective kicks | 11/48 | 14/48 |
| Falls | 19/48 | 17/48 |

Three paired starts produced a goal only with the trained Actor and one produced a goal only with the teacher. The other 44 agreed. The observed advantage on these starts is small and uncertain. Both policies missed the ball entirely in 30 starts. This supports practicing the approach on successful training trajectories and checking candidate policies on fresh perturbed development cases.

### Actor promotion on perturbed starts

The next training configuration uses 22 fixed, independently seeded, course-style perturbed starts for the Actor admission check. Each candidate must score at least **20/22 verified goals** with at most two falls before promotion can proceed. Candidates that reach the floor face two additional 24-case paired development blocks. The team's original 22 expert trajectories continue to measure prediction error for the world model and Critic.

The retained round-1,535 Actor scored **4/22 goals**, made contact in **9/22**, produced **7 effective kicks**, and fell **9 times** on the new admission panel. Mean post-contact progress was **1.618 m** across all starts. Its earlier reference result was 21/22. The comparison on the two separate 24-case blocks above would favor this Actor over the teacher, but its 4/22 result fails the new admission threshold. The panel uses seeds 6,000,000 plus the base case index, omitting indices 0 and 13. [22 perturbed starts and outcomes](perturbed-reference-22.json)

The new training mode reserves 32 of 128 imagined starts for successful expert approaches where the ball is at least 1.5 m away or at least 45 degrees off heading. Across the 152 expert training episodes, 91 supply 36,040 qualifying states. This sampler and the perturbed promotion check were verified after the 100-round run. Their effect on a newly trained policy's official score is still unmeasured.

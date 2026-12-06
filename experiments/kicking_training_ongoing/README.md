# Kicking training progress

**Task Two submission withdrawn.** This branch records training experiments. The team has withdrawn its kicking submission and the earlier 25-goal course-submission package.

[Second training run](second-run/README.md)

Training started from the instructor's `model_17800.pth` with seed 0 and the
team's 152 training and 22 validation episodes. The round limit is 20,000.
From round 2,743, an eligible Actor candidate needs at least 0.3 cm mean
paired post-contact progress gain to be accepted.

Every 1,000 rounds, the instructor's self-assessment runs the best snapshot
selected so far by the separate 22-episode validation. The 40 course episodes
use fixed seeds 20261103–20261142 and perturbed default resets (5 cm position
jitter and 5° yaw jitter). [Instructor grader](https://github.com/MohismLab/master_project_q1_robot_soccer/tree/a16664cc2ff785dac42943b9ce3b55958f51cd3d)

| Round | Verified successes | Score / 15 | Mean progress (0–1) | Falls | Accepted Actor updates | Selected at round | Reports |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1,000 | 8/40 | 3.46875 | 0.29375 | 13 | 0 | 0 | [JSON](milestone-1000/kicking.json) · [CSV](milestone-1000/kicking.csv) |
| 2,000 | 8/40 | 3.46875 | 0.29375 | 13 | 0 | 0 | [JSON](milestone-2000/kicking.json) · [CSV](milestone-2000/kicking.csv) |
| 3,000 | 8/40 | 3.59375 | 0.31875 | 14 | 1 | 2,739 | [JSON](milestone-3000/kicking.json) · [CSV](milestone-3000/kicking.csv) |
| 4,000 | 8/40 | 3.59375 | 0.31875 | 14 | 1 | 2,739 | [JSON](milestone-4000/kicking.json) · [CSV](milestone-4000/kicking.csv) |

Round 0 denotes the instructor's starting policy. The public reports use
`best.pt` in place of the workstation path and retain the checkpoint SHA-256,
per-episode results, and scores.

A PyTorch rollout worker exited at round 3,992. Training resumed from the
round-3,975 checkpoint with the same settings and completed the round-4,000
assessment.

[100-round continuation, official assessment and paired development comparison](wide-100/README.md)

[Fresh 20,000-round run `q1-robot-supermimic-20261205-111627`](q1-robot-supermimic-20261205-111627/README.md)

[Two-stage kicking training `q1-kicking-two-stage-20261205-132641`](q1-kicking-two-stage-20261205-132641/README.md)

[Two-stage kicking training `q1-kicking-two-stage-20261205-144222`](q1-kicking-two-stage-20261205-144222/README.md)

[Two-stage kicking training `q1-kicking-two-stage-20261205-161327`](q1-kicking-two-stage-20261205-161327/README.md)

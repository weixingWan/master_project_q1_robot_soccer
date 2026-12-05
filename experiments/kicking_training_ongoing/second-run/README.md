# Kicking training, second run

Run `q1-robot-supermimic-20261205-094215` started from the instructor's `model_17800.pth` with seed 0.
Verified perturbed successes supply 10% of world-model batches and 25% of Critic fits.
The round limit is 20,000. An accepted update has 25 rounds to recover.
Training commit `4cc7fea5fdc2fc1adaafb0280a64d844bd4fc449`.

Every 1,000 rounds the pinned instructor grader evaluates the best saved checkpoint
on 40 fixed course scenarios. These scores are for reporting.
[Instructor grader](https://github.com/MohismLab/master_project_q1_robot_soccer/tree/a16664cc2ff785dac42943b9ce3b55958f51cd3d)

| Round | Successes | Score / 15 | Mean progress | Falls | Policy selected at round | Reports |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1,000 | 8/40 | 3.46875 | 0.29375 | 13 | 0 | [JSON](milestone-1000/kicking.json) · [CSV](milestone-1000/kicking.csv) |

## Final selected policy


Training ended at round **1,560** (recovery limit reached). The selected policy is from round **1,535**.
It scored **3.3125/15** with **7/40 successes**, mean progress 0.3125, and 13 falls.
Checkpoint SHA-256 `2a2b144b68323f92d685b5b14d3ee142dcdece111215d9202e67b3646afe43a6`.

[JSON](final/kicking.json) · [CSV](final/kicking.csv)

# Kicking training from the instructor checkpoint

Run `q1-robot-supermimic-20261205-111627` started at round 1 from `model_17800.pth` and has a 20,000-round budget.
The model uses 152 original training episodes. Actor promotion requires 20 verified goals on the separate perturbed 22-start admission panel.
Each report evaluates the frozen deployment checkpoint in the instructor’s independent 40-episode assessment. [Course revision](https://github.com/MohismLab/master_project_q1_robot_soccer/tree/a16664cc2ff785dac42943b9ce3b55958f51cd3d)

Training revision `393313d12cdfeb5c8ff7a0e49c9fb0731cb4668d`.

| Round | Goals | Score / 15 | Falls | Actor attempts | Promotions | Selected round | Assessment |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1,000 | 8/40 | 3.46875 | 13 | 0 | 0 | 0 | [JSON](milestone-1000/kicking.json) · [CSV](milestone-1000/kicking.csv) |

## Challenger training

Counts accumulate from round 1. The latest panel result is the last checked private candidate as of each milestone.

| Round | Private gradient steps passing action trust | Private block checks | Private blocks kept | Private blocks rolled back | Latest candidate on 22 perturbed starts |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1,000 | 0 | 0 | 0 | 0 | No check yet |

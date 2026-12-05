# Two-stage kicking training

Run `q1-kicking-two-stage-20261205-144222` continued from round 1,580 of the [original instructor-initialized run](../q1-kicking-two-stage-20261205-132641/README.md). Training resumed at round 1,581. The active online replay retained 175 upright goals and excluded 54 previously archived episodes.
The resumed world model and critic retain their training on the earlier mixed replay.
The run identity records training revision `0bbaab6dd4d1d94853ba16754c6bb65014e0ac4b`.
From round 1,581, revision `0bbaab6dd4d1d94853ba16754c6bb65014e0ac4b` requires seven additional upright verified goals versus the instructor on each of the fixed 22 and fresh 24 starts before handoff. Each panel must maintain contacts and avoid an increase in falls.
From round 1,581, revision `0bbaab6dd4d1d94853ba16754c6bb65014e0ac4b` requires a Stage 2 candidate to score at least one more verified goal than the original instructor on each of the fixed 22 and fresh 24 starts. Each panel must maintain the Stage 1 handoff’s stable kicks and avoid an increase in falls.
Every 1,000 training rounds the deployed checkpoint receives an independent 40-episode course assessment. [Instructor grader revision](https://github.com/MohismLab/master_project_q1_robot_soccer/tree/a16664cc2ff785dac42943b9ce3b55958f51cd3d)

| Round | Training stage | Assessed policy | Selected round | Handoff round | Course goals | Score / 15 | Falls / 40 | Assessment |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 2,000 | 1 · Score and stay upright | Instructor baseline | 0 | — | 8/40 | 3.46875 | 13 | [JSON](milestone-2000/kicking.json) · [CSV](milestone-2000/kicking.csv) · [Training](milestone-2000/summary.json) |

## Native development checks

The working policy develops between deployments. Stable kicks require foot contact, at least 0.10 m of ball displacement and at least one second of recovery without falling. Upright goals count the stable kicks that also score a verified goal. Effective kicks use goalward progress.

| Round | Panel | Contacts | All stable kicks | Upright goals | Effective kicks | Verified goals | Falls |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,000 | Deployed · fixed 22 | 10 | 8 | 6 | 7 | 6 | 8 |
| 2,000 | Working · fixed 22 | 10 | 8 | 6 | 7 | 6 | 8 |

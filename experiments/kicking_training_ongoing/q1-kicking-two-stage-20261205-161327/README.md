# Two-stage kicking training

Run `q1-kicking-two-stage-20261205-161327` started from the instructor’s `model_17800.pth`.
The world model, critic and optimizers started fresh. The instructor collected 1,500 additional reference goals. The registered split has 1,247 training, 153 validation and 313 test episodes. The per-round expert check uses 22 held-out episodes.
Historical perturbed training trajectories include 215 instructor goals and 3 goals collected by previously accepted actors.
The run identity records training revision `2e725286649fc9a26acc0f1e73391e69c1cba4c4`.
From round 1,456, revision `2c4fe63e571a7629830683da0758fbec008e50fc` schedules a native candidate check after 1 eligible Actor gradient step(s).
From round 1, revision `2e725286649fc9a26acc0f1e73391e69c1cba4c4` requires seven additional upright verified goals versus the instructor on each of the fixed 22 and fresh 24 starts before handoff. Each panel must maintain contacts and avoid an increase in falls.
From round 1, revision `2e725286649fc9a26acc0f1e73391e69c1cba4c4` requires a Stage 2 candidate to score at least one more verified goal than the original instructor on each of the fixed 22 and fresh 24 starts. Each panel must maintain the Stage 1 handoff’s stable kicks and avoid an increase in falls.
Every 1,000 training rounds the deployed checkpoint receives an independent 40-episode course assessment. [Instructor grader revision](https://github.com/MohismLab/master_project_q1_robot_soccer/tree/a16664cc2ff785dac42943b9ce3b55958f51cd3d)

| Round | Training stage | Assessed policy | Selected round | Handoff round | Course goals | Score / 15 | Falls / 40 | Assessment |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1,000 | 1 · Score and stay upright | Instructor baseline | 0 | — | 8/40 | 3.46875 | 13 | [JSON](milestone-1000/kicking.json) · [CSV](milestone-1000/kicking.csv) · [Training](milestone-1000/summary.json) |
| 2,000 | 1 · Score and stay upright | Instructor baseline | 0 | — | 8/40 | 3.46875 | 13 | [JSON](milestone-2000/kicking.json) · [CSV](milestone-2000/kicking.csv) · [Training](milestone-2000/summary.json) |

## Native development checks

The working policy develops between deployments. Stable kicks require foot contact, at least 0.10 m of ball displacement and at least one second of recovery without falling. Upright goals count the stable kicks that also score a verified goal. Effective kicks use goalward progress.

| Round | Panel | Contacts | All stable kicks | Upright goals | Effective kicks | Verified goals | Falls |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | Deployed · fixed 22 | 10 | 8 | 6 | 7 | 6 | 8 |
| 1,000 | Working · fixed 22 | 10 | 8 | 6 | 7 | 6 | 8 |
| 2,000 | Deployed · fixed 22 | 10 | 8 | 6 | 7 | 6 | 8 |
| 2,000 | Working · fixed 22 | 10 | 8 | 6 | 7 | 6 | 8 |

## Verified goals available for training

Revision `2e725286649fc9a26acc0f1e73391e69c1cba4c4` attached the fixed perturbed archive at round 1. The target counts unique training trajectories. The perturbed share includes fixed and live perturbed goals.

| Round | Reference goals | Fixed perturbed goals | Live perturbed goals | Total perturbed goals | Perturbed share | 70% target |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1,000 | 1,247 | 2,692 | 252 | 2,944 | 70.2458% | Reached |
| 2,000 | 1,247 | 2,692 | 307 | 2,999 | 70.6312% | Reached |

## Windows used for training

The world model and critic each target 80% perturbed windows. Counts cover the preceding 1,000 rounds.

| Rounds | Model | Reference windows | Perturbed windows | Measured perturbed share |
| --- | --- | ---: | ---: | ---: |
| 1–1,000 | World model | 256,000 | 1,024,000 | 80.00% |
| 1–1,000 | Critic | 25,600 | 102,400 | 80.00% |
| 1,001–2,000 | World model | 256,000 | 1,024,000 | 80.00% |
| 1,001–2,000 | Critic | 25,600 | 102,400 | 80.00% |

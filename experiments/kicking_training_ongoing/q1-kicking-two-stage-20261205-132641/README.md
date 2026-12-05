# Two-stage kicking training

Run `q1-kicking-two-stage-20261205-132641` started from the instructor’s `model_17800.pth`.
The initial training revision was `ff6a173c45322acb8297ffe652be4e40c83351e9`. From round 115, revision `e3d2af730b25446eee7241ca1fa06875ecabd18e` requires 7 additional stable kicks versus the instructor on each of the fixed 22 and fresh 24 starts before handoff. Each panel must maintain contacts and avoid an increase in falls.
Stage 1 selects for a kick followed by upright recovery. Stage 2 selects for verified goals.
From round 651, revision `ebb15965749c7e8188b9f5c24e4fae07d803887a` requires a Stage 2 candidate to score at least one more verified goal than the original instructor on each of the fixed 22 and fresh 24 starts. Each panel must maintain the Stage 1 handoff’s stable kicks and avoid an increase in falls.
Every 1,000 training rounds the deployed checkpoint receives an independent 40-episode course assessment. [Instructor grader revision](https://github.com/MohismLab/master_project_q1_robot_soccer/tree/a16664cc2ff785dac42943b9ce3b55958f51cd3d)

| Round | Training stage | Assessed policy | Selected round | Handoff round | Course goals | Score / 15 | Falls / 40 | Assessment |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1,000 | 1 · Kick and stay upright | Instructor baseline | 0 | — | 8/40 | 3.46875 | 13 | [JSON](milestone-1000/kicking.json) · [CSV](milestone-1000/kicking.csv) · [Training](milestone-1000/summary.json) |

## Native development checks

The working policy develops between deployments. Stable kicks require foot contact, at least 0.10 m of ball displacement and at least one second of recovery without falling. Effective kicks use goalward progress.

| Round | Panel | Contacts | Stable kicks | Effective kicks | Goals | Falls |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1,000 | Deployed · fixed 22 | 10 | 8 | 7 | 6 | 8 |
| 1,000 | Working · fixed 22 | 10 | 8 | 7 | 6 | 8 |

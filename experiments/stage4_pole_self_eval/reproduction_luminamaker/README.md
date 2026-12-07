# Pole weaving independent reproduction

LuminaMaker reproduced the course self-evaluation on CPU for all 40 `nominal-01` episodes using seeds 20261103–20261142. The checkpoint succeeded in **40/40 episodes (100%)** and scored **15.0/15**, matching the team's reported success count for this checkpoint. The 95% Wilson interval was 91.2%–100.0%.

| Metric | Result |
| --- | ---: |
| Mean poles passed | 3.00/3 |
| Mean endpoint error | 0.0225 m |
| Mean root XY trajectory RMSE | 0.0306 m |
| Mean completion time (40 successes) | 13.5 s |
| Pole collisions | 0 |
| Falls | 0 |

- Evaluator: [MohismLab commit a16664cc](https://github.com/MohismLab/master_project_q1_robot_soccer/commit/a16664cc2ff785dac42943b9ce3b55958f51cd3d)
- Checkpoint: [pole_anti_drift_seed0_best.pt](https://github.com/weixingWan/master_project_q1_robot_soccer/releases/tag/v1.0-q1-deliverables)
- Checkpoint SHA-256: `6f00bb4f660db0ec795b7759048da2df4535c0b107dacf47ea60d12ff893ebbe`
- Reports: [JSON](pole-weaving.json) and [CSV](pole-weaving.csv)

The team's [original self-evaluation](https://github.com/weixingWan/master_project_q1_robot_soccer/blob/94aa82608bbb87bdfb6a33c35f4572b5d5ea7b3f/experiments/stage4_pole_self_eval/README.md) used evaluator commit `2fe66a5`. The published reports relabel local path prefixes and retain the original episode results and hashes.

# Kicking self-evaluation

The course evaluator completed all 40 episodes on CPU using seeds 20261103–20261142. The policy succeeded in **5/40 episodes (12.5%)** and scored **2.5/15**. The 95% Wilson interval was 5.5%–26.1%. There were 8 effective kicks, 5 goals, 13 falls, 18 timeouts and 4 out-of-bounds episodes. Mean completion time was 4.5 s across the 5 successful episodes.

- Evaluator: [MohismLab commit a16664cc](https://github.com/MohismLab/master_project_q1_robot_soccer/commit/a16664cc2ff785dac42943b9ce3b55958f51cd3d)
- Checkpoint: [soccer_full_improved_seed0_best.pt](https://github.com/weixingWan/master_project_q1_robot_soccer/releases/tag/v1.0-q1-deliverables) (iteration 1386)
- Checkpoint SHA-256: `ae101aa771fe143c39c45fc4d29cc6047d34096ee3d977821a0a9aaf05e6f602`
- Reports: [JSON](submission/kicking.json) and [CSV](submission/kicking.csv)

The training-time 21/22 result used the held-out validation set with reference resets. This assessment used the course's fixed cases, default resets and start perturbations. The published reports replace the local path prefix with `evaluation-workspace/`. Episode results and checkpoint digest are preserved.

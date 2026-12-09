# 3 m kicking evaluation

This evaluation extends the student controller from [PR #9](https://github.com/weixingWan/master_project_q1_robot_soccer/pull/9) with an observation-driven selector fitted on simulated 3 m kicking starts. On 48 independent validation episodes, verified goals increased from 20 to 24 and falls decreased from 11 to 7. The checkpoint was selected and frozen before the official run.

| Official 40-episode metric | PR #9 | This evaluation |
| --- | ---: | ---: |
| Verified goals | 33/40 | 34/40 |
| Effective kicks | 37/40 | 37/40 |
| Verified goals from 3 m | 1/6 | 2/6 |
| Score | 12.875/15 | 13.09375/15 |

- Official reports [JSON](official-kicking.json) and [CSV](official-kicking.csv)
- Evaluator commit `2fe66a5867559ad4799e2fab62c4d0431354c37a`
- Evaluated checkpoint SHA-256 `577a38401c7c49af34bcf836955e581ba6bfb485d518c53703cb74128bdf2b81`. Checkpoint and training materials are retained locally.
- Final independent validation seeds `462300–462347`. Official seeds `20261103–20261142`.
- The selector implementation and evaluation used Codex.

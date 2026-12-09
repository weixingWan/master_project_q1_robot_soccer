# Q1 kicking · 39 verified goals out of 40

This stage starts from the 38/40 student policy. Trajectory logging identified reference motion 54 as unstable at one 3 m, −60° approach. The selector replaces it when the initial observation is close to the training samples and paired simulation returns support a different reference motion.

The 12 independent starts where the original actor chose motion 54 improved from 0 to 3 goals and from 4 to 10 first touches. Falls before the first touch decreased from 6 to 2. A separate mixed-distance 48-episode check yielded 35 goals for both policies. The checkpoint was frozen before the course's formal 40 starts.

The official result was 39 verified goals, 40 effective kicks, zero falls, one out-of-bounds result and zero timeouts. The task score was 14.71875/15. The original failure at seed `20261121` changed from a fall before first contact to a verified goal. Seed `20261125` remained an out-of-bounds kick.

## Reproduction

Run this from the artifact directory with the same course environment and CPU execution. The original course evaluator uses commit `2fe66a5867559ad4799e2fab62c4d0431354c37a`.

```bash
. ./env.sh
"$q1python" -m course_evaluation --task kicking --device cpu --episodes 40 \
  --checkpoint approach.pt --policy approach_student:load --output rerun.json
```

The new selector was fitted using independent seed ranges starting at `10121000`. The hard check and mixed check used ranges starting at `10131000` and `10141000`. To rebuild the selector from the recorded rollouts, provide the 38/40 baseline as `phase.pt` and run `fit_approach.py`. The stage uses the student checkpoint and its generated simulation data. Codex assisted with implementation and verification.

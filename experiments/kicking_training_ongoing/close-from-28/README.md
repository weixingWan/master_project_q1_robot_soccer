# Kicking from the 28-goal student

The frozen student scored **30 goals in the teacher’s 40 episodes and 12.09375/15**. It retained all 42 goals the previous student scored on 80 fresh mixed starts and added seven. On a separate set of 20 starts at 0.4 m and +60°, it touched the ball 20 times, scored 12 goals and scored nine on the first kick with two seconds of upright follow-through. The previous student scored zero on those same starts. [Paired results](report/RESULTS.md)

The policy was built from the protected 28-goal SuperMimic student and the original 25-goal student. A model trained on 88 paired training starts selects the original student’s complete 22-joint gait from reset using the sensed goal direction and distance. Where selected, the original student controls the first 2.8 seconds and blends into the 28-goal student over the next half second. Both act on live observations. Goal distance provides a field-position cue in this course. Performance on different field layouts is unmeasured. [Training returns](router/selection-fit.json) · [Freeze record](candidate/selection.json)

The teacher awards up to ten points for verified goals and five for progress. This run earned 7.5 and 4.59375 points respectively. All 30 scoring runs stayed upright for a further two seconds in the instrumented replay and 25 scored with one foot-contact bout. [Official JSON](grading/challenger/kicking.json) · [Official CSV](grading/challenger/kicking.csv) · [Replay diagnostics](grading/challenger/diagnostics.json) · [Scoring note](SCORING.md)

## Reproduce the official assessment

Use the course Linux environment, upstream commit `2fe66a5867559ad4799e2fab62c4d0431354c37a` and its pinned SuperMimic submodule. From this experiment directory, with `COURSE_GRADER` pointing to that checkout, run the following commands.

```bash
export PYTHONPATH="$PWD/candidate:$COURSE_GRADER/shared/supermimic:$COURSE_GRADER/shared/q1-mujoco:$COURSE_GRADER/courses/pole-weaving:$COURSE_GRADER/3rdparty/SuperMimic/src"
python -m course_evaluation --task kicking --checkpoint "$PWD/candidate/actor.pt" \
  --policy student_policy:load --episodes 40 --output "$PWD/kicking-reproduction.json"
```

The candidate weights and policy module must travel together. The teacher's grader drives the original robot and reads the actions from this entry point. The checkpoint and module hashes are in the freeze record. [Checkpoint](candidate/actor.pt) · [Policy module](candidate/student_policy.py) · [Paired 0.4 m, +60° video](report/paired-close-right.mp4)

# Instructor assessment

The protected checkpoint and frozen candidate are assessed with MohismLab commit `2fe66a5867559ad4799e2fab62c4d0431354c37a` and its SuperMimic submodule at `118338b19dcd14f768d1e7de5a48d04b78987688`. The course CLI sets two CPU inference threads for kicking. Each official run uses the teacher’s 40 fixed seeds, 5 cm position jitter, 5° yaw jitter and 60-second horizon. [Teacher’s evaluator](https://github.com/MohismLab/master_project_q1_robot_soccer/blob/2fe66a5867559ad4799e2fab62c4d0431354c37a/shared/supermimic/course_evaluation/runner.py)

Use the course Python environment and set `COURSE_GRADER` to a checkout with the pinned submodule initialized. From this study directory, include the study and grader packages:

```bash
export PYTHONPATH="$PWD:$COURSE_GRADER/shared/supermimic:$COURSE_GRADER/shared/q1-mujoco:$COURSE_GRADER/courses/pole-weaving:$COURSE_GRADER/3rdparty/SuperMimic/src"
python grading/run.py parent --replay
```

For a custom frozen candidate, run:

```bash
python grading/run.py challenger --policy student_policy:load --replay
```

For a standard SuperMimic student, omit the `--policy` argument. `run.py` verifies the SHA-256 against the freeze record before invoking the teacher’s CLI. The upstream JSON and CSV retain all 40 official episode results. The separate replay verifies every field against those results and measures foot-contact bouts before the ball first crosses the goal line. Its two additional seconds of simulation after each verified goal measure upright follow-through. The instructor score ends at the original terminal event. [Teacher’s scoring implementation](https://github.com/MohismLab/master_project_q1_robot_soccer/blob/2fe66a5867559ad4799e2fab62c4d0431354c37a/shared/supermimic/course_evaluation/protocol.py#L100-L113)

# Field-wide first-kick policy

The teacher awarded **13.875/15** for **36 verified goals in 40 episodes**. All 36 were first-kick goals. Each scoring robot stayed upright for another two simulated seconds in a separate replay. All four misses earned the effective-kick progress tier. Across two fresh mixed draws the policy scored **71/80**, compared with **48/80** for the protected 30-goal student. On the separate +60° draw it scored **20/20 at 0.4 m and 8/8 at 0.8 m**, each on the first kick with upright follow-through. [Paired report and video](report/RESULTS.md) · [Teacher’s JSON](grading/challenger/kicking.json) · [Teacher’s CSV](grading/challenger/kicking.csv)

The controller learned from 235 verified training motions, including the original 25-goal actor’s opening at 0.4 m and +60°. A protected 28-goal SuperMimic network supplies live proprioceptive feedback around the selected movement. The controller estimates each motion’s rolling direction and speed from training simulations, uses the observed goal direction and field position to select an opening, then returns to the feedback network. Its estimate of starting ball range uses correlations in the course’s nominal field layout. The reported fresh draws use the teacher’s position and heading perturbations. [Frozen selection and deployment checks](candidate/selection.json) · [Training measurements](training/precise-all-fit.json)

## Reproduce the teacher’s 40

Use the course Python environment, instructor commit `2fe66a5867559ad4799e2fab62c4d0431354c37a` and its pinned SuperMimic submodule. Set `COURSE_GRADER` to that checkout. From this directory, run the following commands.

```bash
export PYTHONPATH="$PWD/candidate:$COURSE_GRADER/shared/supermimic:$COURSE_GRADER/shared/q1-mujoco:$COURSE_GRADER/courses/pole-weaving:$COURSE_GRADER/3rdparty/SuperMimic/src"
python -m course_evaluation --task kicking --policy student_policy:load \
  --checkpoint "$PWD/candidate/actor.pt" --episodes 40 --output "$PWD/reproduced-kicking.json"
```

The two submission files are the deployment module and the checkpoint. The model consumes the instructor’s 79-value observation and 50-frame history and produces the 22 joint commands. The freeze check reproduced 1,423 training-frame actions exactly after packaging. [Policy module](candidate/student_policy.py) · [Checkpoint](candidate/actor.pt)

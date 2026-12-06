# Frozen 37-goal kicking policy

The unmodified teacher assessment awarded **14.15625/15 for 37 verified goals in 40 starts**. Every goal came on the first kick. In an independent replay of all 40 episodes, the robot remained upright for two more seconds after each goal. The three misses each earned 0.75 progress. At +60° it scored 4/4 at 0.4 m and 4/4 at 0.8 m. [Teacher JSON](grading/challenger/kicking.json) · [Teacher CSV](grading/challenger/kicking.csv) · [Replay](grading/challenger/diagnostics.json)

The policy scored **36/40 and 37/40** on two fresh mixed draws. The protected 36-goal parent scored 34/40 and 36/40 on those same starts. The specialist gained three goals and preserved the other 70. It also scored 48/48 on separate perturbed starts at 0.8 m and −60° and 1.5 m straight ahead. [Paired results](report/RESULTS.md) · [Playable side-by-side video from the official 40](report/paired-mid-strike.mp4)

The policy keeps the 28-goal neural controller for proprioceptive feedback and retains the opening taught by the 25-goal actor. It selects complete trajectories using the observed direction and distance to the goal and the robot's heading. Training fitted the expected rolling line of alternative whole-body motions at the two target geometries. The range estimate uses the association between starting field position and ball range in the course. [Training protocol](protocol.md) · [Model identity](candidate/selection.json)

## Run the assessment

The two student submission files are [student_policy.py](candidate/student_policy.py) and [actor.pt](candidate/actor.pt). Use the teacher's environment and course checkout at commit `2fe66a5867559ad4799e2fab62c4d0431354c37a`, with the pinned SuperMimic submodule. Set `COURSE_GRADER` to that checkout and run these commands from this directory.

```bash
export PYTHONPATH="$PWD/candidate:$COURSE_GRADER/shared/supermimic:$COURSE_GRADER/shared/q1-mujoco:$COURSE_GRADER/courses/pole-weaving:$COURSE_GRADER/3rdparty/SuperMimic/src"
python -m course_evaluation --task kicking --policy student_policy:load \
  --checkpoint "$PWD/candidate/actor.pt" --episodes 40 --output "$PWD/reproduced-kicking.json"
```

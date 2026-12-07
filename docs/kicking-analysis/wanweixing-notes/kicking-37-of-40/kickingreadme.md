# Q1 kicking research checkpoint · 37/40

**This controller scored 37 verified goals in 40 episodes, earning 14.15625/15 in the instructor’s evaluation. Its training violated the course rule on student initialization.** The original training code copied the policy parameters from the kicking demonstration checkpoint `model_17800.pth` into the actor. The checkpoint published here descends from that actor and is ineligible for course submission. The instructor permits using teacher trajectories for training and designates warmup weights separately. [Instructor’s ruling, questions 1–5](https://github.com/MohismLab/master_project_q1_robot_soccer/issues/3)

## What the controller achieved

The demonstration policy scored 8/40 on the course starts. The later controller selected a kicking motion from 466 recorded movements and corrected the joint commands using live observations. All 14 tensors in its base neural actor match the earlier 28-goal actor exactly. The stored movements and the selection logic are part of the 37-goal controller, so use the checkpoint and Python entry point together. [Earlier kicking study](https://github.com/weixingWan/master_project_q1_robot_soccer/blob/54071ba05ce4df85431e9d8e49b655ad392d918b/experiments/kicking_training_ongoing/whole-episode-study/README.md) · [Policy implementation](student_policy.py)

| Evaluation | Result |
| --- | --- |
| Instructor’s 40 perturbed starts | 37 verified goals and 40 effective kicks. One fall, one out-of-bounds episode and one timeout. [Per-episode JSON](https://github.com/weixingWan/master_project_q1_robot_soccer/blob/54071ba05ce4df85431e9d8e49b655ad392d918b/experiments/kicking_training_ongoing/mid-strike-37/grading/challenger/kicking.json) |
| First kick and balance | In a separate replay, all 37 goals came on the first kick and the robot stayed upright for two further seconds after each goal. [Replay results](https://github.com/weixingWan/master_project_q1_robot_soccer/blob/54071ba05ce4df85431e9d8e49b655ad392d918b/experiments/kicking_training_ongoing/mid-strike-37/report/RESULTS.md) |
| Two fresh mixed sets | 73/80 verified goals, compared with 70/80 for its immediate predecessor on the same starts. The change rescued three misses and lost zero previous goals. [Paired results](https://github.com/weixingWan/master_project_q1_robot_soccer/blob/54071ba05ce4df85431e9d8e49b655ad392d918b/experiments/kicking_training_ongoing/mid-strike-37/report/RESULTS.md) |

## Files used in the recorded evaluation

| File | SHA-256 |
| --- | --- |
| [actor.pt](actor.pt) · neural weights, motion library and selector parameters | `fa597b756863607769f3f5f5fe5a0fa23d2b2c5380d2ce2ac1831f619edacc6e` |
| [student_policy.py](student_policy.py) · course policy entry point | `547aa8abd6227497c3f6d3abe52035bbe877a4c8835f00da4f0ac609e4db2f4a` |

For research reproduction, put both files in one directory and set `policy_dir` below to its absolute path. Run the command from the root of the prepared instructor checkout at commit `2fe66a5867559ad4799e2fab62c4d0431354c37a`, with its SuperMimic submodule initialized. The command writes a new evaluation report in the current directory. [Original evaluation record](https://github.com/weixingWan/master_project_q1_robot_soccer/blob/54071ba05ce4df85431e9d8e49b655ad392d918b/experiments/kicking_training_ongoing/mid-strike-37/grading/README.md)

```bash
policy_dir=/absolute/path/to/kicking-37-of-40
export PYTHONPATH="$policy_dir:$PWD/shared/supermimic:$PWD/shared/q1-mujoco:$PWD/courses/pole-weaving:$PWD/3rdparty/SuperMimic/src${PYTHONPATH:+:$PYTHONPATH}"
python -m course_evaluation --task kicking --checkpoint "$policy_dir/actor.pt" \
  --policy student_policy:load --episodes 40 --output kicking-37-replay.json
```

For ways to test the lessons from these runs with an independently trained student, see [Wan Weixing’s kicking notes](../improving-kicking-after-imitation.md).

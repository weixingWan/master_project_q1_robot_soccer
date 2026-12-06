# Q1 kicking training from the 25-goal Actor

[Results and submission decision](RESULTS.md) · [First-strike analysis](FIRST_STRIKE.md) · [Standard trained Actor](candidate/actor.pt) · [Instructor assessment](official/kicking.json) · [Paired fresh-start video](candidate/paired-approach.mp4) · [Results chart](kicking-results.png)

The original submission is [preserved alongside this experiment](protected/actor.pt). The update trains the student on real MuJoCo outcomes. The assessment uses the instructor's fixed robot, camera, field, perturbations, time limit and goal verification. New whole-episode training data are indexed in the [trajectory manifest](continuation/whole-goals/manifest.json).

## Run the instructor assessment on Linux

Use the course environment with the Linux handoff dependencies and the original grader checkout at revision `a16664cc2ff785dac42943b9ce3b55958f51cd3d`. Set `COURSE_GRADER` to the absolute path of that checkout. From this experiment directory, the following command writes a new JSON and CSV.

```bash
actor_path="$PWD/candidate/actor.pt"
result_path="$PWD/official/rerun.json"
(
  cd "$COURSE_GRADER" || exit 1
  PYTHONPATH="shared/supermimic:shared/q1-mujoco:courses/pole-weaving:3rdparty/SuperMimic/src" \
    python -m course_evaluation --task kicking --checkpoint "$actor_path" --episodes 40 --output "$result_path"
)
```

The [freeze record](candidate/selection.json) identifies the exact tested weights. [Matched rows](per-episode.jsonl.gz) include the start perturbation, foot-contact time and instructor-verified outcome for each private evaluation. The [score tables](outcomes.json) also include paired gains and losses and the stricter second-strike diagnostic. The [screening protocol](protocol.md) records how the candidate was selected before fresh assessment.

The training scripts use the original Linux logs layout, including the protected course Actor and the earlier training archives. In that layout the peer directories corresponding to `whole-episode-study` and `from-25` are named `kicking-full-goal-20261206` and `kicking-from25`. The course assessment above only requires the standard student, the course environment and the grader.

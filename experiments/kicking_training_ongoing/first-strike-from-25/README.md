# Q1 first-kick training from the 25-goal actor

[Results](RESULTS.md) · [First-kick failure analysis](first-strike-diagnosis.md) · [Frozen student checkpoint](candidate/actor.pt) · [Instructor assessment](official/kicking.json) · [Paired replay](candidate/paired-first-strike.mp4) · [Chart](kicking-results.png)

The frozen camera-history actor scored 28/40 (11.15625/15) on the teacher’s fixed assessment. It scored 22/40 and 19/40 on the two fresh draws. All 41 fresh goals came from a single foot-contact bout and stayed upright for another two seconds after scoring. The +60° starting actor scored 24/40 and 22/40 on those same draws.

The starting student had already improved ball acquisition at 0.8 m and +60°. This study trains its first shot and follow-through from native MuJoCo trajectories. The [original 25/40 submission](protected/original-actor.pt) and [starting student](protected/starting-actor.pt) are preserved separately. The [selection record](candidate/selection.json) identifies the exact model tested on all new assessment starts. The [methods](METHODS.md) and [selection protocol](protocol.md) describe the training samples, validation and contact definitions.

## Reproduce the instructor's 40 on Linux

Use the course Linux environment and the instructor grader at revision `a16664cc2ff785dac42943b9ce3b55958f51cd3d`. Set `COURSE_GRADER` to its local checkout. Run the following commands from this experiment directory.

```bash
actor_path="$PWD/candidate/actor.pt"
result_path="$PWD/official/rerun.json"
(
  cd "$COURSE_GRADER" || exit 1
  PYTHONPATH="shared/supermimic:shared/q1-mujoco:courses/pole-weaving:3rdparty/SuperMimic/src" \
    python -m course_evaluation --task kicking --checkpoint "$actor_path" \
      --episodes 40 --output "$result_path"
)
```

The grader loads the standard SuperMimic student directly. It writes a JSON report and a matching CSV. The two [fresh matched panels](per-episode.jsonl.gz) use independent perturbations at course layout frequencies. Each compressed JSON line contains the actor hash, seed, initial conditions and per-episode outcome. The [new training trajectory index](replay/goals/manifest.json) covers 95 complete goals from the training partition. The workstation holds all 95 full trajectories. Three example trajectories are included on this branch.

Training scripts refer to the workstation’s original handoff directory layout and trajectory archives. The instructor assessment requires only the frozen checkpoint and the pinned course environment.

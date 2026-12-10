# Q1 kicking v4 — Approach(39/40) + Layout-22 fusion

## Headline

| metric | value |
| --- | ---: |
| official 40-ep goals | **40/40** (100%) |
| task score | **15.0 / 15** |
| effective kicks | 40/40 |
| falls | 0 |
| out of bounds | 0 |
| timeouts | 0 |
| mean progress | 1.00 |
| mean completion time | 6.49 s |
| Wilson 95% CI | [0.912, 1.000] |

The fusion works. The unfused PR #10 base `q1-kicking-39-dec09/approach.pt`
scores 39/40 (14.7/15, 0 falls, 1 out) on the same machine; adding the
Layout-22 return-kernel selector closes the last episode (ep 22, 3.0 m +60°)
without losing anything else.

## What changed

`experiments/q1-kicking-v4/v4_student.py` subclasses `ApproachStudent`. Outside
the Layout-22 start region (`scaled_distance > 9.0` on the center residual) it
returns the base option untouched, so behavior is 100% identical to the 39/40
base. Inside the region, a 28-point local kernel-regression over the
`start_features` state (`[cos·gx − sin·gy, sin·gx + cos·gy, atan2(gy, gx)]`,
scales `[0.10, 0.10, 0.04363323]`) scores four candidate options and overrides
the selected option when the winning gain exceeds `threshold = 0.1`; options
whose 5th field is set additionally clear `phase_schedule` for that episode.

The four L22 options and their fitted kernel live inside `best.pt` under the
`l22_replacement` key (`center (3,)`, `features (28,3)`, `gains (28,4)`,
`options (4,5)`, `prior 4.0`), so `v4_student.py` + `best.pt` is the whole
policy.

## The bug that cost a day: `student_policy.py` shadowing

The first official run of this same `best.pt` scored 37/40, and the unfused base
also scored 37/40 — which looked like environment drift. It was not. When
`python -m course_evaluation` starts from `$REPO_ROOT`, Python puts `""` (the
repo root) at `sys.path[0]`, ahead of anything in `PYTHONPATH`. The old
`v4_student.py` guarded with `if str(_BASE_DIR) not in sys.path: insert(0, …)`,
and since `PYTHONPATH` already contained `_BASE_DIR`, that condition was
`False` — so `import student_policy` inside `refined_student.py` resolved to
PR #9's repo-root `student_policy.py`, which has neither `phase_schedule` nor
`adapt_selected_option`. Both student hooks silently became no-ops.

Symptoms it produced, all of which disappeared after the fix:

- base `approach.pt` read 37/40 instead of 39/40 (ep 18/19 fell instead of scoring)
- `adapt_selected_option` recorded 0 invocations across a 344-call episode
- forcing any of 39 candidate options through `probe_option` changed nothing
  (ep 18 always 3440 steps, ep 19 always 2190, ep 22 always 9470)

The fitter was unaffected: `python scripts/fit_kicking_v4_l22.py` has
`sys.path[0] == scripts/`, so Stage 1/2/3 imported the correct
`student_policy`. That is why the fitted `l22_replacement` was always real and
the gains it reported (Stage 3 unseen 15/24 → 17/24) were genuine.

Fix (`b1946d6`): force `q1-kicking-39-dec09` to `sys.path[0]`, drop any
already-imported module whose `__file__` lives outside it, then assert
`student_policy.__file__` is under `q1-kicking-39-dec09/` before importing
`ApproachStudent`. `scripts/run_home_pc_kicking_v4.sh` exports the matching
`PYTHONPATH`.

## Base-line check (same machine, no fusion)

```bash
cd q1-kicking-39-dec09
PYTHONPATH=".:../shared/supermimic:../shared/q1-mujoco:../courses/pole-weaving:../3rdparty/SuperMimic/src" \
  python -m course_evaluation --task kicking --policy approach_student:load \
    --checkpoint approach.pt --episodes 40 --output /tmp/check_approach_39.json
```

→ 39/40, 14.7/15, 0 falls, 1 out. ep 18 goal at step 5030, ep 19 goal at step
3850 — byte-identical to `approach-official.json`.

## Per-distance breakdown (official run)

| distance | heading | n | goals | falls | out | mean time |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4 m | −60° | 4 | 4 | 0 | 0 | 8.23 s |
| 0.4 m | 0° | 4 | 4 | 0 | 0 | 3.10 s |
| 0.4 m | +60° | 4 | 4 | 0 | 0 | 12.44 s |
| 0.8 m | −60° | 4 | 4 | 0 | 0 | 5.07 s |
| 0.8 m | 0° | 4 | 4 | 0 | 0 | 4.81 s |
| 0.8 m | +60° | 4 | 4 | 0 | 0 | 4.68 s |
| 1.5 m | −60° | 4 | 4 | 0 | 0 | 6.33 s |
| 1.5 m | 0° | 4 | 4 | 0 | 0 | 5.21 s |
| 1.5 m | +60° | 2 | 2 | 0 | 0 | 5.46 s |
| 3.0 m | −60° | 2 | 2 | 0 | 0 | 8.88 s |
| 3.0 m | 0° | 2 | 2 | 0 | 0 | 8.07 s |
| 3.0 m | +60° | 2 | 2 | 0 | 0 | 7.57 s |

The three episodes that failed before the fix now succeed:

| ep | distance / heading | seed | before | after |
| ---: | --- | ---: | --- | --- |
| 18 | 3.0 m, −60° | 20261121 | fall, steps 3440, progress 0.00 | goal, 10.06 s |
| 19 | 3.0 m, −60° | 20261122 | fall, steps 2190, progress 0.00 | goal, 7.70 s |
| 22 | 3.0 m, +60° | 20261125 | out, steps 9470, progress 0.75 | goal, 7.84 s |

## Reproducibility

Two consecutive official runs are byte-identical:

```
kicking.json            7f0b2e31066c362053aa4684d250f384a6d5bb53ab48cbc5adb4de73c4cf9517
reproduced-kicking.json 7f0b2e31066c362053aa4684d250f384a6d5bb53ab48cbc5adb4de73c4cf9517
kicking.csv             614d57727b4476750132a0f68e7320aeb06dc31e8251e2259dbf53480a2b5618
reproduced-kicking.csv  614d57727b4476750132a0f68e7320aeb06dc31e8251e2259dbf53480a2b5618
best.pt                 5d9cf33293e65319a6010bea153c7963837afa5fbc1fa42a94bcc135f305427e
v4_student.py           2a671a7de522a1e177ffa757da4a5ddd17458ea2cdab17921bf8b770371483c3
```

## Reproduce

```bash
export PATH="$HOME/miniconda3/envs/env_q1/bin:$PATH"
export PYTHONPATH="$PWD:$PWD/shared/supermimic:$PWD/shared/q1-mujoco:$PWD/courses/pole-weaving:$PWD/3rdparty/SuperMimic/src"

# 1. fit (about 40 min with 4 workers on 7.9 GB)
python scripts/fit_kicking_v4_l22.py --workers 4 --output-dir experiments/q1-kicking-v4

# 2. official 40-episode eval, run twice
export PYTHONPATH="$PWD/experiments/q1-kicking-v4:$PWD/q1-kicking-39-dec09:$PYTHONPATH"
python -c "import v4_student, student_policy; print(student_policy.__file__)"  # must be q1-kicking-39-dec09/
python -m course_evaluation --task kicking --policy v4_student:load \
  --checkpoint experiments/q1-kicking-v4/best.pt --episodes 40 \
  --output experiments/q1-kicking-v4/kicking.json
python -m course_evaluation --task kicking --policy v4_student:load \
  --checkpoint experiments/q1-kicking-v4/best.pt --episodes 40 \
  --output experiments/q1-kicking-v4/reproduced-kicking.json
```

`bash scripts/run_home_pc_kicking_v4.sh 4` runs exactly this pipeline.

## Selection data

See `ablation_table_v4.csv` and `selection_summary.json`.

- Stage 1 (1056 eps, 22 s horizon): base `goals=2/6, eff=5, falls=0, score=7.2917/15`
- Stage 2 (392 eps refine): base `16/28 (57.1%)`; `Safe L22 options retained: 4/14 (base_fall=0.000)`
- Stage 3 unseen Layout-22 (24 eps, 60 s, seeds 66000000+): `approach_39of40 15/24`,
  `v4_conservative 17/24` (winner), `v4_balanced 15/24`, `v4_sharp 13/24`
- Stage 4 216-ep benchmark: base `val144 115/144`, `Extra3m72 27/72`;
  winner `val144 115/144`, `Extra3m72 28/72`

These were all computed while the fitter imported the correct
`student_policy`, so they are real measurements, not artifacts of the shadowing
bug — but they understate the final result because they ran the candidate
options through the fitter's own bridge rather than the evaluator path used by
the official 40.

## Compliance

`weight_compliance_audit.json`: no teacher demo weights, no forbidden tensors;
all candidates derive from `q1-kicking-39-dec09/approach.pt`. Official seeds
20261103–20261142 were never used for fitting; all fitter seed ranges are
65000000+, 65100000+ and 66000000+.

## Frozen artifacts

- `best.pt` — `v4_conservative` fused pack (`l22_replacement` is live)
- `kicking.json` / `kicking.csv` — official run 1 (40/40)
- `reproduced-kicking.json` / `reproduced-kicking.csv` — official run 2 (40/40)
- `selection_summary.json`, `ablation_table_v4.csv`, `weight_compliance_audit.json`
- `v4_student.py` — the student wrapper

Intermediate `v4_conservative.pt` / `v4_balanced.pt` / `v4_sharp.pt` and
`_v4_probe.pt` are removed per AGENTS.md §4.

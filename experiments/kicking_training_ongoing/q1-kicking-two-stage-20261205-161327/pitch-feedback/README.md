# Kicking with pitch feedback

The frozen `feedback-pitch-less` Actor scored **9 goals in 40 episodes and 3.84375/15** on the teacher's kicking assessment. It scored one more goal and fell twice more than the instructor. The second candidate scored four goals.

| Frozen policy | Goals in 40 | Effective kicks | Falls | Score out of 15 |
| --- | ---: | ---: | ---: | ---: |
| Instructor | 8 | 9 | 13 | 3.46875 |
| Reduced pitch feedback | 9 | 10 | 15 | 3.84375 |
| Reduced tilt and increased angular-rate feedback | 4 | 9 | 15 | 2.28125 |

The reports include every perturbed start and its outcome. [Instructor report](../milestone-2000/kicking.json) · [Reduced pitch feedback](kicking.json) · [Separate tilt and rate settings](rate-up/kicking.json)

## How the Actors were selected

Both policies start from the instructor's `model_17800.pth`. A four-candidate search tested small changes to how the Actor weights body tilt and angular rate. Each simulation ran from its perturbed stationary start until termination or the 60-second horizon. The selected Actor reduced its response to both pitch channels by 1.81%. On 24 paired training starts it scored 6 upright goals, made 11 contacts and fell 7 times. The instructor recorded 5 goals, 9 contacts and 9 falls. [Training results](training-selection.json)

A second search varied the two channels separately. Its winner, `pitch-component-rate-up`, decreased the tilt gain by 1.19% and increased the angular-rate gain by 1.19%. It scored 8 upright goals on 48 training starts against the instructor's 5, with two more contacts and the same number of falls. Both Actors were frozen before their development and official assessments. Each uses the original 79 observation channels, 50-frame history, joint controls and course physics. [Second training search](rate-up/training-selection.json)

## Fresh MuJoCo starts

Each row uses 120 distinct starts with the course layout frequencies. Every candidate episode shares its initial conditions with that row's instructor episode. The two rows use different seeds. Intervals are paired bootstrap estimates stratified by layout.

| Candidate and instructor | Upright goals | Ball contacts | Falls | Goal-rate difference, 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Reduced pitch feedback | 21 vs 17 | 46 vs 49 | 45 vs 46 | +3.3 pp (−1.7 to +8.3) |
| Reduced tilt and increased angular-rate feedback | 19 vs 17 | 47 vs 46 | 40 vs 42 | +1.7 pp (−1.7 to +5.0) |

In the first row, eight instructor misses became goals and four instructor goals were lost. In the second, four misses became goals and two goals were lost. Both intervals include zero. [Reduced pitch feedback](development-120.json) · [Separate tilt and rate settings](rate-up/development-120.json)

At the round-2,000 stopping point the trainer had accepted zero Actor updates. The two independent searches produced experimental checkpoints. On the trainer's fixed 22 starts they scored 7 and 4 upright goals respectively, with 9 falls each. The instructor had 6 goals and 8 falls. Stage one requires seven additional upright goals on both the fixed 22 and a fresh 24, with contacts maintained and falls no higher. The instructor remains the training incumbent. [Training milestone](../milestone-2000/summary.json)

## Rebuild the checkpoints

From the repository root in the course Linux environment, with the SuperMimic submodule and instructor file installed, run

```sh
report=experiments/kicking_training_ongoing/q1-kicking-two-stage-20261205-161327/pitch-feedback
teacher=shared/supermimic/expert/checkpoints/model_17800.pth
export PYTHONPATH=shared/supermimic:shared/q1-mujoco:courses/pole-weaving:3rdparty/SuperMimic/src
python "$report/rebuild_actor.py" "$teacher" pitch-feedback.pt
python "$report/rebuild_actor.py" "$teacher" rate-up.pt --variant pitch-component-rate-up
```

The rebuild verifies the teacher file and every Actor tensor. In the course environment with Python 3.11 and PyTorch 2.9.0 it reproduces the exact graded files.

| Output | SHA-256 |
| --- | --- |
| `pitch-feedback.pt` | `dbff97247ba809b765dab85e26ba1961e9219bc9dabc5f506ec1f41bdaac82b0` |
| `rate-up.pt` | `031b2d6d73c1f13a29025ac4470a1dc14c76056ce197174ea0272a3605b6d319` |

The 40-case assessments use instructor revision `a16664cc2ff785dac42943b9ce3b55958f51cd3d` and protocol `q1-course-evaluation-v3`, with up to 5 cm of position jitter and 5 degrees of yaw jitter. The 40 cases were used only to report the frozen policies' scores. The checkpoint path in each published report is portable.

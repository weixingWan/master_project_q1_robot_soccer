# Why the protected Actor scored 3/12 at 0.8 m

All 12 replays matched every one of the 23 archived episode fields. This includes each recorded perturbation, first contact, completion time, progress, and terminal state. The confirmed episode score was three goals. These reporting-only traces use the original 25/40 checkpoint and were excluded from all training and candidate selection.

| Initial heading | Goals | Foot contacts | Miss outcomes | First release on the misses |
|---|---:|---:|---|---|
| -60° | 1/4 | 4/4 | 2 out, 1 fall | 2 inside, 1 wide |
| +0° | 1/4 | 4/4 | 2 out, 1 fall | 3 weak |
| +60° | 1/4 | 1/4 | 3 time limit | 3 no foot |

Across the nine misses, 3 episodes had no foot contact. In 3 of these the physical camera never contained the ball. The delivered sensor reported it in 1.1%, 1.3%, 0.1% of frames, respectively.

Of the misses with a foot contact, 3 had a first horizontal release below 1 m/s (0.19, 0.51, 0.08 m/s). Another 1 released at or above 1 m/s on a line outside the posts (4.21 m/s). 2 initially released at or above 1 m/s inside the posts and subsequently missed. The episode table includes speed and direction separately.

| Official episode | Heading | Final outcome | First touch (s) | First release (m/s) | Projected goal-line y (m) | Ball physically in view until touch/end |
|---:|---:|---|---:|---:|---:|---:|
| 6 | -60° | out | 1.958 | 3.87 | 1.27 | 67.3% |
| 7 | -60° | goal | 1.602 | 6.37 | 1.13 | 58.0% |
| 8 | +0° | out | 1.442 | 0.19 | — | 57.5% |
| 9 | +0° | goal | 1.570 | 0.16 | 17.40 | 50.6% |
| 10 | +60° | time limit | — | — | — | 0.0% |
| 11 | +60° | time limit | — | — | — | 0.0% |
| 30 | -60° | fall | 1.934 | 6.89 | 0.02 | 61.9% |
| 31 | -60° | out | 1.564 | 4.21 | 2.40 | 55.7% |
| 32 | +0° | fall | 1.492 | 0.51 | — | 54.7% |
| 33 | +0° | out | 1.540 | 0.08 | — | 50.6% |
| 34 | +60° | goal | 1.710 | 1.36 | -0.55 | 0.0% |
| 35 | +60° | time limit | — | — | — | 0.0% |

Episode 6 initially projected 1.27 m from center and crossed at +1.77 m, outside the 1.30 m post. Episode 30 crossed at −0.13 m, then the robot fell about 0.20 s later. The course requires 50 consecutive control checks in the goal, about one second. Episode 9 scored on its second contact bout after a weak first release. Episode 34 made a scoring contact despite zero physical in-cone frames before touching the ball.

The first release uses horizontal velocity sampled about 40 ms after the initial foot-contact bout. An initial straight-line projection counts as wide when it crosses beyond ±1.30 m at the goal. Weak denotes less than 1 m/s solely for this analysis. Ground friction, spin, later robot contact and falls can change the final result.

[Machine-readable measurements and frame definitions](summary.json) · [Original grading report](https://github.com/weixingWan/master_project_q1_robot_soccer/blob/281f9af0c4e6df083b60b2f143ec5325be666cf4/experiments/kicking_training_ongoing/whole-episode-study/course-submission/kicking.json)

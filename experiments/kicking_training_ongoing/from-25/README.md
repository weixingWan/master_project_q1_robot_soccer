# Kicking from the 25-goal checkpoint

The protected student previously scored **25/40 goals and 10.40625/15** on the instructor assessment, including **3/12 at 0.8 m**. Its SHA-256 is `c3fde793f7b8dc39f4c9a48e3bcd90e7452784c58195bf46bfd0bebcb973977c`. The finalist for this study was `goal-projected` (`979239e59b85c5a6a4739f02f26ffbe315b739c2ed067347b0557b25a985f25d`). The finalist scored 24/40 and 10.18750/15 in the instructor assessment. It improved both private goal counts and exceeded the mixed-distance fall limit. The protected 25/40 checkpoint remains available.

## Matched private checks

| Starts | Protected Actor | Finalist | Previously missed goals recovered / previous goals lost | Falls, protected / finalist | Score out of 15, protected / finalist |
|---|---:|---:|---:|---:|---:|
| Qualification across all distances | 13/30 | 16/30 | 6 / 3 | 3 / 1 | 7.6667 / 9.2500 |
| Reserved 0.8 m | 4/24 | 11/24 | 7 / 0 | 1 / 2 | 4.8438 / 8.1250 |
| Reserved course mix | 21/40 | 25/40 | 8 / 4 | 2 / 5 | 9.2188 / 10.2812 |

Every pair had identical actual reset positions, yaw perturbation and sensor seed. All 64 reserved starts used new test seeds. The 40-start course mix repeats the instructor's layout order and applies up to 5 cm positional and 5° yaw perturbation. Student playback, robot dynamics, 60-second horizon and goal verification came from the instructor's `q1-course-evaluation-v3` runner. The protected Actor's private score may differ from its official 25/40 because the perturbations differ. The paired outcomes record every seed gained and lost. [Outcomes](outcomes.json) · [Per-episode records](per-episode.jsonl.gz)

### Reserved 40 by distance

| Initial distance | Protected goals | Finalist goals | Protected falls | Finalist falls |
|---|---:|---:|---:|---:|
| 0.4 m | 9/12 | 8/12 | 0 | 0 |
| 0.8 m | 2/12 | 5/12 | 0 | 2 |
| 1.5 m | 8/10 | 8/10 | 0 | 2 |
| 3.0 m | 2/6 | 4/6 | 2 | 1 |

On the 24 dedicated 0.8 m starts, scores went from 2/8 to 3/8 at −60°, 2/8 to 8/8 straight ahead, and 0/8 to 0/8 at +60°. The range estimate helped most when the camera reliably saw the ball.

## What caused the 0.8 m misses

Each heading accounted for one goal and three misses in the original instructor 3/12. At +60°, all three misses timed out without foot contact while the ball stayed outside the camera's physical cone. Starting straight, the three misses released the ball at only 0.19, 0.51 and 0.08 m/s on their first strikes. The straight-ahead goal also started weakly, so follow-through mattered. At −60°, one miss shot wide, another initially aimed just inside the post and crossed outside at +1.77 m. The third actually crossed between the posts at −0.13 m, but the robot fell about 0.20 seconds later, before the instructor's one-second goal confirmation. All 23 graded fields matched the original report on all 12 replays. [Original-seed diagnosis](contact/official-parent-diagnosis/brief.md)

On 36 new, balanced 0.8 m starts, the protected Actor made 27 foot contacts and 26 effective kicks. Only one scored. Nine misses never made foot contact, 15 went out after a touch, six timed out after contact and five ended in a fall after contact. Only four first releases projected through the posts.

- **−60°**. All 12 starts made contact. The median first release was fast at 4.92 m/s and pointed 23.7° to one side of the goal. At one ball site a knee hit the ball before the foot on five of six starts.
- **0°**. All 12 made contact and none scored. At one ball site the median release was only 0.16 m/s despite the robot seeing the ball on 78% of control frames.
- **+60°**. Only three of 12 reached the ball. In all four detailed optical replays the ball stayed below the camera's vertical field until contact or termination.

In a paired physical check, moving the robot from 0.8 to 1.5 m with the same 12 perturbations increased goals from 1 to 7 with ten foot contacts at both distances. Median first touch moved from 1.905 to 3.045 s, and median absolute release-angle error dropped from 14.2° to 7.3°. This identifies the combined effect of starting distance and run-up. The measured sight and impact changes help explain how it happened. [First-strike figure](contact/first-strikes.png) · [Physics traces](contact/report.md) · [Optical replay](contact/camera-audit.json)

## Training evidence

- A launch controller trained on paired episode outcomes adjusted the time the robot gave itself to settle using the sensed direction to goal. It scored 9/18 on independent 0.8 m starts versus 3/18 for the protected Actor with 14 contacts each. The finalist in that comparison fell once versus three times. A separate 24-layout check favored the protected Actor, 15/24 to 11/24. In three traced recoveries the kicking foot stayed the same and its first strike sent the ball much closer to the center of goal. [Timing fits and traces](skill/training-recovered-flights.json)
- A physical waist-steering reference corrected the close-range camera blind spot. On ten matched +60° starts it raised ball contact from 1/10 to 10/10 and scored 7/10 versus 0/10. On a separate balanced panel it scored 15/24 versus 12/24. Those figures used a research controller. Student checkpoints fitted to imitate its actions were assessed separately through standard playback. [Reference and deployment results](contact/report.md)
- Training also searched visible-ball aim points, calibrated launch strength, fitted camera corrections and tested foot placement, foot-face yaw and short action corrections around first contact. On 30 difficult training starts a simulator search converted eight previously missed shots into verified goals. Imitating these eight corrections alone scored at most 1/12 in a separate training screen. Changing impact actions generally improved contact counts more readily than goals. [Motor experiments](native-optimization/summary.json) · [Corrected action fit](counterfactual/fit-30/fit.json)
- Eight full corrective trajectories from five distinct recovered training starts were preserved, including actions, observations and physics traces. These are separate from the eight counterfactual rescues above. [Trajectory manifest](skill/recovered-training/manifest.json)

A second launch controller estimated how far ahead the ball lay by projecting delayed ball sightings along the sensed direction to goal. It scored 8/18 versus 4/18 at 0.8 m on a new set of starts and 16/30 versus 13/30 on the common mixed qualification panel, with one versus three falls. It changed the existing launch timing only when several sightings supported the range estimate. [Training fit](skill/goal-projected-fit.json) · [Independent 0.8 m check](skill/projection-screen.json)

The common 30-start qualification panel contained 12 starts at 0.8 m and 18 at other distances. A single standard student checkpoint was frozen by hash before opening the two reserved candidate panels. Model selection used verified goals, whole-panel goal count and falls. [Selection rule](selection-protocol.md) · [Frozen finalist](finalist.json)

## Replaying the checks

Use the instructor Linux environment and its football-kicking import paths at course revision `a16664cc2ff785dac42943b9ce3b55958f51cd3d`. The scripts use the standard MuJoCo CPU playback. The published copy stores the selected network at `candidate/actor.pt`. Its weight tensors load strictly into the instructor student network. From this study folder, run

```bash
python review.py focus independent-replay candidate/actor.pt
python review.py course-mix independent-replay candidate/actor.pt
```

[Additional per-episode training and diagnosis records](related-episodes.jsonl.gz) are also available. The enclosed archives contain the actual goal demonstrations and the failed attempts used for the contact-correction fit. The files in each archive use the same directory names as the fitting scripts. The methods reference the previous study as `../kicking-full-goal-20261206` under the Linux training logs. [Full corrective trajectories](archives/verified-timing-trajectories.tar.gz) · [Waist-steering demonstrations](archives/camera-steering-training.tar.gz) · [Contact-correction training](archives/contact-correction-training.tar.gz)
The original 0.8 m course episodes were also replayed for diagnosis using the protected checkpoint. [Original-seed replay](contact/official-parent-diagnosis/brief.md)
The mixed-distance fall count exceeded the predeclared limit. Because verified goal counts improved on both private panels, the frozen Actor also received a supplementary instructor assessment for reporting. Its weights stayed fixed.

### Instructor assessment by starting distance

| Distance | Protected goals | Finalist goals | Protected falls | Finalist falls |
|---|---:|---:|---:|---:|
| 0.4 m | 10/12 | 9/12 | 0 | 1 |
| 0.8 m | 3/12 | 6/12 | 2 | 2 |
| 1.5 m | 7/10 | 5/10 | 2 | 3 |
| 3 m | 5/6 | 4/6 | 0 | 2 |

The frozen finalist also ran the original instructor assessment, scoring **24/40 and 10.18750/15**. [Official JSON](official/kicking.json) · [Official CSV](official/kicking.csv)

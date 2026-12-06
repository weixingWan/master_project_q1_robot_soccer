# Recovery training from the 25/40 kicking Actor

The phase-conditioned student scored **14/24** on its independent all-layout development draw. The protected Actor scored **10/24** on the same starts. Both made foot contact in 21 starts. Falls fell from four to two. Seven new goals and three lost goals account for the difference. At 0.8 m the student scored 2/6 and the parent 1/6. Both missed the two 0.8 m +60° starts. [Student checkpoint](retry-phase-soft.pt) · [Paired episodes and results](matched-results.json)

Training used 556 archived scoring episodes, with 90 containing separate bouts of foot–ball contact. The fit supervised the actions between the first and later contact and anchored normal gait to the protected student. Four variants ran on 24 private training starts. The selected total-goals candidate scored 12/24 versus 8/24 there, with two falls versus seven. It strict-loads as a single course Actor. [Fit and checkpoint hashes](supervised-fit.json)

## Did the robot recover for a second try?

On the independent draw, the student scored three goals after a weak first touch and a later contact. The parent scored one this way. Physics-rate replay found **zero scoring reapproaches for either** under the stronger diagnostic requiring 0.50 s clear of contact, at least 0.10 m separation beyond both endpoint distances and a 0.20 m/s velocity change at recontact. A second student selected for the contact-count test scored 9/24, with zero qualifying second-try goals. [Physics-rate replay](strict-check.json)

I replayed 13 selected training starts with identical observations through the parent's first contact, then switched to the phase-conditioned student. That switch rescued none of the five incumbent misses and lost one of eight existing goals. Executing the student from reset earned 11 goals on those same starts. The independent score improvement cannot be attributed to a post-contact switch. [Matched intervention](causal/summary.json)

I also ran six post-contact alternatives on eight weak-contact training failures. One changed a previously out-of-bounds 0.8 m episode to a verified goal in 21.82 s. The first 81 observation frames were identical. The robot touched at 1.532 and 2.014 s. A standard student distilled from this rescue tied its parent 14/24 on a separate fresh draw, with one additional goal, one lost, and two falls versus three. The matched rescue and corresponding complete trajectory remain available for future training. [Native rescue](matched/16200500/search.json) · [Corrective trajectory](matched/16200500/rescued.npz) · [Distilled fit](online-fit.json)

## How much genuine recovery data exists?

Of the 2,910 perturbed goals used at training bootstrap, 104 contained a scoring reapproach meeting the physical thresholds on logged control frames. I counted 3,389 archived training trajectories across 3,099 initial seeds after including later verified collections. The pooled archive contains 124 qualifying trajectories on 113 distinct initial seeds. The table gives trajectory counts by initial distance. [Full inventory with seed, layout, source file and strike measurements](all-training-recoveries.json)

| Initial distance | Qualifying trajectories | Distinct starts | Additional trajectories beyond the 556-episode fit | Additional distinct starts |
|---|---:|---:|---:|---:|
| 0.4 m | 100 | 92 | 61 | 53 |
| 0.8 m | 17 | 17 | 7 | 7 |
| 1.5 m | 7 | 4 | 6 | 3 |
| 3.0 m | 0 | 0 | 0 | 0 |

All seven additional 0.8 m examples were on layout 6, with heading −60°. The larger archive contributed no further 0.8 m +60° examples. I fitted a small head with equal weight per represented layout, at most eight distinct starts per layout, and anchors on the incumbent's approach. It used 41 episodes and lowered whole-seed held-out action RMSE from 0.0437 to 0.0372. [Balanced fit](balanced-fit.json)

On 24 new starts emphasizing those approach angles, the balanced student scored **5/24** and the protected Actor **10/24**. It gained one goal and lost six. Its falls fell from six to three. On the 12 targeted −60° starts at 0.8 m and 1.5 m, it scored 2/12 against 5/12. Lower imitation error and fewer falls did not improve scoring in this comparison. [Targeted matched results](matched-results.json)

All four private draws use the course's standard perturbations and complete native episodes. None is an official assessment. The original 25/40 remains the baseline for the separate course qualification.

## Additional targeted collection

The launch-search Actor completed 48 fresh hash-training starts. It scored 11/16 at 0.8 m +60°, 10/16 on the other 0.8 m headings and 7/16 at 3 m. It contacted the ball in 47/48 starts and fell in 11. Two episodes had separate contact bouts at least 0.30 s apart. Neither reached the 0.50 s release threshold, so the collection yielded zero qualifying second-try trajectories. The original per-start instructor results and diagnostics remain available. [Collection summary](targeted/summary.json) · [48-episode plan](targeted/protocol.json) · [Episode records](targeted/episodes)

### First strike and reachable misses

All 48 targeted starts reproduced their instructor result exactly. Of 28 goals, 26 crossed the line before a second foot-contact bout using 0.10 s as the separation threshold. With a 0.30 s threshold, 27 did. In the first 40 ms after release, scoring kicks had a median speed of 6.32 m/s and a median absolute heading error of 3.87° from the center of the goal. The corresponding medians were 3.76 m/s and 22.24° for eight out-of-bounds endings, and 2.98 m/s and 10.98° for eleven falls.

Five of the 20 unsuccessful episodes presented a nearby, slowly rolling ball after the first release. The definition required an upright robot within 1 m, a ball moving at most 0.75 m/s in play, and 0.20 s continuously meeting both conditions starting at least 0.50 s after release. All five balls were rolling above 0.20 m/s. One other failure never contacted the ball. Three opportunities preceded any later brief contact. These measurements favor prioritizing first-strike accuracy and balance on this draw. They do not establish the causal difficulty of training an intercept policy. [First-release measurements and threshold sensitivity](targeted/first_strike_opportunities.json)

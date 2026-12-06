# Portable first-strike approach training from the frozen challenger

All candidates start from Actor b9736b637fc232cb95c7b428d1f5022c1dd11c36f7f1bcb22fbff6a09b6acd79. The training and checks here use private hash-training starts with the course perturbations and unmodified native dynamics. A first-strike goal requires a verified crossing before a second foot-contact bout separated by at least 0.10 s. The episode summaries also include a 0.30 s sensitivity check.

## Swing timing and contact position

The first fit matched nine weak or misdirected opening releases from 36 fresh starting-Actor episodes to successful first strikes from a 234-trajectory training library. It matched the kicking foot, body-relative foot-to-ball displacement, swing velocity, joint phase and local goal direction. A ridge output correction advanced or retarded the original leg command along its own trajectory. Other variants also adjusted the transverse command. All decoder layers except the final output matrix and bias stayed identical.

A second fit replayed the original 25-goal gait on 11 identical starts where the starting Actor had missed a first-strike goal at 0.4 or 1.5 m. The original rescued seven, five at 0.4 m and two at 1.5 m. Two portable students learned from the rescued foot path. Further replay identified the actual contact patch on the scoring foot. Passive 3-D measurements matched the original first contact exactly and reproduced every saved starting-Actor control observation through the comparison window. A further student learned bounded joint corrections from the patch discrepancy and the local MuJoCo Jacobian. Geometry supplied the training labels. The deployed student uses its ordinary observation history.

| Training-only check | Starting Actor | Swing drive | Contact surface |
|---|---:|---:|---:|
| First-strike goals on the 16-start screen | 10 | 9 | 9 |
| All verified goals on the 16 | 10 | 10 | 10 |
| First-strike goals on the separate 32 | 20 | 12 | 8 |
| All verified goals on the 32 | 22 | 15 | 9 |
| Falls on the 32 | 0 | 8 | 13 |

The 32-start check ruled out both output modifications. The swing drive put 19 opening releases on target compared with 20 for the starting Actor, despite losing eight first-strike goals. The complete episode exposed its balance regression.

## Handback after an unsuccessful initial search

The starting Actor contains a dedicated search pair in encoder rows 113 and 23. Their latent output columns are equal and opposite. Encoder rows 189 and 793 have exactly the same weights and bias, implementing the same padding-clock sample. Combining the downstream weights of those duplicate inputs frees one first-layer feature without approximate pruning. The new feature subtracts a nonnegative quantity from both search logits, which can only decrease the search gate. It reads historical gravity, yaw rate, leg and waist motion, and delivered ball visibility. The original decoder and encoder output weights are bit-identical.

Three of the seven matched rescues contained a material late blind-search command. On the archived starting-Actor histories, from 0.76 to 1.04 s with no sighting, the stronger fit reduced its mean search gate from 0.160 to 0.056. Mean absolute change to raw waist commands was 0.071. On confirmed 0.8 m +60° frames the corresponding waist change was 0.00009. On confirmed 3 m +60° frames it was below 0.000001. [Compiled-model verification](handback-verification.json)

Timing constrains this intervention. The two recorded 0.8 m +60° approaches received their third distinct sighting at 0.90 s. All four 0.4 m +60° attempts remained blind through 1.1 s. For the three short-range matched rescues the winning and missed trajectories' contact-patch positions already differed by 4.0–8.5 cm at 0.82 s. [Camera timings](early-camera.json) · [Matched foot geometry](scan-handoff-geometry.json) · [Matched episode results](results.json)

| Fresh handback screen | First-strike goals | All goals | Falls | 0.4 m +60° contacts | 0.8 m +60° goals | 3 m +60° goals |
|---|---:|---:|---:|---:|---:|---:|
| Starting Actor | 14/24 | 15/24 | 0 | 0/4 | 2/4 | 4/4 |
| Gentle inhibition | 14/24 | 14/24 | 2 | 0/4 | 3/4 | 3/4 |
| Stronger inhibition | 15/24 | 15/24 | 3 | 0/4 | 3/4 | 3/4 |

Both variants reached the ball on all four 0.8 m and all four 3 m +60° starts. The stronger variant lost one established first-strike goal and rescued two across the 24, while all three of its falls occurred before contact on the four 0.4 m +60° starts. The studied handback did not restore the short-range gait. The starting Actor remains the preferred checkpoint from this work.

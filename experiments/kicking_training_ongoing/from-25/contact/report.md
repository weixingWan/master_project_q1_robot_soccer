# Why the frozen 25-goal Actor misses at 0.8 m

On 36 fresh, balanced 0.8 m starts, the frozen Actor made **27 foot contacts and 26 effective kicks but only one verified goal**. The earlier 3/12 from the instructor and 3/12 from a second draw are separate measurements. This panel had six independent perturbations for each heading and ball site. It used checkpoint `c3fde793f7b8dc39f4c9a48e3bcd90e7452784c58195bf46bfd0bebcb973977c`, the original instructor episode and original default playback. These seeds were reserved for diagnosis.

| Initial heading | Ball site | Foot contacts | Goals | What happened |
|---|---|---:|---:|---|
| −60° | (−1, 0) | 6/6 | 1/6 | Median first-release speed 4.36 m/s and signed error +17°. A knee contacted the ball before the foot on five starts. |
| −60° | (1, 1) | 6/6 | 0/6 | Median speed 4.91 m/s and signed error +26.5°. Five shots ended out of bounds. |
| 0° | (−1, 0) | 6/6 | 0/6 | Median speed 1.59 m/s and signed error −15°. Four episodes ended out. |
| 0° | (1, 1) | 6/6 | 0/6 | Median speed 0.16 m/s. The median episode reported visible ball observations on 78% of control frames. |
| +60° | (−1, 0) | 3/6 | 0/6 | Three falls, two time limits and one out. Median camera sighting fraction was 1.4%. |
| +60° | (1, 1) | 0/6 | 0/6 | All six timed out. Median camera sighting fraction was 0.8%. |

Of the 35 misses, nine never made foot contact. Fifteen went out after touching, six timed out after touching, and five fell after touching. Only four of the 27 first foot-contact bouts released the ball at a velocity that projected through the goal mouth. The release calculation used the horizontal ball velocity within 40 ms of the last substep in the bout, before another bout. The projection is a directional measurement; flight, ground interactions and later impacts determine the actual crossing. Two balls initially headed inside the posts but eventually crossed outside at y = +1.55 and +1.66 m. The instructor's aperture is ±1.30 m.

The first 12 seeds also ran from 1.5 m with identical initial heading, ball location, yaw jitter and reset RNG. Each distance produced ten foot contacts. Moving the initial robot back 0.7 m changed **1/12 verified goals to 7/12**. Seven earlier misses became goals and one earlier goal was lost. Median first-touch time changed from 1.905 to 3.045 s. Median absolute first-release direction error changed from 14.2° to 7.3°. This is evidence that physical run-up and contact timing matter; it does not isolate a single joint or prove that a backward gait will work.

In the first 12 optical-cone replays, **all four +60° cases had zero in-cone frames before first touch or termination**. The ball was outside the torso camera's ±29° vertical field throughout. At the (1,1) site it could stay horizontally aligned and still be too low to see. Sparse positive observations remain possible because the physical camera model occasionally reports an off-cone ball. A continuous global shot-angle offset would also have opposite effects on the two observed wide-shot directions. Improvements should be judged separately on near-blind acquisition, weak first strikes and fast lateral misses, alongside full-episode goals.

Six complete traced episodes matched every field of uninstrumented instructor reruns. The 12 additional optical replays also matched all graded fields. The observer copied existing state and consumed no sensor randomness. [Per-episode impact measurements](impact-analysis.json) · [Optical-cone replay](camera-audit.json)

## Testing active gaze under the original physics

A causal reference used the standard Actor for all 22 actions, then adjusted its waist-yaw request during sustained sight loss if the sensed goal lay to the right. It waited until the 28-frame joint-velocity history showed that launch was underway. On 18 new matched starts it scored **10/18 versus 2/18**, made 18 versus 9 foot contacts and fell zero versus three times. The panel deliberately included ten +60° starts and eight other starts.

| +60° outcome on the same ten starts | Frozen Actor | With waist steering |
|---|---:|---:|
| Physical camera cone includes the ball, first 2 s | 0.0% | 56.4% |
| Delivered observation shows the ball, first 2 s | 0.8% | 50.8% |
| Median time to first reported sighting | 3.21 s | 0.84 s |
| Foot contact | 1/10 | 10/10 |
| Verified goal | 0/10 | 7/10 |
| Falls | 2/10 | 0/10 |

This intervention changed the robot's commanded movement using its legal goal sensor. The resulting trajectories brought the ball back into the camera's vertical and horizontal field. Only a standard trained Actor can enter the instructor's official assessment. [Protocol](gaze/protocol.json) · [Paired outcomes](gaze/summary.json)

## Training a standard Actor from the gaze examples

The reference controller generated 12 instructor-verified scoring episodes from 24 new training-split attempts. All four near +60° starts scored. The fit used these 12 full trajectories and 78 archived goal trajectories, reserving complete starts for validation. A scikit-learn ridge fit changed the single waist-yaw output row of the 25/40 Actor. All other output rows and model parameters matched the original exactly. The resulting checkpoint loads through the instructor's standard playback.

Compared with the first offline waist fit, the new fit reduced held-out waist action RMSE from 0.258 to 0.218 during active steering and from 0.090 to 0.083 on the newly collected trajectories. Historical-frame RMSE increased from 0.094 to 0.100. Goal counts require native episode tests. [Training collection](training/manifest.json) · [Fit results](onpolicy-fit.json) · [Standard Actor fitting script](fit_onpolicy.py)

On the shared 30-start qualification panel, the portable on-policy fit scored on all four near +60° starts, improving from zero. It also fell seven times on the other eight near starts. Across all 30 starts it gained five goals and lost eight, scoring **10/30** versus the original's **13/30** with **14 versus three falls**. The 25/40 checkpoint remains preferable to this version. [Qualification results](../review/qualify/onpolicy-waist/summary.json) · [Frozen model on matching starts](../review/qualify/frozen/summary.json)

To check the effect of the direct gaze controller across distances, a second paired panel included one new validation perturbation at each of the instructor's 24 layouts. It achieved **15/24 goals versus 12/24**, improving the mean course score from **8.85 to 10.52/15**. It gained seven goals and lost four. Contacts rose from 21 to 23 and falls from two to four. Both near +60° timeouts became goals, while both 3 m +60° goals became falls. [Balanced paired validation](gaze-balanced/summary.json)

A second portable fit used eight further verified close-right goals from ten new training starts. It reserved four penultimate neurons to recognize two site-dependent approach conditions through lawful policy features. It fit the original 22 actions on the remaining features to preserve the behavior carried by the reserved neurons. Training labels requested the bounded direct waist command only on near +60° approaches before three seconds. On held-out trajectories, its active waist error was 0.097 versus a target RMS of 0.341. Its off-target waist error was 0.027 and its other-joint error was 0.0016. [Goal collection](training-near-right/manifest.json) · [Fit](near-gate-fit.json)

The second fit made foot contact on **12/12 versus 10/12** training-screen starts, produced **11 versus eight** effective kicks, and reduced falls from four to two. Both policies scored **1/12**, and eight attempts from the new Actor went out. The new fit missed the screening condition of improving both the goal count and mean score. [Training-screen episode results](../review/aim-train/near-gate/summary.json)

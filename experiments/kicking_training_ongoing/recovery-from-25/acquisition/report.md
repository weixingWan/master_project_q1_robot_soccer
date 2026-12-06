# Close-right ball acquisition from the 25-goal Actor

The portable nominee is `ranged-reach.pt`, SHA-256 `798146afb8d39cbaf29d7877a9fb6407dcb81a6885f418e03458ac7c3c005ca4`. It strict-loads in the instructor's unmodified student playback. Every decoder weight matches the protected Actor. The frozen 25-goal Actor stayed at SHA-256 `c3fde793f7b8dc39f4c9a48e3bcd90e7452784c58195bf46bfd0bebcb973977c`.

On 36 new training-partition perturbations the nominee scored **23/36 verified goals**, compared with **19/36** on the same starts for the protected Actor. It rescued ten goals, lost six and increased the mean instructor score from 8.85 to 10.59/15. These draws intentionally emphasize the problem headings. The independent common validation and instructor assessment belong to the main run.

| Matched 36-start confirmation | Protected goals | New goals | Protected → new contacts | Protected → new falls |
|---|---:|---:|---:|---:|
| 0.8 m, +60° | 0/8 | **5/8** | 2 → 8 | 2 → 2 |
| 1.5 m, +60° | 2/2 | 2/2 | 2 → 2 | 0 → 0 |
| 3 m, +60° | 4/8 | 4/8 | 7 → 7 | 1 → 3 |
| Other starts | 13/18 | 12/18 | 17 → 16 | 1 → 1 |

On a separate 16-start screen the nominee scored 6/16 against 3/16, with one fall against two. It reached the ball on all six close +60° starts and scored on two. In the opening two seconds it saw the ball on 207 of 600 control frames across those six starts. The protected Actor saw it on four frames. Reports are in `screen-ranged-reach-matched.json`, `confirm-ranged-reach-matched.json`, and `telemetry-ranged-reach.json`.

The student learned a history-based acquisition signal from the causal waist-steering demonstrations and from the original gait trajectories. The fit included 20,261 training and internal holdout frames from 203 archived training trajectories. We reserved complete seeds for the offline error check. A scikit-learn logistic fit initialized the search detector. Its motor correction was fitted through the protected decoder by matching the waist target while penalizing changes to the other joints. The final fit added 21 distinct delayed-camera delivery positions covering 0.84 seconds. Before three reported sightings, the student may search. After confirmation it tapers the command, with early handback when the estimated range is long. Fresh sight loss can re-enable the search signal. Runtime inputs are ordinary observation history.

In the first 3.2 seconds of the two screened far +60° starts, the range detector flagged 221 of 224 confirmed visual frames. On those frames the original blind-search signal already averaged 0.00052 motor-gain units. The simulator establishes improved close acquisition for the complete Actor. This small trace cannot assign the far goal count to the handback operation alone. Three of the four original far goals were lost; three former misses scored.

The first latent-only fit reached the ball on 8/8 close-right confirmation starts and scored 3/8, but lost two far-right goals and fell twelve times across the 36 episodes. The range-aware nominee fell six times. Delaying the original scan until the preceding support-transfer observation preserved five of eight far goals, but the delayed policy reached only one of six close-right screen starts. A late scan leaves very little time before close contact in this gait.

A separate student explicitly followed short-range lateral ball displacement after three sightings. It also reached the ball on all six close-right screen starts but scored once, fell four times overall, and finished 3/16. This variant did not advance. Of the six falls of the nominated range-aware Actor on the 36, five followed foot contact and one happened before foot contact.

# Whole-opening gait transfer

A return model fitted to the reset goal bearing and distance selects whether to use the complete original 25/40 actor from reset. The native controller computes all 22 actions from live observations for 2.18 s, then blends back to the protected 28/40 actor over 0.44 s. The donor saw the first ball contact in 1.04–1.24 s on its 14 successful first-kick demonstration traces. Six of these had a measured two-second upright follow-through. The other eight traces ended at the teacher’s goal terminal.

Fitting used 14 positive traces and 161 other-layout controls. This selector uses goal range as a field-position cue. It has no seed, layout ID or simulator-state input. Two variants fitted a corrective motor layer using the original actor’s missed approaches and nearby successful 22-joint gait states.

## Demonstration collection

| Actor | Goal / all | Close goals | Close upright first | Close contacts | Close falls | Other goals | 0.8 m +60° goals |
|---|---:|---:|---:|---:|---:|---:|---:|
| original | 10/24 | 7/12 | 6/12 | 12/12 | 2 | 3/12 | 0/2 |
| parent | 7/24 | 0/12 | 0/12 | 3/12 | 2 | 7/12 | 1/2 |

## Matched training screen

| Actor | Goal / all | Close goals | Close upright first | Close contacts | Close falls | Other goals | 0.8 m +60° goals |
|---|---:|---:|---:|---:|---:|---:|---:|
| parent | 2/12 | 0/6 | 0/6 | 1/6 | 1 | 2/6 | 1/2 |
| whole-center | 3/12 | 1/6 | 1/6 | 6/6 | 0 | 2/6 | 1/2 |
| whole-center-full | 4/12 | 2/6 | 2/6 | 6/6 | 1 | 2/6 | 1/2 |
| whole-demo | 4/12 | 2/6 | 2/6 | 6/6 | 0 | 2/6 | 1/2 |

## Independent training check

| Actor | Goal / all | Close goals | Close upright first | Close contacts | Close falls | Other goals | 0.8 m +60° goals |
|---|---:|---:|---:|---:|---:|---:|---:|
| parent | 13/32 | 0/10 | 0/10 | 1/10 | 2 | 13/22 | 2/2 |
| whole-demo | 19/32 | 6/10 | 3/10 | 10/10 | 0 | 13/22 | 2/2 |

The screen reuses five matched passive-branch results per candidate after a native repeat confirmed identical trajectories on a sixth control. The independent check runs each paired episode afresh, including every unselected branch. All starts in this directory belong to the teacher-hash training partition. The common validation, fresh mixed tests and teacher assessment are separate.

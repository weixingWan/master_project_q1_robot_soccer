# Registered temporal ball estimate

The standard history-soft Actor scored 13/24 goals, including 11 first-strike goals, on the independent all-layout training draw. The starting Actor scored 11/24 with 11 first-strike goals. The candidate rescued 3 previous misses and lost 1 previous goals. Falls changed from 3 to 3.

| Standard Actor | Selection goals / 12 | First-strike / 12 | Falls / 12 |
|---|---:|---:|---:|
| folded-full | 6 | 6 | 2 |
| folded-soft | 6 | 6 | 3 |
| history-full | 8 | 7 | 2 |
| history-soft | 10 | 10 | 1 |
| starting | 9 | 9 | 1 |
| temporal-full | 9 | 8 | 1 |
| temporal-soft | 8 | 8 | 0 |

The source was the b973 kicking checkpoint. Training used 285 trajectories, including unsuccessful b973 approaches with the original action as the preservation target. A disjoint set of 54 trajectories provided 451 eligible, visible pre-strike frames for position checks. Mean planar error was 0.399 m in the raw sensor, 0.161 m in the analytic multi-frame estimate, and 0.180 m measured from the deployed Actor’s embedded temporal features. On held inactive frames, the mean position shift was 0.035 m.

The estimator uses local ball observations and visibility, past and current goal coordinates and heading, and measured motion across the student’s 50-frame history. It learns the registered location using the normal encoder’s first two layers. The history-soft Actor also approximates the action-relevant latent change produced by correcting earlier visible frames. Post-contact and hidden examples retain the original motor target during fitting. Inference uses the strict-load standard Actor and the unmodified course playback.

The nominated screening checkpoint is history-soft.pt. SHA-256 is 81ea414008e075fc1f38de693defa4a3b351a7ff21e39bfae313288bc77d6c4f. Full matched results are in paired.json. The encoded-readout audit and fitting metrics are in encoded-readout.json, history-fit.json and fit.json.

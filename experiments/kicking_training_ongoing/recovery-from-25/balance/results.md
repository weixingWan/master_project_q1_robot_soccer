# Balance training from the protected 25/40 Actor

All 24 training starts and 18 screening starts used disjoint hashes from the training partition and the instructor geometry, PD limits, jitter and 60-second terminal rules. Each proposal is a standard strict-load Actor. The parent checkpoint is unchanged.

| Actor | Goals / 18 | 0.8 m / 9 | Falls | Rescued | Lost | Score / 15 |
|---|---:|---:|---:|---:|---:|---:|
| frozen | 7 | 3 | 1 | 0 | 0 | 7.71 |
| guarded | 4 | 1 | 7 | 1 | 4 | 5.28 |
| mpc-full | 2 | 0 | 3 | 0 | 5 | 3.68 |
| mpc-small | 5 | 1 | 4 | 3 | 5 | 5.83 |
| tilt-anticipate | 6 | 2 | 4 | 2 | 3 | 6.81 |
| tilt-anticipate-small | 7 | 1 | 3 | 4 | 4 | 7.64 |

The smaller anticipatory Actor matched the parent on goals. It rescued four outs across the 0.4 m and 1.5 m starts. Two 3 m goals became falls and it lost two 0.8 m goals. It changes decoder.0.weight and decoder.0.bias. The 80 ms tilt predictor reduced the unseen-training-episode prediction MSE from 0.000636 to 0.000135. That forecast improvement did not transfer to higher goals.

The first pilot scored short target-space pulses and fitted the output layer. The subsequent physical search used pulses in raw Actor action coordinates through both the course action clip and individual joint ranges. All 275 unaltered 0.32–0.52 s replays matched every recorded joint and ball position exactly. On 128 windows a tested correction reduced the balance and shot objective by more than 0.04. The guarded output fit used 56 improvements from failed episodes and 3,107 preservation frames. It still lost goals under closed-loop playback.

No balance nominee earned independent qualification on these results. The strongest standard checkpoint by training-screen goal count is tilt-anticipate-small.pt. The complete paired terminal outcomes and first touch times are in matched-training.json.

# Camera-based routing between the two fixed encoders

On 30 fresh hash-training perturbations, the best native route scored **17/30** against **14/30** for the protected Actor and **15/30** for causal-recovery. It missed the predeclared 18-goal threshold for attempting a portable student. Both native routes use one shared, bit-identical decoder and two encoders on the same current observations.

| Native actor or route | 0.4 m | 0.8 m | 1.5 m | 3 m | All | Falls |
|---|---:|---:|---:|---:|---:|---:|
| Protected | 5/7 | 1/9 | 6/7 | 2/7 | 14/30 | 4 |
| Causal-recovery | 4/7 | 4/9 | 6/7 | 1/7 | 15/30 | 4 |
| Current 50-frame camera history | 3/7 | 6/9 | 6/7 | 2/7 | 17/30 | 6 |
| Retain confident early camera estimate | 3/7 | 5/9 | 6/7 | 2/7 | 16/30 | 5 |

All 17 goals from the 50-frame route and all 16 from the early-estimate route crossed before a second foot-contact bout. Bouts are separated by at least 0.30 seconds. The two fixed-actor runs collected ordinary instructor fields only. First-strike counts are unavailable for those two references.

The range fit used 336 training seeds and 67 separate calibration seeds, all from prior training collections. Camera inputs used one observation per 40 ms delivery, with local body motion and camera sight age. The initial distance category was correctly classified on 97.8% of early calibration frames with at least five measurements. With zero recent sightings the 90th percentile of the absolute current-range error was 2.88 m. During blindness the router used a relative goal-bearing search prior. The camera model excluded absolute field position, absolute heading and reference IDs.

The 50-frame route rescued four goals and lost two relative to causal-recovery. At 0.4 m and 0.8 m its first-second challenger weights averaged 0.55 and 0.62, respectively. The distinction visible in well-observed frames therefore did not reliably separate these two approaches during launch. A selector given true starting distance and fixed to the proposed distance rule would have reached 16/30 on these starts. No candidate advanced to a new freeze.

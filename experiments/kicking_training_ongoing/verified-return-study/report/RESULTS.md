# Verified-stroke policy assessment

The frozen stroke policy scored **35/40 and 13.56250/15** on the teacher’s assessment. The protected mid-range actor scored 37/40 and 14.15625/15. Of the new actor’s verified goals, 35 occurred on the first kick and 35 were first-kick goals followed by two more seconds upright.
The protected mid-range actor retains the higher formal score.

The added policy estimates scoring and first-kick outcomes for candidate motions from native training trajectories. It retains the protected actor’s motion when the learned model finds insufficient improvement. Each paired start has identical position and yaw perturbations. Table entries show the protected actor followed by the frozen stroke policy. [Frozen weights and source identities](../candidate/selection.json)

| Cohort | Starts | Goals | Upright first kicks | Falls | Course-formula score |
|---|---:|---:|---:|---:|---:|
| Teacher 40 | 40 | 37 → 35 | 37 → 35 | 1 → 2 | 14.156 → 13.562 |
| Fresh mixed A | 40 | 34 → 37 | 34 → 37 | 2 → 0 | 13.125 → 14.156 |
| Fresh mixed B | 40 | 37 → 39 | 36 → 37 | 2 → 0 | 14.125 → 14.719 |
| Pooled fresh mixed | 80 | 71 → 76 | 70 → 74 | 4 → 0 | 13.625 → 14.438 |
| Validation A | 40 | 38 → 40 | 38 → 39 | 0 → 0 | 14.344 → 15.000 |
| Validation B | 40 | 35 → 37 | 33 → 36 | 1 → 0 | 13.594 → 14.156 |
| Pooled validation | 80 | 73 → 77 | 71 → 75 | 1 → 0 | 13.969 → 14.578 |

The two fresh panels gained 7 paired goals and lost 2. Their hash-test seeds were registered independently of validation and the teacher’s 40. [Paired summaries](paired-results.json) · [Episode records](paired-episodes.jsonl.gz)

The teacher awarded 8.750 points for verified goals and 4.812 from mean progress. Every official field matched the extended native replay. The first-kick measure counts one foot-contact bout before the goal-mouth crossing using a 0.10 s gap. Balance is measured for two seconds after the score. [Official JSON](../grading/challenger/kicking.json) · [Official CSV](../grading/challenger/kicking.csv) · [Native replay](../grading/challenger/diagnostics.json)

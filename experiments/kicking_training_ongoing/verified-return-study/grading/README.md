# Teacher’s official kicking score

The instructor’s evaluator is the original MohismLab checkout at `2fe66a5867559ad4799e2fab62c4d0431354c37a` with SuperMimic submodule `118338b19dcd14f768d1e7de5a48d04b78987688`. The portable student consists of the [frozen checkpoint](../candidate/actor.pt) and [policy source](../candidate/student_policy.py). From that candidate directory, with the instructor environment active, the official command is

```bash
python -m course_evaluation --task kicking --checkpoint actor.pt --policy student_policy:load --episodes 40 --output ../grading/challenger/kicking.json
```

The command uses the original fixed 40 starts, default CPU thread settings and native scoring rules. The subsequent replay uses the identical seeds and checks every official field. It adds a first-bout label and two seconds of upright follow-through beyond each goal. [Validation admission](../validation.json)

Trial-v1 scored **35/40 and 13.5625/15**. The instructor awarded 8.75 points for verified goals and 4.8125 points from mean progress. Two attempts ended out of bounds, two in falls, and one at the time horizon. The protected mid-range checkpoint retains the higher official score of 37/40 and 14.15625/15. [Official JSON](challenger/kicking.json) · [Official CSV](challenger/kicking.csv)

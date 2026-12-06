# Teacher’s 40-episode assessment

Use the instructor environment at MohismLab commit `2fe66a5867559ad4799e2fab62c4d0431354c37a` with its original SuperMimic submodule at `118338b19dcd14f768d1e7de5a48d04b78987688`. The student submission consists of the frozen [actor checkpoint](../candidate/actor.pt) and its [Python policy](../candidate/student_policy.py). The unmodified instructor command from the candidate directory is

```bash
python -m course_evaluation --task kicking --checkpoint actor.pt --episodes 40 --policy student_policy:load --output ../grading/challenger/kicking.json
```

The published run uses the teacher’s default two CPU inference threads. The independent private comparisons used one thread per worker. Each frozen policy used the same settings as its comparator on the same cohort. The evaluation driver verifies source and checkpoint hashes, official seed order, score recomputation and exact CSV fields. Its second pass verifies every original episode field and measures first contact bouts and two additional seconds of balance. [Frozen file identities](../candidate/selection.json) · [Admission record](admission.json)

The official result was **37/40 goals and 14.15625/15**. The goal term contributed 9.25 points and progress contributed 4.90625. The three other starts each reached 0.75 progress. [Teacher JSON](challenger/kicking.json) · [Teacher CSV](challenger/kicking.csv)

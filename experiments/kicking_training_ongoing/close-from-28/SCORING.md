# Kicking course score

The protected Actor earned **11.15625/15 with 28 verified goals in 40 official episodes**. The success term is 7.00000 and the progress term is 4.15625. Its official checkpoint SHA-256 is `81ea414008e075fc1f38de693defa4a3b351a7ff21e39bfae313288bc77d6c4f`. [Frozen 40-episode report](../kicking-first-strike-from25/official/kicking.json)

The teacher’s formal specification uses **10 × verified success rate + 5 × mean progress**, both over all 40 starts. The original MohismLab repository’s main revision `2fe66a58` and the pinned instructor grader `a16664cc` agree on the formula, tiers and success thresholds. The published specification refers to the assignment’s progress definition. The implementation and its explicit unit tests settle the exact tiers. [Teacher’s formal scoring note](https://github.com/MohismLab/master_project_q1_robot_soccer/blob/2fe66a5867559ad4799e2fab62c4d0431354c37a/openspec/changes/unify-course-evaluation/specs/course-evaluation/spec.md#L36-L56) · [Original scoring implementation](https://github.com/MohismLab/master_project_q1_robot_soccer/blob/2fe66a5867559ad4799e2fab62c4d0431354c37a/shared/supermimic/course_evaluation/protocol.py#L100-L113) · [Teacher’s threshold tests](https://github.com/MohismLab/master_project_q1_robot_soccer/blob/2fe66a5867559ad4799e2fab62c4d0431354c37a/tests/test_course_evaluation.py#L118-L126)

| Highest tier achieved | Progress | Episodes | Points contributed to final score |
|---|---:|---:|---:|
| Verified goal | 1.00 | 28 | 10.50000 |
| Effective kick without verified goal | 0.75 | 7 | 0.65625 |
| Foot contact below the effective-kick threshold, without verified goal | 0.50 | 0 | 0 |
| No foot contact | 0.00 | 5 | 0 |
| **Total** | **0.83125 mean** | **40** | **11.15625** |

A verified goal requires a goal terminal, recorded foot–ball contact, at least 0.10 m of post-touch goalward progress and at least 1.0 s from first touch to the terminal event. An effective kick requires contact and at least 0.20 m of post-touch goalward progress. The runner takes the greatest subsequent reduction in horizontal ball-to-goal distance relative to the first touch. The five no-contact episodes all had `reached_ball=true` (foot gap under 0.12 m) and each received zero. The binary first-strike diagnostic and fall counts have no separate term in the score. [Current upstream verification and tiers](https://github.com/MohismLab/master_project_q1_robot_soccer/blob/2fe66a5867559ad4799e2fab62c4d0431354c37a/shared/supermimic/course_evaluation/runner.py#L103-L111) · [Pinned distance, contact and proximity calculation](https://github.com/MohismLab/master_project_q1_robot_soccer/blob/a16664cc2ff785dac42943b9ce3b55958f51cd3d/shared/supermimic/course_evaluation/runner.py#L139-L159)

The 35 effective kicks in the report include the 28 verified goals. The tier counts above avoid counting those episodes twice. The assignment calls for the complete final 40-run JSON and CSV with the fixed seeds and perturbed starts. [Original course instructions](https://github.com/MohismLab/master_project_q1_robot_soccer/blob/2fe66a5867559ad4799e2fab62c4d0431354c37a/courses/football-kicking/README.zh-CN.md#L87-L97)

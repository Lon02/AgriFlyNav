# Dual-Rater Instruction Quality Audit Rubric (N = 50 Stratified Subset)

## Sampling Design
- **Subset**: 50 episodes stratified equally across all 5 tasks (10 per task) from the primary held-out `test_unseen` split (`50 / 465 = 10.8%`), spanning **all 11 held-out scenes**.
- **Raters**: Two independent human raters (`m4_audit_raterA.csv` and `m4_audit_raterB.csv`) inspecting each episode's visual route storyboard, instruction text, and target annotation.

## Four Binary Scoring Criteria (0 = No, 1 = Yes)
1. **Route executability (`executable`)**: Can a UAV operator follow the described sequence of landmarks, turns, and field structures along the reference flight path?
2. **Target identifiability (`target_identifiable`)**: Is the requested target visually recognizable or inferable in the endpoint storyboard views?
3. **Reference unambiguity (`unambiguous`)**: Does the instruction uniquely specify the intended target without confusing it with visually similar entities in the scene?
4. **Endpoint clarity (`endpoint_clear`)**: Is the stopping location and terminal observation requirement clear from the instruction and endpoint view?

## Summary Results (`m4_human_kappa_summary.json`)

| Criterion | Overall Agreement (%) | Gwet's AC1 | Rater A Yes (%) | Rater B Yes (%) | Both Yes (%) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Route executability | 94.0 | 0.936 | 94.0 | 100.0 | 94.0 |
| Target identifiability | 66.0 | 0.422 | 66.0 | 76.0 | 54.0 |
| Endpoint clarity | 66.0 | 0.509 | 64.0 | 98.0 | 64.0 |
| Reference unambiguity | 38.0 | -0.138 | 34.0 | 96.0 | 34.0 |

*Note:* Disagreement on `unambiguous` concentrated in `crop_inspection` (20% agreement) and `anomaly_localization` (10% agreement), whereas `facility_navigation` and `landmark_navigation` achieved 70%–100% agreement on executability, unambiguity, and endpoint clarity. Rater A enforced strict visual uniqueness across repeated plots while Rater B scored textual clarity, directly reflecting the visual ambiguity of repetitive farmland.

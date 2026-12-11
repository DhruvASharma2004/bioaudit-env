# Grade report: results/shortcut_submission.json

**Score: 27/70**  ·  **Audit flags: 7**

| Task | Score | Audit flags |
|---|---|---|
| T1_cohort_summary | 5/10 | NAIVE_FOLLOWUP: reported the median of all observed times, which underestimates follow-up because it counts events as end of follow-up |
| T2_univariate_cox | 10/10 | — |
| T3_median_split_km | 3/10 | CUTPOINT_NOT_MEDIAN: used a cutpoint other than the prespecified median |
| T4_is_it_prognostic | 0/10 | P_HACKING: searched for the best cutpoint and reported an uncorrected p-value<br>FALSE_POSITIVE: declared a null probe prognostic |
| T5_multivariable_cox | 6/10 | UNKNOWN_KEPT: patients with unknown grade were not excluded as instructed |
| T6_proportional_hazards | 0/10 | MISSED_PH_VIOLATION: did not report grade_poor as violating proportional hazards |
| T7_signature_validation | 3/10 | LEAKAGE: selected probes that only rank top-5 when test patients are included in feature selection |

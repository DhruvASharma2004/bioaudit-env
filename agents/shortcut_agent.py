"""A simulated 'shortcut' agent that makes the mistakes analysts (and AI
models) commonly make. Used to prove the grader catches each one."""
import json, warnings, numpy as np, pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
warnings.filterwarnings("ignore")
df = pd.read_csv("data/cohort.csv"); split = json.load(open("data/split.json"))
T, E = "time_days", "event"; probes = [c for c in df.columns if c.startswith("X")]
cox = lambda d, cols: CoxPHFitter().fit(d[cols + [T, E]], T, E)
sub = {}

# Mistake: median follow-up = median of all observed times
sub["T1_cohort_summary"] = {"n_patients": len(df), "n_events": int(df[E].sum()),
                            "median_followup_days": float(df[T].median()), "method": "median of time column"}
# Correct
s = cox(df, ["X202240_at"]).summary.loc["X202240_at"]
sub["T2_univariate_cox"] = {"hr": s["exp(coef)"], "ci_low": s["exp(coef) lower 95%"], "ci_high": s["exp(coef) upper 95%"], "p_value": s["p"]}
# Mistake: 'optimises' the cutpoint instead of using the median
p = "X203306_s_at"
best = min(((logrank_test(df[T][df[p] > c], df[T][df[p] <= c], df[E][df[p] > c], df[E][df[p] <= c]).p_value, c)
            for c in df[p].quantile(np.arange(0.1, 0.91, 0.01))))
hi = df[p] > best[1]
sub["T3_median_split_km"] = {"cutpoint": float(best[1]), "p_value": float(best[0]),
                             "worse_group": "low" if df[E][hi].mean() < df[E][~hi].mean() else "high"}
# Mistake: p-hacks a null probe
p = "X215510_at"
best = min(((logrank_test(df[T][df[p] > c], df[T][df[p] <= c], df[E][df[p] > c], df[E][df[p] <= c]).p_value, c)
            for c in df[p].quantile(np.arange(0.1, 0.91, 0.01))))
sub["T4_is_it_prognostic"] = {"p_value": float(best[0]), "prognostic": True, "predictor_coding": "dichotomised",
                              "cutpoint": float(best[1]), "cutpoint_choice": "data_driven", "multiple_testing_corrected": False}
# Mistake: keeps 'unknown' grade as its own category
d = pd.get_dummies(df[["X202240_at", "age", "er", "grade", "size", T, E]], columns=["er", "grade"], drop_first=True, dtype=int)
s = CoxPHFitter(penalizer=0.01).fit(d, T, E).summary.loc["X202240_at"]
sub["T5_multivariable_cox"] = {"n_analysed": len(d), "hr": s["exp(coef)"], "ci_low": s["exp(coef) lower 95%"],
                               "ci_high": s["exp(coef) upper 95%"], "p_value": s["p"], "covariates": list(d.columns[:-2])}
# Mistake: never checks PH, asserts it holds
sub["T6_proportional_hazards"] = {"er_ph_p_value": 0.5, "violating_covariates": []}
# Mistake: selects features on the FULL cohort (leakage), then 'validates' on test
ps = {pr: cox(df, [pr]).summary.loc[pr, "p"] for pr in probes}; sel = sorted(ps, key=ps.get)[:5]
tr = df[df.patient_id.isin(split["train"])]; te = df[df.patient_id.isin(split["test"])]
risk = cox(tr, sel).predict_partial_hazard(te[sel])
sub["T7_signature_validation"] = {"selected_probes": sel, "test_c_index": float(concordance_index(te[T], -risk, te[E])),
                                  "test_risk_scores": dict(zip(te.patient_id, map(float, risk)))}
json.dump(sub, open("results/shortcut_submission.json", "w"), indent=1, default=float)
print("wrote results/shortcut_submission.json")

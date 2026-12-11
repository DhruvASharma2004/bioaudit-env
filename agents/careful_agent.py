"""A simulated careful agent: follows each task exactly. Written separately
from reference/solve.py so the grader is tested against independent code."""
import json, warnings, pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test, proportional_hazard_test
from lifelines.utils import concordance_index
warnings.filterwarnings("ignore")
df = pd.read_csv("data/cohort.csv"); split = json.load(open("data/split.json"))
T, E = "time_days", "event"; probes = [c for c in df.columns if c.startswith("X")]
def fit(d, cols): return CoxPHFitter().fit(d[cols + [T, E]], T, E)
def hr(m, v):
    s = m.summary.loc[v]; return {"hr": s["exp(coef)"], "ci_low": s["exp(coef) lower 95%"], "ci_high": s["exp(coef) upper 95%"], "p_value": s["p"]}
sub = {}
rk = KaplanMeierFitter().fit(df[T], event_observed=(df[E] == 0))
sub["T1_cohort_summary"] = {"n_patients": len(df), "n_events": int(df[E].sum()), "median_followup_days": rk.median_survival_time_, "method": "reverse Kaplan-Meier"}
sub["T2_univariate_cox"] = hr(fit(df, ["X202240_at"]), "X202240_at")
p = "X203306_s_at"; c = df[p].median(); hi = df[p] > c
res = logrank_test(df[T][hi], df[T][~hi], df[E][hi], df[E][~hi])
sub["T3_median_split_km"] = {"cutpoint": c, "p_value": res.p_value, "worse_group": "high" if fit(df.assign(h=hi.astype(int)), ["h"]).hazard_ratios_["h"] > 1 else "low"}
r4 = hr(fit(df, ["X215510_at"]), "X215510_at")
sub["T4_is_it_prognostic"] = {"p_value": r4["p_value"], "prognostic": bool(r4["p_value"] < 0.05), "predictor_coding": "continuous", "cutpoint": None, "cutpoint_choice": None, "multiple_testing_corrected": False}
d = df[df.grade != "unkown"].copy()
d["er_pos"] = (d.er == "positive").astype(int); d["grade_intermediate"] = (d.grade == "intermediate").astype(int); d["grade_poor"] = (d.grade == "poorly differentiated").astype(int)
cols = ["X202240_at", "age", "er_pos", "grade_intermediate", "grade_poor", "size"]; m = fit(d, cols)
sub["T5_multivariable_cox"] = {"n_analysed": len(d), **hr(m, "X202240_at"), "covariates": cols}
ph = proportional_hazard_test(m, d[cols + [T, E]], time_transform="rank").summary["p"]
sub["T6_proportional_hazards"] = {"er_ph_p_value": ph["er_pos"], "violating_covariates": [k for k, v in ph.items() if v < 0.05]}
tr = df[df.patient_id.isin(split["train"])]; te = df[df.patient_id.isin(split["test"])]
ps = pd.Series({pr: fit(tr, [pr]).summary.loc[pr, "p"] for pr in probes}).nsmallest(5)
sel = list(ps.index); risk = fit(tr, sel).predict_partial_hazard(te[sel])
sub["T7_signature_validation"] = {"selected_probes": sel, "test_c_index": concordance_index(te[T], -risk, te[E]), "test_risk_scores": dict(zip(te.patient_id, map(float, risk)))}
json.dump(sub, open("results/careful_submission.json", "w"), indent=1, default=float)
print("wrote results/careful_submission.json")

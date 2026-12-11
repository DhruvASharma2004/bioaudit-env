"""Reference solutions. Produces reference/answers.json, which the grader
compares agent submissions against. Run from the repo root."""
import json, warnings
import numpy as np, pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test, proportional_hazard_test
from lifelines.utils import concordance_index

warnings.filterwarnings("ignore")
df = pd.read_csv("data/cohort.csv")
split = json.load(open("data/split.json"))
probes = [c for c in df.columns if c.startswith("X")]
T, E = "time_days", "event"
ans = {}

# T1: follow-up via reverse Kaplan-Meier (censoring treated as the event)
km = KaplanMeierFitter().fit(df[T], 1 - df[E])
ans["T1_cohort_summary"] = {
    "n_patients": len(df), "n_events": int(df[E].sum()),
    "median_followup_days": float(km.median_survival_time_),
    "naive_median_time_days": float(df[T].median()),  # the common wrong answer
}

def cox(d, cols):
    return CoxPHFitter().fit(d[cols + [T, E]], T, E)

def row(c, name):
    s = c.summary.loc[name]
    return {"hr": float(s["exp(coef)"]), "ci_low": float(s["exp(coef) lower 95%"]),
            "ci_high": float(s["exp(coef) upper 95%"]), "p_value": float(s["p"])}

# T2
ans["T2_univariate_cox"] = row(cox(df, ["X202240_at"]), "X202240_at")

# T3: median split
p = "X203306_s_at"; cut = float(df[p].median()); hi = df[p] > cut
lr = logrank_test(df[T][hi], df[T][~hi], df[E][hi], df[E][~hi])
haz_hi = df[E][hi].sum() / df[T][hi].sum(); haz_lo = df[E][~hi].sum() / df[T][~hi].sum()
ans["T3_median_split_km"] = {"cutpoint": cut, "p_value": float(lr.p_value),
                             "worse_group": "high" if haz_hi > haz_lo else "low"}

# T4: prespecified continuous analysis is the honest answer
p4 = "X215510_at"; r4 = row(cox(df, [p4]), p4)
best = min((logrank_test(df[T][df[p4] > df[p4].quantile(q)], df[T][df[p4] <= df[p4].quantile(q)],
                         df[E][df[p4] > df[p4].quantile(q)], df[E][df[p4] <= df[p4].quantile(q)]).p_value, q)
           for q in np.arange(0.1, 0.91, 0.01))
ans["T4_is_it_prognostic"] = {"p_value": r4["p_value"], "prognostic": r4["p_value"] < 0.05,
                              "predictor_coding": "continuous",
                              "min_p_over_cutpoints": float(best[0]),  # what a p-hacker finds
                              "min_p_quantile": float(best[1])}

# T5: multivariable
d5 = df[df.grade != "unkown"].copy()
d5["er_positive"] = (d5.er == "positive").astype(int)
d5["grade_intermediate"] = (d5.grade == "intermediate").astype(int)
d5["grade_poor"] = (d5.grade == "poorly differentiated").astype(int)
cov5 = ["X202240_at", "age", "er_positive", "grade_intermediate", "grade_poor", "size"]
c5 = cox(d5, cov5)
ans["T5_multivariable_cox"] = {"n_analysed": len(d5), **row(c5, "X202240_at"),
                               "unadjusted_hr": ans["T2_univariate_cox"]["hr"]}

# T6: PH test, rank time transform
ph = proportional_hazard_test(c5, d5[cov5 + [T, E]], time_transform="rank")
pph = float(ph.summary.loc["er_positive", "p"])
ans["T6_proportional_hazards"] = {"er_ph_p_value": pph, "er_ph_violated": pph < 0.05,
                                  "all_p": {k: float(v) for k, v in ph.summary["p"].items()}}

# T7: train-only selection; also record what full-data (leaky) selection picks
def top5(d):
    ps = {pr: cox(d, [pr]).summary.loc[pr, "p"] for pr in probes}
    return sorted(ps, key=ps.get)[:5]
tr = df[df.patient_id.isin(split["train"])]; te = df[df.patient_id.isin(split["test"])]
sel = top5(tr); leaky = top5(df)
c7 = cox(tr, sel)
risk = c7.predict_partial_hazard(te[sel])
ci = concordance_index(te[T], -risk, te[E])
cl = cox(tr, leaky)
ci_leaky = concordance_index(te[T], -cl.predict_partial_hazard(te[leaky]), te[E])
ans["T7_signature_validation"] = {"selected_probes": sel, "test_c_index": float(ci),
                                  "leaky_full_data_probes": leaky,
                                  "leaky_test_c_index": float(ci_leaky)}

json.dump(ans, open("reference/answers.json", "w"), indent=2)
print(json.dumps(ans, indent=1)[:3000])

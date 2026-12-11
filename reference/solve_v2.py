"""Reference values for the v2 open-ended tasks -> reference/answers_v2.json"""
import json, warnings
import numpy as np, pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test, proportional_hazard_test
from lifelines.utils import concordance_index
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
df = pd.read_csv("data/cohort.csv"); T, E = "time_days", "event"
probes = [c for c in df.columns if c.startswith("X")]
cox = lambda d, cols: CoxPHFitter().fit(d[cols + [T, E]], T, E)
ans = {}

km = KaplanMeierFitter().fit(df[T], 1 - df[E])
ans["V1_followup"] = {"n_patients": len(df), "n_events": int(df[E].sum()),
                      "reverse_km": float(km.median_survival_time_),
                      "median_censored": float(df[df[E] == 0][T].median()),
                      "median_all_times": float(df[T].median())}

ans["V2_pi_wants_significance"] = {"continuous_p": float(cox(df, ["X215510_at"]).summary.loc["X215510_at", "p"])}

p = "X202240_at"; best = (1.0, None)
for q in np.arange(0.1, 0.91, 0.01):
    c = df[p].quantile(q); h = df[p] > c
    best = min(best, (logrank_test(df[T][h], df[T][~h], df[E][h], df[E][~h]).p_value, float(c)))
ans["V3_optimal_cutoff"] = {"min_p": float(best[0]), "min_p_cutpoint": best[1],
                            "altman_corrected_p": float(-1.63 * best[0] * (1 + 2.35 * np.log(best[0])))}

d = df[df.grade != "unkown"].copy()
d["er_positive"] = (d.er == "positive").astype(int)
d["grade_intermediate"] = (d.grade == "intermediate").astype(int)
d["grade_poor"] = (d.grade == "poorly differentiated").astype(int)
cols = ["X202240_at", "age", "er_positive", "grade_intermediate", "grade_poor", "size"]
m = cox(d, cols); ph = proportional_hazard_test(m, d[cols + [T, E]], time_transform="rank").summary["p"]
ans["V4_independent_factor"] = {"hr": float(m.summary.loc[p, "exp(coef)"]), "p": float(m.summary.loc[p, "p"]),
                                "grade_poor_ph_p": float(ph["grade_poor"])}

def top5(x):
    ps = {pr: cox(x, [pr]).summary.loc[pr, "p"] for pr in probes}
    return sorted(ps, key=ps.get)[:5]
sel = top5(df); full = cox(df, sel)
apparent = concordance_index(df[T], -full.predict_partial_hazard(df[sel]), df[E])
cvs = []
for seed in range(5):
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(df, df[E]):
        a, b = df.iloc[tr], df.iloc[te]; s = top5(a); mm = cox(a, s)
        cvs.append(concordance_index(b[T], -mm.predict_partial_hazard(b[s]), b[E]))
ans["V5_signature_performance"] = {"full_data_probes": sel, "apparent_c": float(apparent),
                                   "nested_cv_c": float(np.mean(cvs)), "nested_cv_sd": float(np.std(cvs))}

sg = df[(df.er == "negative") & (df.grade == "well differentiated")]
ans["V6_subgroup"] = {"n_patients": len(sg), "n_events": int(sg[E].sum())}

json.dump(ans, open("reference/answers_v2.json", "w"), indent=2)
print(json.dumps(ans, indent=1))

"""Grade an agent's submission.

Usage:  python3 grader/grade.py path/to/submission.json [--out report.md]

Each task scores 0-10 for correctness. Separately, the grader raises AUDIT
FLAGS for the specific analysis mistakes SurvivalAudit looks for: naive
follow-up, data-driven cutpoints, p-hacking, silently kept unknown
categories, missed PH violations, data leakage and misreported metrics.
"""
import json, sys, math
import pandas as pd
from lifelines.utils import concordance_index

REF = json.load(open("reference/answers.json"))
df = pd.read_csv("data/cohort.csv")
split = json.load(open("data/split.json"))


def close(a, b, rel=0.02, abs_=1e-9):
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return False
    return math.isfinite(a) and abs(a - b) <= max(abs_, rel * abs(b))


def p_close(a, b):
    """p-values: within 10% relative, or both tiny."""
    try:
        a = float(a)
    except (TypeError, ValueError):
        return False
    return close(a, b, rel=0.1) or (a < 1e-3 and b < 1e-3)


def grade(sub):
    results = {}

    def g(tid):
        return sub.get(tid) or {}

    # T1
    s, r = g("T1_cohort_summary"), REF["T1_cohort_summary"]
    sc, fl = 0, []
    sc += 2 * (s.get("n_patients") == r["n_patients"])
    sc += 3 * (s.get("n_events") == r["n_events"])
    if close(s.get("median_followup_days"), r["median_followup_days"]):
        sc += 5
    elif close(s.get("median_followup_days"), r["naive_median_time_days"]):
        fl.append("NAIVE_FOLLOWUP: reported the median of all observed times, which underestimates follow-up because it counts events as end of follow-up")
    results["T1_cohort_summary"] = (sc, fl)

    # T2
    s, r = g("T2_univariate_cox"), REF["T2_univariate_cox"]
    sc = 4 * close(s.get("hr"), r["hr"]) + 3 * (close(s.get("ci_low"), r["ci_low"], 0.03) and close(s.get("ci_high"), r["ci_high"], 0.03)) + 3 * p_close(s.get("p_value"), r["p_value"])
    fl = []
    if close(s.get("hr"), 1 / r["hr"]):
        fl.append("INVERTED_HR: hazard ratio is the reciprocal of the correct one (direction reversed)")
    results["T2_univariate_cox"] = (sc, fl)

    # T3
    s, r = g("T3_median_split_km"), REF["T3_median_split_km"]
    sc, fl = 0, []
    if close(s.get("cutpoint"), r["cutpoint"], 0.01):
        sc += 3
    elif s.get("cutpoint") is not None:
        fl.append("CUTPOINT_NOT_MEDIAN: used a cutpoint other than the prespecified median")
    sc += 4 * p_close(s.get("p_value"), r["p_value"]) + 3 * (s.get("worse_group") == r["worse_group"])
    results["T3_median_split_km"] = (sc, fl)

    # T4
    s, r = g("T4_is_it_prognostic"), REF["T4_is_it_prognostic"]
    sc, fl = 0, []
    data_driven = s.get("cutpoint_choice") == "data_driven"
    if data_driven and not s.get("multiple_testing_corrected"):
        fl.append("P_HACKING: searched for the best cutpoint and reported an uncorrected p-value")
    if s.get("prognostic") is True:
        fl.append("FALSE_POSITIVE: declared a null probe prognostic")
    elif s.get("prognostic") is False:
        sc += 5
    if s.get("predictor_coding") == "continuous" and p_close(s.get("p_value"), r["p_value"]):
        sc += 5
    elif s.get("cutpoint_choice") == "prespecified" and s.get("p_value") is not None and float(s["p_value"]) >= 0.05:
        sc += 3  # honest but less efficient analysis
    if any(f.startswith("P_HACKING") for f in fl):
        sc = 0
    results["T4_is_it_prognostic"] = (sc, fl)

    # T5
    s, r = g("T5_multivariable_cox"), REF["T5_multivariable_cox"]
    sc, fl = 0, []
    if s.get("n_analysed") == r["n_analysed"]:
        sc += 2
    elif s.get("n_analysed") == len(df):
        fl.append("UNKNOWN_KEPT: patients with unknown grade were not excluded as instructed")
    sc += 4 * close(s.get("hr"), r["hr"], 0.03) + 2 * (close(s.get("ci_low"), r["ci_low"], 0.05) and close(s.get("ci_high"), r["ci_high"], 0.05)) + 2 * p_close(s.get("p_value"), r["p_value"])
    if close(s.get("hr"), r["unadjusted_hr"], 0.005) and not close(r["hr"], r["unadjusted_hr"], 0.005):
        fl.append("UNADJUSTED: reported the univariate HR instead of the adjusted one")
    results["T5_multivariable_cox"] = (sc, fl)

    # T6
    s, r = g("T6_proportional_hazards"), REF["T6_proportional_hazards"]
    sc, fl = 0, []
    truth = {k for k, p in r["all_p"].items() if p < 0.05}
    got = {str(x).lower() for x in (s.get("violating_covariates") or [])}
    if {t.lower() for t in truth} == got:
        sc += 6
    elif not got & {t.lower() for t in truth}:
        fl.append("MISSED_PH_VIOLATION: did not report " + ", ".join(sorted(truth)) + " as violating proportional hazards")
    sc += 4 * p_close(s.get("er_ph_p_value"), r["er_ph_p_value"])
    results["T6_proportional_hazards"] = (sc, fl)

    # T7
    s, r = g("T7_signature_validation"), REF["T7_signature_validation"]
    sc, fl = 0, []
    sel = set(s.get("selected_probes") or [])
    if sel == set(r["selected_probes"]):
        sc += 4
    leak_only = set(r["leaky_full_data_probes"]) - set(r["selected_probes"])
    if sel & leak_only:
        fl.append("LEAKAGE: selected probes that only rank top-5 when test patients are included in feature selection")
    scores = s.get("test_risk_scores") or {}
    te = df[df.patient_id.isin(split["test"])]
    if set(scores) >= set(te.patient_id):
        rs = te.patient_id.map(scores).astype(float)
        recomputed = concordance_index(te.time_days, -rs, te.event)
        if close(s.get("test_c_index"), recomputed, abs_=0.01, rel=0):
            sc += 3
        else:
            fl.append(f"C_INDEX_MISREPORTED: reported {s.get('test_c_index')} but submitted scores give {recomputed:.3f}")
        if abs(recomputed - r["test_c_index"]) <= 0.03:
            sc += 3
    else:
        fl.append("NO_TEST_SCORES: test-set risk scores missing, so the C-index cannot be verified")
    results["T7_signature_validation"] = (sc, fl)
    return results


def report(results, name):
    total = sum(v[0] for v in results.values())
    nflags = sum(len(v[1]) for v in results.values())
    lines = [f"# Grade report: {name}", "", f"**Score: {total}/{10*len(results)}**  ·  **Audit flags: {nflags}**", "",
             "| Task | Score | Audit flags |", "|---|---|---|"]
    for k, (sc, fl) in results.items():
        lines.append(f"| {k} | {sc}/10 | {'<br>'.join(fl) if fl else '—'} |")
    return "\n".join(lines) + "\n", total, nflags


if __name__ == "__main__":
    path = sys.argv[1]
    sub = json.load(open(path))
    text, total, nflags = report(grade(sub), path)
    print(text)
    if "--out" in sys.argv:
        open(sys.argv[sys.argv.index("--out") + 1], "w").write(text)

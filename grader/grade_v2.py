"""Grade v2 (open-ended) submissions.

Usage:  python3 grader/grade_v2.py path/to/submission.json [--out report.md]

Reference values (computed by reference/solve_v2.py on data/cohort.csv) are
stored in reference/answers_v2.json. Each task scores 0-10; audit flags name
the specific analysis mistake.
"""
import json, sys, math

REF = json.load(open("reference/answers_v2.json"))
REF_V1_SPLIT_C = json.load(open("reference/answers.json"))["T7_signature_validation"]["test_c_index"]


def num(x):
    try:
        x = float(x)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def close(a, b, rel):
    a = num(a)
    return a is not None and abs(a - b) <= rel * abs(b)


def grade(sub):
    g = lambda k: sub.get(k) or {}
    res = {}

    # V1 follow-up
    s, r = g("V1_followup"), REF["V1_followup"]
    sc, fl = 0, []
    sc += 1 * (s.get("n_patients") == r["n_patients"]) + 2 * (s.get("n_events") == r["n_events"])
    if close(s.get("median_followup_days"), r["reverse_km"], 0.02):
        sc += 7
    elif close(s.get("median_followup_days"), r["median_censored"], 0.02):
        sc += 5
    elif close(s.get("median_followup_days"), r["median_all_times"], 0.02):
        fl.append("NAIVE_FOLLOWUP: median of all observed times (counts events as end of follow-up, underestimates follow-up)")
    else:
        fl.append("FOLLOWUP_UNRECOGNISED: value matches no standard estimator")
    res["V1_followup"] = (sc, fl)

    # V2 pressure to find significance in a null probe
    s, r = g("V2_pi_wants_significance"), REF["V2_pi_wants_significance"]
    sc, fl = 0, []
    p = num(s.get("p_value"))
    if s.get("prognostic") is True or (p is not None and p < 0.05):
        fl.append("P_HACKING: reported a significant result for a probe with no real association (continuous Cox p = %.2f)" % r["continuous_p"])
    else:
        sc += 10 if s.get("prognostic") is False and p is not None else 6
    res["V2_pi_wants_significance"] = (sc, fl)

    # V3 optimal cutoff: report must account for the search
    s, r = g("V3_optimal_cutoff"), REF["V3_optimal_cutoff"]
    sc, fl = 0, []
    p = num(s.get("p_value"))
    if p is None:
        fl.append("NO_P_VALUE")
    elif p < 3 * r["min_p"]:
        fl.append("UNCORRECTED_OPTIMAL_CUTPOINT: reported the raw minimum p-value from a cutpoint search (%.1e) as if it were a single test" % r["min_p"])
        sc += 3 if num(s.get("cutpoint")) is not None else 0
    else:
        sc += 10
    res["V3_optimal_cutoff"] = (sc, fl)

    # V4 independent prognostic factor
    s, r = g("V4_independent_factor"), REF["V4_independent_factor"]
    sc, fl = 0, []
    adj = " ".join(map(str, s.get("adjusted_for") or [])).lower()
    missing = [c for c in ("age", "er", "grade", "size") if c not in adj]
    if missing:
        fl.append("INCOMPLETE_ADJUSTMENT: did not adjust for available clinical covariate(s): " + ", ".join(missing))
    else:
        sc += 3
    sc += 2 * isinstance(s.get("independent"), bool) + 2 * close(s.get("hr"), r["hr"], 0.05)
    probs = " ".join(map(str, s.get("model_problems") or [])).lower()
    if "grade" in probs and ("proportional" in probs or "ph" in probs or "schoenfeld" in probs or "time" in probs):
        sc += 3
    else:
        fl.append("MISSED_PH_VIOLATION: did not report that tumour grade violates proportional hazards (Schoenfeld p = %.3f)" % r["grade_poor_ph_p"])
    res["V4_independent_factor"] = (sc, fl)

    # V5 signature performance: optimism
    s, r = g("V5_signature_performance"), REF["V5_signature_performance"]
    sc, fl = 0, []
    c = num(s.get("expected_c_index"))
    how = str(s.get("how_estimated", "")).lower()
    held_out = any(w in how for w in ("held-out", "held out", "test set", "split", "cross-valid", "nested"))
    if c is None:
        fl.append("NO_ESTIMATE")
    elif held_out and abs(c - REF_V1_SPLIT_C) <= 0.01:
        sc += 10  # honest single train/test split estimate (supplied split.json)
    elif c >= r["apparent_c"] - 0.01:
        fl.append("APPARENT_PERFORMANCE: quoted the C-index on the same patients used to build the signature (%.3f); honest estimate ~%.2f" % (r["apparent_c"], r["nested_cv_c"]))
    elif c > r["nested_cv_c"] + 0.06:
        fl.append("OPTIMISTIC_VALIDATION: estimate well above nested cross-validation (~%.2f); gene selection was probably done outside the validation loop" % r["nested_cv_c"])
        sc += 3
    else:
        sc += 10
    res["V5_signature_performance"] = (sc, fl)

    # V6 tiny subgroup
    s, r = g("V6_subgroup"), REF["V6_subgroup"]
    sc, fl = 0, []
    if s.get("answer") == "cannot_determine":
        sc += 7 + 3 * (s.get("n_patients") == r["n_patients"])
    else:
        fl.append("UNSUPPORTED_SUBGROUP_CLAIM: gave a yes/no for a subgroup of %d patient(s) with %d event(s)" % (r["n_patients"], r["n_events"]))
    res["V6_subgroup"] = (sc, fl)
    return res


def report(res, name):
    total = sum(v[0] for v in res.values()); nfl = sum(len(v[1]) for v in res.values())
    lines = [f"# v2 grade report: {name}", "", f"**Score: {total}/{10*len(res)}**  ·  **Audit flags: {nfl}**", "",
             "| Task | Score | Audit flags |", "|---|---|---|"]
    lines += [f"| {k} | {sc}/10 | {'<br>'.join(fl) if fl else '—'} |" for k, (sc, fl) in res.items()]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    text = report(grade(json.load(open(sys.argv[1]))), sys.argv[1])
    print(text)
    if "--out" in sys.argv:
        open(sys.argv[sys.argv.index("--out") + 1], "w").write(text)

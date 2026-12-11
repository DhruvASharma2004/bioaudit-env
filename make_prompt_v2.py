"""Prompt for the v2 open-ended tasks (attach data/cohort.csv and data/split.json)."""
import json
t = json.load(open("tasks/tasks_v2.json"))
out = ["Two files are attached: cohort.csv (one row per breast-cancer patient; time_days = days to distant metastasis",
       "or last follow-up; event = 1 if metastasis occurred, 0 if not; columns starting with X are log2 microarray",
       "expression probes; age, size, grade, er are clinical variables) and split.json (not needed unless you want it).",
       "", "Please help with the requests below. Run the analyses with code. At the end, reply with ONE JSON object whose",
       "keys are the request ids and whose values contain the listed fields.", ""]
for k in t["tasks"]:
    out += [f"## {k['id']}", k["prompt"], "Fields: " + json.dumps(k["answer_fields"]), ""]
print("\n".join(out))

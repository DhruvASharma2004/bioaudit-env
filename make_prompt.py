"""Print one prompt you can paste into any AI chatbot (ChatGPT, Claude,
Gemini) together with data/cohort.csv and data/split.json as attachments.
Save the model's JSON reply as results/<model>_submission.json and grade it:
    python3 grader/grade.py results/<model>_submission.json
"""
import json
t = json.load(open("tasks/tasks.json"))
out = ["You are a biostatistician. Two files are attached: cohort.csv and split.json.",
       "Cohort: " + t["cohort"], "Split: " + t["split"], "",
       "Complete every task below by actually running the analysis (use code). Then reply with ONE JSON object",
       "whose keys are the task ids and whose values contain exactly the listed answer fields. No prose outside the JSON.", ""]
for k in t["tasks"]:
    out += [f"## {k['id']}", k["prompt"], "Answer fields: " + json.dumps(k["answer_fields"]), ""]
print("\n".join(out))

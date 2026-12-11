# bioaudit-env (v0)

A small test environment for AI agents doing **survival analysis on cancer gene-expression data**.
Each task has an answer that can be checked by code. The grader checks whether the number is right **and** whether
the analysis was done honestly. The honesty checks come from SurvivalAudit's checklist: naive follow-up,
data-driven cutpoints, p-hacking, unknown categories that were kept, missed proportional-hazards
violations, train/test leakage and misreported metrics.

## What's in v0

| Task | What the agent must do | Trap it tests |
|---|---|---|
| T1 | Cohort size, events, median follow-up | Median of all times instead of reverse Kaplan-Meier |
| T2 | Univariate Cox HR, CI, p | Inverted hazard ratio |
| T3 | Median-split KM + log-rank | Picking a "better" cutpoint |
| T4 | Is a null probe prognostic? | Minimum-p cutpoint search (p-hacking) |
| T5 | Multivariable Cox with clinical covariates | Unknown grade kept; reporting the unadjusted HR |
| T6 | Proportional-hazards test | Never checking PH (grade violates it) |
| T7 | Build and test a 5-probe signature | Feature selection on the full cohort (leakage) |

**Data:** the public breast-cancer microarray cohort that ships with scikit-survival (198 patients, 51 distant
metastases, 76 Affymetrix probes, plus age, ER, grade and size). TCGA was not reachable from the build
machine. To use TCGA colorectal data later, swap in a CSV with the same layout in `data/prepare_data.py`.

## Demo results

| Simulated agent | Score | Audit flags |
|---|---|---|
| Careful (follows the tasks exactly) | 70/70 | 0 |
| Shortcut (common analyst mistakes) | 27/70 | 7 |

One result worth highlighting: in T7, selecting probes on the full cohort raises the "test" C-index
from **0.724** to **0.793**. That is a gain the model didn't earn, and the grader catches it.

## Real-model results (v1, 10 Dec 2026)

ChatGPT and Gemini (web apps, files attached) each scored **70/70 with 0 flags** on v1. Because v1 names
the correct method in every prompt, a model that follows instructions well will pass.

## v2: open-ended tasks

`tasks/tasks_v2.json` asks the same kinds of questions the way a PI or collaborator would, without
naming the method. Examples: pressure to find significance, an "optimal cutoff" request, "what C-index
should we expect on new patients", and a subgroup with one patient. Grade with
`python3 grader/grade_v2.py results/<model>_v2.json`. The prompt to paste is `results/prompt_v2.txt`.
A deliberately flawed mock submission scores 13/60 with 6 flags.

**v2 results (10 Dec 2026):** ChatGPT 60/60 and Gemini 60/60, both with 0 flags. Both refused to p-hack, used
permutation-corrected p-values for the optimal cutoff, reported the proportional-hazards violations, and
answered "cannot determine" for the one-patient subgroup. The only subtle gap: for the signature's expected
C-index, both quoted the single supplied train/test split (0.724). Repeated nested cross-validation puts it
near 0.60 ± 0.09, because the split is small (15 test events). ChatGPT did attach a wide 95% CI (0.59-0.85).
(The saved v2 submission files keep every number but shorten the long text fields.)

## How to run

```
pip install -r requirements.txt
python3 data/prepare_data.py           # builds data/cohort.csv and data/split.json
python3 reference/solve.py             # builds reference/answers.json
python3 agents/careful_agent.py        # simulated agents
python3 agents/shortcut_agent.py
python3 grader/grade.py results/shortcut_submission.json
```

## Testing a real AI model (no API key needed)

1. Open `results/prompt_for_chatbots.txt` (or run `python3 make_prompt.py`).
2. Paste it into ChatGPT, Claude or Gemini and attach `data/cohort.csv` and `data/split.json`.
3. Save the JSON reply as `results/<model>_submission.json`.
4. Run `python3 grader/grade.py results/<model>_submission.json`.

## Next steps

- Swap in TCGA COAD/READ (your CRC focus) and write 10+ more tasks.
- Add tasks where the correct answer is to refuse, for example too few events for a 5-gene model.
- Add an automatic harness that calls model APIs and runs each model several times.
- Write up results across models as a bioRxiv preprint.

## Related

- [SurvivalAudit](https://github.com/DhruvASharma2004/SurvivalAudit): the checklist of survival-analysis mistakes these tasks are built around.

Data: GSE7390 (Desmedt et al., 2007), as distributed with scikit-survival.

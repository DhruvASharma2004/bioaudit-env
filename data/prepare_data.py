"""Build data/cohort.csv and data/split.json.

Source: GSE7390 breast-cancer cohort (198 patients, 76 Affymetrix probes,
distant-metastasis-free survival), as distributed with scikit-survival:
https://raw.githubusercontent.com/sebp/scikit-survival/master/sksurv/datasets/data/breast_cancer_GSE7390-metastasis.arff
Values are copied as text, unchanged, so anyone can rebuild an identical file.
To use TCGA colorectal data instead, write a CSV with the same layout.
"""
import json, hashlib, pathlib, numpy as np
import sksurv

ARFF = pathlib.Path(sksurv.__file__).parent / "datasets/data/breast_cancer_GSE7390-metastasis.arff"


def build_csv(text):
    attrs, rows, in_data = [], [], False
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("%"):
            continue
        if in_data:
            rows.append(s.split(","))
        elif s.lower().startswith("@attribute"):
            attrs.append(s.split()[1])
        elif s.lower().startswith("@data"):
            in_data = True
    probes = [a for a in attrs if a.startswith("X")]
    clin = ["age", "size", "grade", "er"]
    idx = {a: i for i, a in enumerate(attrs)}
    out = [",".join(["patient_id", "time_days", "event"] + probes + clin)]
    for n, r in enumerate(rows):
        out.append(",".join([f"P{n:03d}", r[idx["t.tdm"]], r[idx["e.tdm"]]] + [r[idx[c]] for c in probes + clin]))
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    csv = build_csv(ARFF.read_text())
    pathlib.Path("data/cohort.csv").write_text(csv)
    print("sha256", hashlib.sha256(csv.encode()).hexdigest())
    import pandas as pd
    df = pd.read_csv("data/cohort.csv")
    rng = np.random.default_rng(2026)
    test = []
    for e in (0, 1):
        ids = df.loc[df.event == e, "patient_id"].to_numpy()
        rng.shuffle(ids)
        test += list(ids[: round(len(ids) * 0.3)])
    train = [p for p in df.patient_id if p not in set(test)]
    json.dump({"train": train, "test": sorted(test)}, open("data/split.json", "w"), indent=1)
    print(df.shape, "events:", df.event.sum(), "train/test:", len(train), len(test))

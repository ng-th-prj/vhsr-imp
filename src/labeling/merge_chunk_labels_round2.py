import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "reddit_scrape"
BASE = DATA / "labeling" / "train_text_chunks_round2"
PROCESSED = DATA / "processed"
TRAIN = DATA / "train"
CATS = ["individuals", "groups", "religion_creed", "race_ethnicity", "politics"]
LABELS = [f"{c}_text" for c in CATS]

src = pd.read_csv(PROCESSED / "text_chunks_all_processed.csv", dtype=str, keep_default_na=False)
index = json.loads((BASE / "index.json").read_text(encoding="utf-8"))
found = {}
problems = []
for item in index:
    # index.json keeps the pre-restructure absolute paths; the slices live in BASE now.
    slice_df = pd.read_csv(BASE / Path(item["path"]).name, dtype=str, keep_default_na=False)
    path = BASE / Path(item["output"]).name
    if not path.is_file():
        problems.append(f"missing {path}")
        continue
    rows = json.loads(path.read_text(encoding="utf-8"))
    if len(rows) != len(slice_df):
        problems.append(f"{item['name']}: {len(rows)} != {len(slice_df)}")
        continue
    for exp, rec in zip(slice_df.itertuples(index=False), rows):
        if rec.get("post_id") != exp.post_id or rec.get("chunk_id") != exp.chunk_id:
            problems.append(f"{item['name']}: mismatch {exp.post_id}/{exp.chunk_id}")
            break
        T = rec.get("T")
        if not (isinstance(T, list) and len(T) == 5 and all(isinstance(v, int) and 0 <= v <= 3 for v in T)):
            problems.append(f"{item['name']}: bad T {exp.post_id}/{exp.chunk_id}")
            break
        note = str(rec.get("note", "")).strip()
        if not note:
            problems.append(f"{item['name']}: empty note {exp.post_id}/{exp.chunk_id}")
            break
        found[(exp.post_id, exp.chunk_id)] = (T, note)

print("problems:", len(problems))
for p in problems[:20]:
    print(" -", p)
if problems:
    raise SystemExit(1)

# every selected vi/mixed row must be present
selected = src[src.action.isin(["vi", "vi-en"])]
missing = [k for k in zip(selected.post_id, selected.chunk_id) if k not in found]
print("selected", len(selected), "labeled", len(found), "missing", len(missing))
if missing:
    raise SystemExit(f"missing labels for {len(missing)} rows")

out = src.copy()
for c in LABELS:
    out[c] = ""
out["note"] = ""
for i, row in out.iterrows():
    key = (row["post_id"], row["chunk_id"])
    if key not in found:
        continue
    T, note = found[key]
    for c, v in zip(LABELS, T):
        out.at[i, c] = str(v)
    out.at[i, "note"] = note

out.to_csv(TRAIN / "text_chunks_labelled.csv", index=False, encoding="utf-8-sig")
print("wrote", TRAIN / "text_chunks_labelled.csv", len(out))
print("labeled rows", int((out.note != "").sum()), "blank rows", int((out.note == "").sum()))
print(out[LABELS].apply(lambda s: pd.to_numeric(s, errors="coerce")).describe().to_string())

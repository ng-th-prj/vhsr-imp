import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "reddit_scrape"
BASE = DATA / "labeling" / "train_text_chunks_round1"
PROCESSED = DATA / "processed"
DRAFT = DATA / "labeling" / "train_text_chunks_draft"
CATS = ["individuals", "groups", "religion_creed", "race_ethnicity", "politics"]
LABEL_COLS = [f"{c}_text" for c in CATS]

vi = pd.read_csv(DRAFT / "text_chunks_vi.csv", dtype=str, keep_default_na=False)
all_chunks = pd.read_csv(PROCESSED / "text_chunks_all.csv", dtype=str, keep_default_na=False)
index = json.loads((BASE / "index.json").read_text(encoding="utf-8"))

labels = {}
problems = []
for item in index:
    # index.json keeps the pre-restructure absolute paths; the batches live in BASE now.
    slice_df = pd.read_csv(BASE / Path(item["path"]).name, dtype=str, keep_default_na=False)
    out_path = BASE / Path(item["output"]).name
    if not out_path.is_file():
        problems.append(f'missing {out_path}')
        continue
    rows = json.loads(out_path.read_text(encoding="utf-8"))
    if len(rows) != len(slice_df):
        problems.append(f'{item["name"]}: count {len(rows)} != {len(slice_df)}')
        continue
    for expected, rec in zip(slice_df.itertuples(index=False), rows):
        if rec.get("post_id") != expected.post_id or rec.get("chunk_id") != expected.chunk_id:
            problems.append(f'{item["name"]}: mismatch {expected.post_id}/{expected.chunk_id}')
            break
        T = rec.get("T")
        if not (isinstance(T, list) and len(T) == 5 and all(isinstance(v, int) and 0 <= v <= 3 for v in T)):
            problems.append(f'{item["name"]}: bad T {expected.post_id}/{expected.chunk_id}')
            break
        note = str(rec.get("note", "")).strip()
        if not note:
            problems.append(f'{item["name"]}: empty note {expected.post_id}/{expected.chunk_id}')
            break
        labels[(expected.post_id, expected.chunk_id)] = (T, note)

print("problems:", len(problems))
for p in problems[:20]:
    print(" -", p)
if problems:
    raise SystemExit(1)

assert len(labels) == len(vi), (len(labels), len(vi))


def apply(df):
    out = df.copy()
    for c in LABEL_COLS:
        out[c] = ""
    out["note"] = ""
    for i, row in out.iterrows():
        key = (row["post_id"], row["chunk_id"])
        if key not in labels:
            continue
        T, note = labels[key]
        for c, value in zip(LABEL_COLS, T):
            out.at[i, c] = value
        out.at[i, "note"] = note
    return out


vi_labeled = apply(vi)
all_labeled = apply(all_chunks)
vi_labeled.to_csv(DRAFT / "text_chunks_vi_labeled.csv", index=False, encoding="utf-8-sig")
all_labeled.to_csv(DRAFT / "text_chunks_all_labeled.csv", index=False, encoding="utf-8-sig")
print("wrote", DRAFT / "text_chunks_vi_labeled.csv", len(vi_labeled))
print("wrote", DRAFT / "text_chunks_all_labeled.csv", len(all_labeled))
print("labeled vi/mixed:", (vi_labeled["note"] != "").sum())
print("unlabeled en/review/all:", (all_labeled["note"] == "").sum())
print(vi_labeled[LABEL_COLS].apply(lambda s: pd.to_numeric(s, errors="coerce")).describe().to_string())

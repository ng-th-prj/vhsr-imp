import json
import sys
from pathlib import Path

import pandas as pd  # pyright: ignore[reportMissingImports]

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "reddit_scrape"
TEST_DIR = DATA / "test"
TRAIN_DIR = DATA / "train"
WORK_DIR = DATA / "labeling" / "train_images"
SOURCE = TRAIN_DIR / "images.csv"
OUTPUT = TRAIN_DIR / "images_labeled.csv"
TEST_DATA = TEST_DIR / "multimodal-test-data.csv"

BATCH_SIZE = 40
CATEGORIES = ["individuals", "groups", "religion_creed", "race_ethnicity", "politics"]
IMAGE_COLUMNS = [f"{c}_image" for c in CATEGORIES]
# Single-image test posts with human-reviewed image levels, chosen to cover levels 2/3 per category.
EXAMPLE_ROWS = [41, 15, 54, 47, 139, 336, 30, 13, 84, 17, 2]

RUBRIC = """# Training-image labeling rubric — 5 targets, IMAGE ONLY

Label every image in your assigned batch file. One record per image.

## Level scale (per target)
- 0 NORMAL: target absent / unrelated.
- 1 CLEAN: target present/depicted/mentioned, no offensive content and no offensive intent toward it.
- 2 OFFENSIVE: target present, offensive/vulgar/hostile content but not intended to insult that target.
- 3 HATE: target present and the image intends to insult/attack it, including sarcasm, memes, caricature, metaphor without profanity.

## Categories (order of the "I" array)
1. individuals: a specific person — named, recognizable public figure, username, or clearly one person in context.
2. groups: a group, collective, community, organization, or generalized class of people.
3. religion_creed: a religion, belief system, or religious people.
4. race_ethnicity: race, ethnicity, region, nationality, or ethnic/national group (only when that group is the target, not incidental country mentions).
5. politics: government, state agencies, leaders, parties, policies, political actors.

## Rules
- Judge ONLY the image content, including all visible text (screenshots, captions, comments, memes). You have no post text; do not guess it.
- Neutral news screenshots/photos are usually 0 or 1, not 3. Use 2/3 only when the image itself carries offensive/hostile content.
- Political authorities as a collective may be groups=3 and politics=3.
- Slurs common in this Vietnamese subreddit context (e.g. "bò đỏ", "3 que", "hồng ngưu", "bưng bô", "cộng sản" used as insult, "khựa", "tàu khựa", "parky") signal hostility toward the referenced target.
- Visible text that is English-only (no Vietnamese) and no other target content: all 0, note "NaN".
- Unreadable/blank/corrupt image: all 0, note "unreadable".
- Each image is independent; do not copy labels from sibling images of the same post without looking.

## Output schema
Write a JSON array to the batch's `output` path, one record per image in batch order:
{"image_id": str, "I": [individuals, groups, religion_creed, race_ethnicity, politics], "note": str}
Values are integers 0–3. note: one concise Vietnamese sentence on the key evidence (or "NaN"/"unreadable" as above).
Do not add fields, omit images, or touch any other file.

## Calibration
EXAMPLES.json lists human-reviewed test images (paths absolute) with their image levels. Look at a few before starting.
Typical image distribution on the test set: most images are 0 for religion/race; politics 1 is very common; level 3 is rare (~5–7%).
"""


def prepare() -> None:
    df = pd.read_csv(SOURCE, dtype=str, keep_default_na=False)
    df = df.sort_values(["post_id", "image_id"]).reset_index(drop=True)
    missing = [p for p in df["image_path"] if not (TRAIN_DIR / p).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} image files missing, e.g. {missing[:3]}")

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    (WORK_DIR / "RUBRIC.md").write_text(RUBRIC, encoding="utf-8")

    test = pd.read_csv(TEST_DATA, dtype=str, keep_default_na=False)
    examples = [
        {
            "path": str(TEST_DIR / test.at[i, "image"]),
            "I": [int(test.at[i, c]) for c in IMAGE_COLUMNS],
        }
        for i in EXAMPLE_ROWS
    ]
    (WORK_DIR / "EXAMPLES.json").write_text(json.dumps(examples, ensure_ascii=False, indent=1), encoding="utf-8")

    index = []
    for start in range(0, len(df), BATCH_SIZE):
        chunk = df.iloc[start : start + BATCH_SIZE]
        name = f"batch_{start // BATCH_SIZE + 1:03d}"
        records = [
            {"image_id": r.image_id, "post_id": r.post_id, "path": str(TRAIN_DIR / r.image_path)}
            for r in chunk.itertuples()
        ]
        path = WORK_DIR / f"{name}.json"
        path.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
        index.append({"name": name, "path": str(path), "output": str(WORK_DIR / f"{name}_labels.json"), "n": len(records)})
    (WORK_DIR / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    print(f"{len(df)} images -> {len(index)} batches in {WORK_DIR}")


def validate(entry: dict) -> list[dict]:
    # index.json keeps the pre-restructure absolute paths; the batches live in WORK_DIR now.
    expected = [r["image_id"] for r in json.loads((WORK_DIR / Path(entry["path"]).name).read_text(encoding="utf-8"))]
    out = WORK_DIR / Path(entry["output"]).name
    if not out.exists():
        raise ValueError("missing output")
    labels = json.loads(out.read_text(encoding="utf-8"))
    got = [r.get("image_id") for r in labels]
    if got != expected:
        raise ValueError(f"image_id mismatch: {len(got)} vs {len(expected)} expected")
    for r in labels:
        if set(r) != {"image_id", "I", "note"}:
            raise ValueError(f"{r.get('image_id')}: fields {sorted(r)}")
        levels = r["I"]
        if len(levels) != 5 or not all(isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 3 for v in levels):
            raise ValueError(f"{r['image_id']}: bad levels {levels}")
        if not isinstance(r["note"], str):
            raise ValueError(f"{r['image_id']}: note not str")
    return labels


def merge() -> None:
    index = json.loads((WORK_DIR / "index.json").read_text(encoding="utf-8"))
    labels, failed = {}, []
    for entry in index:
        try:
            for r in validate(entry):
                labels[r["image_id"]] = r
        except (ValueError, json.JSONDecodeError) as exc:
            failed.append(f"{entry['name']}: {exc}")
    if failed:
        print("\n".join(failed))
        raise SystemExit(f"{len(failed)} invalid batches; nothing written")

    df = pd.read_csv(SOURCE, dtype=str, keep_default_na=False)
    if set(df["image_id"]) != set(labels):
        raise SystemExit("label image_ids do not match images.csv")
    for col_i, col in enumerate(IMAGE_COLUMNS):
        df[col] = [labels[k]["I"][col_i] for k in df["image_id"]]
    df["note"] = df["image_id"].map(lambda k: labels[k]["note"])
    df.to_csv(OUTPUT, index=False, encoding="utf-8-sig", lineterminator="\n")
    print(f"wrote {OUTPUT}: {len(df)} rows")
    for col in IMAGE_COLUMNS:
        print(col, df[col].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    {"prepare": prepare, "merge": merge}[sys.argv[1]]()

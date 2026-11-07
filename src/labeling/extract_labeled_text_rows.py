"""Extract labeled text/paragraph rows from text_chunks_labelled.csv.

Run with: uv run python src/labeling/extract_labeled_text_rows.py

Output: data/reddit_scrape/train/text_chunks_training.csv
"""

from pathlib import Path

import pandas as pd  # pyright: ignore[reportMissingImports]

BASE = Path(__file__).resolve().parents[2]
TRAIN_DATA = BASE / "data" / "reddit_scrape" / "train"
SOURCE = TRAIN_DATA / "text_chunks_labelled.csv"
OUTPUT = TRAIN_DATA / "text_chunks_training.csv"

LABELS = [
    "individuals_text",
    "groups_text",
    "religion_creed_text",
    "race_ethnicity_text",
    "politics_text",
]


def main() -> None:
    df = pd.read_csv(SOURCE, dtype=str, keep_default_na=False)
    labeled = df[df["note"].str.strip() != ""].copy()

    out = pd.DataFrame(
        {
            "post_id": labeled["post_id"],
            "chunk_id": labeled["chunk_id"],
            "chunk_type": labeled["chunk_type"],
            "text": labeled["clean_text"],
            **{column: labeled[column] for column in LABELS},
            "note": labeled["note"],
        }
    )

    assert len(out) == len(labeled)
    assert out["post_id"].notna().all()
    assert out["text"].str.len().gt(0).all()
    assert out[LABELS].apply(lambda s: s.astype(int).between(0, 3).all()).all()

    out.to_csv(OUTPUT, index=False, encoding="utf-8-sig")
    print(f"source rows: {len(df)}")
    print(f"labeled rows: {len(out)}")
    print(f"unique keys: {out[['post_id', 'chunk_id']].drop_duplicates().shape[0]}")
    print(f"titles: {(out['chunk_type'] == 'title').sum()}")
    print(f"paragraphs: {(out['chunk_type'] == 'paragraph').sum()}")
    print(f"wrote: {OUTPUT}")


if __name__ == "__main__":
    main()

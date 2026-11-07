"""Join multimodal-test-data_part*.csv into one multimodal-test-data.csv.

Run with: uv run python src/data_prep/join_multimodal_test_data.py
"""

import re
from pathlib import Path

import pandas as pd  # pyright: ignore[reportMissingImports]

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "reddit_scrape" / "test"
PATTERN = "multimodal-test-data_part*.csv"
OUTPUT = DATA / "multimodal-test-data.csv"


def part_number(path: Path) -> int:
    match = re.search(r"_part(\d+)\.csv$", path.name)
    if not match:
        raise ValueError(f"Cannot read part number from {path.name}")
    return int(match.group(1))


def main() -> None:
    files = sorted(DATA.glob(PATTERN), key=part_number)
    if not files:
        raise SystemExit(f"No files matching {PATTERN} in {DATA}")

    frames = []
    expected_columns = None
    for path in files:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        columns = frame.columns.tolist()
        if expected_columns is None:
            expected_columns = columns
        elif columns != expected_columns:
            raise SystemExit(f"Column mismatch in {path.name}")
        frames.append(frame)
        print(f"{path.name}: {len(frame)} rows")

    combined = pd.concat(frames, ignore_index=True)
    if combined["id"].duplicated().any():
        duplicates = combined.loc[combined["id"].duplicated(), "id"].head(5).tolist()
        raise SystemExit(f"Duplicate IDs: {duplicates}")
    if expected_columns is None:
        raise SystemExit("No columns loaded")

    combined.to_csv(OUTPUT, index=False, encoding="utf-8-sig", lineterminator="\n")
    print(f"wrote {OUTPUT.name}: {len(combined)} rows, {len(expected_columns)} columns, unique IDs {combined['id'].nunique()}")


if __name__ == "__main__":
    main()

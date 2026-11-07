import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "vihsd_silver"))

from llm_target_compare import FinalJudgeSchema


LEGACY_DIR = ROOT / "data" / "vithsd_cleaned" / "legacy_target_count"
PASS1_PATH = LEGACY_DIR / "train_with_target_count_m1_p1.csv"

PASS2_PATH = LEGACY_DIR / "train_with_target_count_m2_p2.csv"

OUTPUT_PATH = LEGACY_DIR / "train_with_target_count_final.csv"


def parse_target_list(value):
    if isinstance(value, list):
        return value

    if pd.isna(value):
        return []

    result = json.loads(value)

    if not isinstance(result, list):
        raise ValueError(
            f"Expected target list, got: {type(result)}"
        )

    return result


def parse_bool(value):
    if isinstance(value, bool):
        return value

    if pd.isna(value):
        raise ValueError("needs_review is missing")

    value = str(value).strip().lower()

    if value == "true":
        return True

    if value == "false":
        return False

    raise ValueError(
        f"Invalid needs_review value: {value}"
    )


def _load_merged_passes():
    pass1 = pd.read_csv(PASS1_PATH)
    pass2 = pd.read_csv(PASS2_PATH)

    required_columns = {
        "source_idx",
        "content",
        "individual",
        "group",
        "individual_targets",
        "group_targets",
        "needs_review",
    }

    for name, frame in [
        ("pass1", pass1),
        ("pass2", pass2),
    ]:
        missing = required_columns - set(frame.columns)

        if missing:
            raise RuntimeError(
                f"{name} missing columns: {sorted(missing)}"
            )

    merged = pass1.merge(
        pass2,
        on="source_idx",
        suffixes=("_p1", "_p2"),
        how="inner",
        validate="one_to_one",
    )
    merged = merged.sort_values("source_idx")

    if len(merged) != len(pass1) or len(merged) != len(pass2):
        raise RuntimeError(
            "Pass 1 and Pass 2 do not contain the same source_idx rows."
        )

    return merged


def _processed_source_indices():
    if not OUTPUT_PATH.exists():
        return set()

    existing = pd.read_csv(OUTPUT_PATH)

    if "source_idx" not in existing.columns:
        return set()

    return set(
        existing["source_idx"]
        .dropna()
        .astype(int)
        .tolist()
    )


def _adjudicate(row):
    idx = int(row["source_idx"])
    text1 = row["content_p1"]
    text2 = row["content_p2"]

    if pd.isna(text1) or pd.isna(text2):
        raise ValueError("Content is missing")

    text1 = str(text1)
    text2 = str(text2)

    if text1 != text2:
        raise ValueError(
            f"Content mismatch for source_idx={idx}"
        )

    annotation_1 = {
        "individual_count": int(row["individual_p1"]),
        "group_count": int(row["group_p1"]),
        "individual_targets": parse_target_list(
            row["individual_targets_p1"]
        ),
        "group_targets": parse_target_list(
            row["group_targets_p1"]
        ),
        "needs_review": parse_bool(row["needs_review_p1"]),
    }

    annotation_2 = {
        "individual_count": int(row["individual_p2"]),
        "group_count": int(row["group_p2"]),
        "individual_targets": parse_target_list(
            row["individual_targets_p2"]
        ),
        "group_targets": parse_target_list(
            row["group_targets_p2"]
        ),
        "needs_review": parse_bool(row["needs_review_p2"]),
    }

    judge = FinalJudgeSchema()
    judge.llm_call(
        text=text1,
        annotation_1=annotation_1,
        annotation_2=annotation_2,
    )
    final = judge.to_dict()

    return {
        "source_idx": idx,
        "content": text1,
        "p1_individual": annotation_1["individual_count"],
        "p1_group": annotation_1["group_count"],
        "p1_individual_targets": json.dumps(
            annotation_1["individual_targets"],
            ensure_ascii=False,
        ),
        "p1_group_targets": json.dumps(
            annotation_1["group_targets"],
            ensure_ascii=False,
        ),
        "p1_needs_review": annotation_1["needs_review"],
        "p2_individual": annotation_2["individual_count"],
        "p2_group": annotation_2["group_count"],
        "p2_individual_targets": json.dumps(
            annotation_2["individual_targets"],
            ensure_ascii=False,
        ),
        "p2_group_targets": json.dumps(
            annotation_2["group_targets"],
            ensure_ascii=False,
        ),
        "p2_needs_review": annotation_2["needs_review"],
        "individual": final["individual_count"],
        "group": final["group_count"],
        "individual_targets": json.dumps(
            final["individual_targets"],
            ensure_ascii=False,
        ),
        "group_targets": json.dumps(
            final["group_targets"],
            ensure_ascii=False,
        ),
        "needs_review": final["needs_review"],
    }


def _append_row(row):
    write_header = not OUTPUT_PATH.exists() or OUTPUT_PATH.stat().st_size == 0
    pd.DataFrame([row]).to_csv(
        OUTPUT_PATH,
        mode="a",
        header=write_header,
        index=False,
    )


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of concurrent OpenRouter requests (default: 4)",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    return args


def main():
    args = _parse_args()
    merged = _load_merged_passes()
    processed = _processed_source_indices()
    pending = [
        row
        for _, row in merged.iterrows()
        if int(row["source_idx"]) not in processed
    ]

    print(
        f"Rows: {len(merged)} | "
        f"Already processed: {len(processed)} | "
        f"Workers: {args.workers}"
    )

    next_submit = 0
    next_write = 0
    futures = {}
    executor = ThreadPoolExecutor(max_workers=args.workers)

    try:
        while next_submit < min(args.workers, len(pending)):
            futures[next_submit] = executor.submit(
                _adjudicate,
                pending[next_submit],
            )
            next_submit += 1

        while next_write < len(pending):
            source_idx = int(pending[next_write]["source_idx"])
            future = futures.pop(next_write)

            try:
                output_row = future.result()
                _append_row(output_row)
            except Exception as exc:
                print(
                    f"[ERROR source_idx={source_idx}] "
                    f"{type(exc).__name__}: {exc}"
                )
                break

            print(
                f"[{source_idx}] "
                f"P1={output_row['p1_individual']},"
                f"{output_row['p1_group']} | "
                f"P2={output_row['p2_individual']},"
                f"{output_row['p2_group']} | "
                f"FINAL={output_row['individual']},"
                f"{output_row['group']} | "
                f"review={output_row['needs_review']}"
            )
            next_write += 1

            if next_submit < len(pending):
                futures[next_submit] = executor.submit(
                    _adjudicate,
                    pending[next_submit],
                )
                next_submit += 1
    finally:
        for future in futures.values():
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)


if __name__ == "__main__":
    main()

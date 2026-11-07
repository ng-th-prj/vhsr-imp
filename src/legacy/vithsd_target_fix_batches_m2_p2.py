import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "vihsd_silver"))

from llm_target_fix_m2_p2 import TargetCountSchema


INPUT_PATH = ROOT / "data" / "vithsd_cleaned" / "raw" / "train.xlsx.csv"
OUTPUT_PATH = ROOT / "data" / "vithsd_cleaned" / "legacy_target_count" / "train_with_target_count_m2_p2.csv"


def _resume_index(output_path):
    if not output_path.exists() or output_path.stat().st_size == 0:
        return 0

    existing = pd.read_csv(output_path, usecols=["source_idx"])
    if existing.empty:
        return 0
    return int(existing["source_idx"].max()) + 1


def _annotate(idx, text):
    annotation = TargetCountSchema()
    annotation.llm_call(text)

    return {
        "source_idx": idx,
        "content": text,
        "individual": annotation.individual_count,
        "group": annotation.group_count,
        "individual_targets": json.dumps(
            annotation.individual_targets,
            ensure_ascii=False,
        ),
        "group_targets": json.dumps(
            annotation.group_targets,
            ensure_ascii=False,
        ),
        "needs_review": annotation.needs_review,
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
    df = pd.read_csv(INPUT_PATH)
    df.drop(columns=["Unnamed: 0"], inplace=True, errors="ignore")
    start_idx = _resume_index(OUTPUT_PATH)

    print(
        f"Starting from row {start_idx}/{len(df)} "
        f"with {args.workers} workers"
    )

    next_submit = start_idx
    next_write = start_idx
    futures = {}

    executor = ThreadPoolExecutor(max_workers=args.workers)
    try:
        while next_submit < min(start_idx + args.workers, len(df)):
            futures[next_submit] = executor.submit(
                _annotate,
                next_submit,
                df.at[next_submit, "content"],
            )
            next_submit += 1

        while next_write < len(df):
            future = futures.pop(next_write)
            try:
                row = future.result()
            except Exception as exc:
                print(
                    f"[ERROR row {next_write}] "
                    f"{type(exc).__name__}: {exc}"
                )
                break

            _append_row(row)
            print(
                f"[{next_write + 1}/{len(df)}] "
                f"individual={row['individual']} "
                f"group={row['group']} "
                f"needs_review={row['needs_review']}"
            )
            next_write += 1

            if next_submit < len(df):
                futures[next_submit] = executor.submit(
                    _annotate,
                    next_submit,
                    df.at[next_submit, "content"],
                )
                next_submit += 1
    finally:
        for future in futures.values():
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)


if __name__ == "__main__":
    main()

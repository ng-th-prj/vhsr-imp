import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import pandas as pd

from llm_target_fix_m1_p1 import TargetLevelSchema


# Split CSVs (train.csv, dev.csv, test.csv) are read from the raw ViHSD clone.
ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = ROOT / "data" / "vihsd" / "raw"
SILVER_DIR = ROOT / "data" / "vihsd" / "silver"


def _resume_index(output_path):
    # Resume at max(source_idx)+1: rows are appended in order, and only the index column is read.
    if not output_path.exists() or output_path.stat().st_size == 0:
        return 0

    existing = pd.read_csv(output_path, usecols=["source_idx"])
    if existing.empty:
        return 0
    return int(existing["source_idx"].max()) + 1


def _annotate(idx, text):
    # One LLM call per row; returns the flat record appended to the CSV.
    annotation = TargetLevelSchema()
    annotation.llm_call(text)

    return {
        "source_idx": idx,
        "content": text,
        **annotation.levels,
        "debug": json.dumps(
            annotation.debug,
            ensure_ascii=False,
        ),
        "needs_review": annotation.needs_review,
    }


def _append_row(output_path, row):
    # Append one row, writing the header only when the file is new or empty.
    write_header = (
        not output_path.exists()
        or output_path.stat().st_size == 0
    )
    pd.DataFrame([row]).to_csv(
        output_path,
        mode="a",
        header=write_header,
        index=False,
    )


def _parse_args():
    # CLI: split selection, concurrency, and an optional slice/output override.
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split",
        choices=["train", "dev", "test"],
        default="dev",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=6,
        help="Number of concurrent OpenRouter requests (default: 6)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process at most this many pending rows",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )
    args = parser.parse_args()

    # Fail fast on nonsensical concurrency or slice sizes.
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    return args


def main():
    args = _parse_args()

    # Read the selected split; output defaults to a pass-specific CSV unless --output is set.
    input_path = INPUT_DIR / f"{args.split}.csv"
    output_path = args.output or SILVER_DIR / f"vihsd_{args.split}_m1_p1.csv"

    df = pd.read_csv(input_path)

    # source_idx is read_csv's 0..n-1 index, so it keys df.at; --limit counts pending rows.
    start_idx = _resume_index(output_path)
    end_idx = len(df)
    if args.limit is not None:
        end_idx = min(len(df), start_idx + args.limit)

    print(
        f"Pass 1 | split={args.split} | rows={len(df)} | "
        f"start={start_idx} end={end_idx} | "
        f"workers={args.workers} | output={output_path}"
    )

    # Ordered window: futures keyed by source_idx, written strictly in order; max+1 resume holds.
    next_submit = start_idx
    next_write = start_idx
    futures = {}
    executor = ThreadPoolExecutor(max_workers=args.workers)

    try:
        # Prime the window with up to `workers` pending rows.
        while next_submit < min(
            start_idx + args.workers, end_idx
        ):
            futures[next_submit] = executor.submit(
                _annotate,
                next_submit,
                df.at[next_submit, "free_text"],
            )
            next_submit += 1

        # Drain in order: a later finished row waits in futures until its predecessor is written.
        while next_write < end_idx:
            future = futures.pop(next_write)

            try:
                row = future.result()
            except Exception as exc:
                # Stop at first failure: a hole breaks max+1 resume, so the next run retries it.
                print(
                    f"[ERROR row {next_write}] "
                    f"{type(exc).__name__}: {exc}"
                )
                break

            # Append immediately so a crash loses only in-flight rows.
            _append_row(output_path, row)
            print(
                f"[{next_write + 1}/{len(df)}] "
                f"ind={row['individuals']} "
                f"grp={row['groups']} "
                f"rel={row['religion_creed']} "
                f"race={row['race_ethnicity']} "
                f"pol={row['politics']} "
                f"review={row['needs_review']}"
            )
            next_write += 1

            # Slide the window: refill the slot just freed by this write.
            if next_submit < end_idx:
                futures[next_submit] = executor.submit(
                    _annotate,
                    next_submit,
                    df.at[next_submit, "free_text"],
                )
                next_submit += 1
    finally:
        # Cancel not-yet-started futures and wait for in-flight calls.
        for future in futures.values():
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)


if __name__ == "__main__":
    main()

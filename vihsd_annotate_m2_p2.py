import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import pandas as pd

from llm_target_fix_m2_p2 import TargetLevelSchema


INPUT_DIR = Path("datasets/vihsd")


def _resume_index(output_path):
    if not output_path.exists() or output_path.stat().st_size == 0:
        return 0

    existing = pd.read_csv(output_path, usecols=["source_idx"])
    if existing.empty:
        return 0
    return int(existing["source_idx"].max()) + 1


def _annotate(idx, text):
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
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    return args


def main():
    args = _parse_args()
    input_path = INPUT_DIR / f"{args.split}.csv"
    output_path = args.output or Path(
        f"vihsd_{args.split}_m2_p2.csv"
    )

    df = pd.read_csv(input_path)
    start_idx = _resume_index(output_path)
    end_idx = len(df)
    if args.limit is not None:
        end_idx = min(len(df), start_idx + args.limit)

    print(
        f"Pass 2 | split={args.split} | rows={len(df)} | "
        f"start={start_idx} end={end_idx} | "
        f"workers={args.workers} | output={output_path}"
    )

    next_submit = start_idx
    next_write = start_idx
    futures = {}
    executor = ThreadPoolExecutor(max_workers=args.workers)

    try:
        while next_submit < min(
            start_idx + args.workers, end_idx
        ):
            futures[next_submit] = executor.submit(
                _annotate,
                next_submit,
                df.at[next_submit, "free_text"],
            )
            next_submit += 1

        while next_write < end_idx:
            future = futures.pop(next_write)
            try:
                row = future.result()
            except Exception as exc:
                print(
                    f"[ERROR row {next_write}] "
                    f"{type(exc).__name__}: {exc}"
                )
                break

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

            if next_submit < end_idx:
                futures[next_submit] = executor.submit(
                    _annotate,
                    next_submit,
                    df.at[next_submit, "free_text"],
                )
                next_submit += 1
    finally:
        for future in futures.values():
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)


if __name__ == "__main__":
    main()

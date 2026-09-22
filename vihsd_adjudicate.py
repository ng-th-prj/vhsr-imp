import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import pandas as pd

from llm_target_compare import FinalJudgeSchema
from vihsd_common import CATEGORIES


def _parse_debug(value):
    if isinstance(value, str):
        return json.loads(value)
    if isinstance(value, dict):
        return value
    return {
        category: {"targets": [], "reason": ""}
        for category in CATEGORIES
    }


def _levels(row, prefix):
    return tuple(
        int(row[f"{category}_{prefix}"])
        for category in CATEGORIES
    )


def _annotation(row, prefix):
    return {
        **{
            category: int(row[f"{category}_{prefix}"])
            for category in CATEGORIES
        },
        "debug": _parse_debug(row[f"debug_{prefix}"]),
        "needs_review": bool(row[f"needs_review_{prefix}"]),
    }


def _resume_index(output_path):
    if not output_path.exists() or output_path.stat().st_size == 0:
        return 0

    existing = pd.read_csv(output_path, usecols=["source_idx"])
    if existing.empty:
        return 0
    return int(existing["source_idx"].max()) + 1


def _load_merged_passes(pass1_path, pass2_path):
    pass1 = pd.read_csv(pass1_path)
    pass2 = pd.read_csv(pass2_path)

    required = {
        "source_idx",
        "content",
        "debug",
        "needs_review",
        *CATEGORIES,
    }

    for name, frame in [("pass1", pass1), ("pass2", pass2)]:
        missing = required - set(frame.columns)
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

    if (merged["content_p1"] != merged["content_p2"]).any():
        raise RuntimeError("Pass 1 and Pass 2 content mismatch")

    return merged


def _adjudicate(row):
    annotation_1 = _annotation(row, "p1")
    annotation_2 = _annotation(row, "p2")

    if _levels(row, "p1") == _levels(row, "p2"):
        final = {
            **{
                category: annotation_1[category]
                for category in CATEGORIES
            },
            "debug": annotation_1["debug"],
            "needs_review": (
                annotation_1["needs_review"]
                or annotation_2["needs_review"]
            ),
        }
        judged = False
    else:
        judge = FinalJudgeSchema()
        judge.llm_call(
            text=str(row["content_p1"]),
            annotation_1=annotation_1,
            annotation_2=annotation_2,
        )
        final = judge.to_dict()
        judged = True

    output = {
        "source_idx": int(row["source_idx"]),
        "content": row["content_p1"],
    }

    for prefix, annotation in [
        ("p1", annotation_1),
        ("p2", annotation_2),
    ]:
        for category in CATEGORIES:
            output[f"{prefix}_{category}"] = annotation[category]
        output[f"{prefix}_debug"] = json.dumps(
            annotation["debug"],
            ensure_ascii=False,
        )
        output[f"{prefix}_needs_review"] = annotation["needs_review"]

    for category in CATEGORIES:
        output[category] = final[category]
    output["debug"] = json.dumps(
        final["debug"],
        ensure_ascii=False,
    )
    output["needs_review"] = final["needs_review"]
    output["judged"] = judged

    return output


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
    parser.add_argument("--pass1", type=Path, default=None)
    parser.add_argument("--pass2", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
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
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    return args


def main():
    args = _parse_args()
    pass1_path = args.pass1 or Path(
        f"vihsd_{args.split}_m1_p1.csv"
    )
    pass2_path = args.pass2 or Path(
        f"vihsd_{args.split}_m2_p2.csv"
    )
    output_path = args.output or Path(
        f"vihsd_{args.split}_final.csv"
    )

    merged = _load_merged_passes(pass1_path, pass2_path)
    processed = _resume_index(output_path)
    pending = merged[merged["source_idx"] >= processed]

    if args.limit is not None:
        pending = pending.head(args.limit)

    print(
        f"Judge | split={args.split} | merged={len(merged)} | "
        f"already={len(merged) - len(merged[merged['source_idx'] >= processed])} | "
        f"pending={len(pending)} | workers={args.workers} | "
        f"output={output_path}"
    )

    rows = list(pending.iterrows())
    next_submit = 0
    next_write = 0
    futures = {}
    executor = ThreadPoolExecutor(max_workers=args.workers)

    try:
        while next_submit < min(args.workers, len(rows)):
            futures[next_submit] = executor.submit(
                _adjudicate, rows[next_submit][1]
            )
            next_submit += 1

        while next_write < len(rows):
            source_idx = int(rows[next_write][1]["source_idx"])
            future = futures.pop(next_write)

            try:
                output_row = future.result()
            except Exception as exc:
                print(
                    f"[ERROR source_idx={source_idx}] "
                    f"{type(exc).__name__}: {exc}"
                )
                break

            _append_row(output_path, output_row)
            print(
                f"[{source_idx}] "
                f"P1={[output_row[f'p1_{c}'] for c in CATEGORIES]} | "
                f"P2={[output_row[f'p2_{c}'] for c in CATEGORIES]} | "
                f"FINAL={[output_row[c] for c in CATEGORIES]} | "
                f"judged={output_row['judged']} | "
                f"review={output_row['needs_review']}"
            )
            next_write += 1

            if next_submit < len(rows):
                futures[next_submit] = executor.submit(
                    _adjudicate, rows[next_submit][1]
                )
                next_submit += 1
    finally:
        for future in futures.values():
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)


if __name__ == "__main__":
    main()

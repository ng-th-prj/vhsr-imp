"""Build the scrapped_v1 training pool from gold + filtered LLM silver labels.

Policy (matches learn/audit_report.py):
- gold train gets weight 1.0 and its labels are authoritative;
- silver contents overlapping gold dev/test are dropped (evaluation leakage);
- silver contents already in gold train are dropped (gold wins);
- few-shot contents and needs_review rows are dropped;
- duplicate contents with conflicting labels are dropped entirely;
- identical-label silver duplicates keep one row.

Silver rows carry a lower per-example weight. Default 0.5 uniform; the
judge-adjudicated tier can be down-weighted further with --judged-mult.

Usage:
    uv run python src/vihsd_silver/scrapped_v1_build_train.py
    uv run python src/vihsd_silver/scrapped_v1_build_train.py --silver-weight 0.25
    uv run python src/vihsd_silver/scrapped_v1_build_train.py --silver-weight 0.5 --judged-mult 0.5
"""

import argparse
from pathlib import Path

import pandas as pd

from vihsd_common import CATEGORIES
from vihsd_few_shot import EXCLUDED_CONTENTS

BASE = Path(__file__).resolve().parents[2]
GOLD_DIR = BASE / "data" / "vithsd_cleaned"
SILVER_DIR = BASE / "data" / "vihsd" / "silver"
POOL_PATH = BASE / "runs/scrapped_v1/scrapped_v1_train.csv"
META_PATH = BASE / "runs/scrapped_v1/scrapped_v1_train_meta.json"


# Loading

def _load(path):
    frame = pd.read_csv(path)
    # Normalise content eagerly: downstream filters and the join key compare trimmed strings.
    frame["content"] = frame["content"].astype(str).str.strip()
    return frame


def _load_gold(split):
    frame = _load(GOLD_DIR / f"vithsd_{split}_gold.csv")
    frame["key"] = frame["content"]
    return frame


def _load_silver(silver_dev, silver_test):
    frames = []
    # Pool both silver splits; silver_split stays as provenance for review and duplicate reporting.
    for split, path in (("dev", silver_dev), ("test", silver_test)):
        frame = _load(path)
        frame["silver_split"] = split
        frames.append(frame)

    silver = pd.concat(frames, ignore_index=True)
    silver["key"] = silver["content"]

    # Stable order for duplicate reporting; ascending sort prefers clean rows, then split/source order.
    return silver.sort_values(
        ["needs_review", "judged", "silver_split", "source_idx"], kind="stable"
    )


def _report(name, frame, removed=None):
    # One-line row count; removed is shown only for filters that track it.
    suffix = f" removed={removed}" if removed is not None else ""
    print(f"{name:28s} rows={len(frame):5d}{suffix}")


# Pool construction

def build(
    silver_weight,
    judged_mult,
    silver_dev=SILVER_DIR / "vihsd_dev_final.csv",
    silver_test=SILVER_DIR / "vihsd_test_final.csv",
):
    # Load sources
    gold_train = _load_gold("train")
    gold_dev = _load_gold("dev")
    gold_test = _load_gold("test")
    silver = _load_silver(silver_dev, silver_test)

    # Gold rows are always kept at full weight and carry no silver provenance.
    gold_train["source"] = "gold"
    gold_train["judged"] = False
    gold_train["silver_split"] = ""
    gold_train["source_idx"] = -1
    gold_train["weight"] = 1.0

    # Sequential silver filters mutate remaining in order; report order matches, each count exclusive.
    removals = {}
    remaining = silver.copy()

    def remove(name, mask):
        nonlocal remaining
        removals[name] = int(mask.sum())
        remaining = remaining[~mask].copy()

    # 1. Evaluation leakage: silver dev/test contents that also appear in gold dev/test never enter training.
    remove("gold_dev_test_overlap", remaining["key"].isin(set(gold_dev["key"]) | set(gold_test["key"])))
    # 2. Gold wins over train: drop silver copies so labels are not duplicated with different provenance.
    remove("gold_train_overlap", remaining["key"].isin(set(gold_train["key"])))
    # 3. Few-shot examples are reserved for prompt construction; training on them would leak demonstrations.
    remove("fewshot_examples", remaining["key"].isin(EXCLUDED_CONTENTS))
    # 4. Rows flagged for human review are not trusted as labels.
    remove("needs_review", remaining["needs_review"].astype(bool))
    # 5. Whitespace-only content became "" during normalisation and cannot be trained on or matched.
    remove("empty_content", remaining["key"].eq(""))

    # 6. Contradictory duplicates: differing label vectors drop all copies; computed over the full silver.
    variety = silver.groupby("key")[CATEGORIES].nunique().max(axis=1)
    conflicting = set(variety[variety > 1].index)
    remove("conflicting_duplicates", remaining["key"].isin(conflicting))

    # 7. Identical-label duplicates are harmless; keep the stable representative from _load_silver.
    duplicate_mask = remaining.duplicated("key", keep="first")
    removals["identical_duplicates"] = int(duplicate_mask.sum())
    remaining = remaining[~duplicate_mask].copy()

    # Invariants: one row per content, no dev/test leakage, every input silver row accounted for exactly once.
    assert remaining["key"].is_unique
    assert not set(remaining["key"]) & (set(gold_dev["key"]) | set(gold_test["key"]))
    assert sum(removals.values()) + len(remaining) == len(silver)

    # Silver weights: all rows start at silver_weight; adjudicated rows get an extra multiplier (default 1.0).
    remaining["source"] = "silver"
    remaining["weight"] = silver_weight
    judged = remaining["judged"].astype(bool)
    remaining.loc[judged, "weight"] = silver_weight * judged_mult

    # Assemble pool
    columns = [
        "content", *CATEGORIES, "weight", "source", "judged",
        "silver_split", "source_idx",
    ]
    pool = pd.concat(
        [gold_train[columns], remaining[columns]], ignore_index=True
    )
    # Defensive pass: rows can still be empty after per-source filters, and training requires numeric labels.
    pool = pool[pool["content"].str.strip() != ""].reset_index(drop=True)
    pool[CATEGORIES] = pool[CATEGORIES].astype(int)
    pool["weight"] = pool["weight"].astype(float)
    assert pool["content"].is_unique
    assert pool["weight"].gt(0).all()

    # Console report
    print("\n=== silver filter report (sequential) ===")
    for name, count in removals.items():
        print(f"  {name:28s} removed={count:5d}")
    print(f"  {'kept silver':28s} rows={len(remaining):5d}")

    print("\n=== training pool ===")
    _report("gold", gold_train)
    _report("silver", remaining)
    _report("total", pool)
    print("gold effective mass      :", round(float(gold_train["weight"].sum()), 1))
    print("silver effective mass    :", round(float(remaining["weight"].sum()), 1))
    total_mass = float(pool["weight"].sum())
    print("silver share of mass     :", f"{float(remaining['weight'].sum()) / total_mass:.1%}")

    print("\nweight by source/tier:")
    print(pool.groupby(["source", "judged"])["weight"].agg(["count", "sum"]).to_string())

    # Per-category positives before/after silver: silver should add rare-label coverage, not duplicate gold.
    print("\nlevel>0 counts:")
    counts = pd.DataFrame({
        "gold": gold_train[CATEGORIES].gt(0).sum(),
        "silver": remaining[CATEGORIES].gt(0).sum(),
    })
    counts["combined"] = counts.sum(axis=1)
    counts["increase"] = counts["combined"] / counts["gold"].replace(0, pd.NA)
    print(counts.to_string())

    # Metadata
    meta = {
        "silver_weight": float(silver_weight),
        "judged_multiplier": float(judged_mult),
        "gold_rows": int(len(gold_train)),
        "silver_rows": int(len(remaining)),
        "pool_rows": int(len(pool)),
        "silver_mass_share": float(remaining["weight"].sum() / total_mass),
        "removals": removals,
        "categories": list(CATEGORIES),
        "source_files": [
            "data/vithsd_cleaned/vithsd_train_gold.csv",
            str(silver_dev),
            str(silver_test),
        ],
    }
    return pool, meta


# CLI

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--silver-weight", type=float, default=0.5)
    parser.add_argument(
        "--judged-mult",
        type=float,
        default=1.0,
        help="Multiplier for judge-adjudicated silver rows (e.g. 0.5 halves them)",
    )
    parser.add_argument(
        "--silver-dev",
        type=Path,
        default=SILVER_DIR / "vihsd_dev_final.csv",
        help="Silver labels for the ViHSD dev split",
    )
    parser.add_argument(
        "--silver-test",
        type=Path,
        default=SILVER_DIR / "vihsd_test_final.csv",
        help="Silver labels for the ViHSD test split",
    )
    parser.add_argument("--output", type=Path, default=POOL_PATH)
    args = parser.parse_args()

    # Zero or negative weights would disable rows or invert down-weighting, so reject at the CLI boundary.
    if args.silver_weight <= 0:
        parser.error("--silver-weight must be positive")
    if args.judged_mult <= 0:
        parser.error("--judged-mult must be positive")

    import json

    pool, meta = build(
        args.silver_weight,
        args.judged_mult,
        silver_dev=args.silver_dev,
        silver_test=args.silver_test,
    )

    # Write pool and sidecar metadata together so training runs can be reproduced from the CSV alone.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pool.to_csv(args.output, index=False, encoding="utf-8")
    meta_path = args.output.with_name(args.output.stem + "_meta.json")
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"\nwrote {args.output} ({len(pool)} rows)")
    print(f"wrote {meta_path}")


if __name__ == "__main__":
    main()

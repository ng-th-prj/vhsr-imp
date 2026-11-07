import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "vihsd_silver"))

from vihsd_common import CATEGORIES
from vihsd_few_shot import EXCLUDED_CONTENTS


# ViTHSD column spelling -> the snake_case names used by CATEGORIES.
VITH_RENAME = {
    "individual": "individuals",
    "groups": "groups",
    "religion/creed": "religion_creed",
    "race/ethnicity": "race_ethnicity",
    "politics": "politics",
}


# Ground truth

def _majority(series):
    # Ties take the first mode (pandas order); fallback covers an all-NaN series where mode() is empty.
    modes = series.mode()
    if modes.empty:
        return int(series.iloc[0])
    return int(modes.iloc[0])


def _load_gt():
    frames = []
    # xlsx-derived CSVs carry an unnamed index column; drop it if present instead of assuming a schema.
    for split in ["train", "dev", "test"]:
        frame = pd.read_csv(
            ROOT / f"data/vithsd_cleaned/raw/{split}.xlsx.csv"
        )
        frame = frame.drop(
            columns=["Unnamed: 0"], errors="ignore"
        )
        frame["vith_split"] = split
        frames.append(frame)

    gt = pd.concat(frames, ignore_index=True)
    gt = gt.rename(columns=VITH_RENAME)
    gt = gt[["content", "vith_split", *CATEGORIES]]

    # Collapse duplicates across splits by per-category majority; vith_split keeps first-seen provenance.
    aggregated = gt.groupby("content", as_index=False).agg(
        {
            "vith_split": "first",
            **{category: _majority for category in CATEGORIES},
        }
    )
    aggregated = aggregated.rename(
        columns={
            category: f"gt_{category}" for category in CATEGORIES
        }
    )
    return aggregated


# Prediction access

def _levels(frame, prefix=""):
    # Pass-1/pass-2 predictions use prefixed columns; the final prediction uses bare CATEGORIES names.
    if prefix:
        return frame[[f"{prefix}_{c}" for c in CATEGORIES]]
    return frame[CATEGORIES]


# Metrics (per category; levels are 0..3 severity)

def _accuracy(pred, true):
    if not len(pred):
        return 0.0
    return float((pred == true).mean())


def _macro_f1(pred, true):
    # Macro F1 skips empty classes and classes with tp == 0, so one unlearned class cannot zero the average.
    scores = []
    for label in (0, 1, 2, 3):
        tp = int(((pred == label) & (true == label)).sum())
        fp = int(((pred == label) & (true != label)).sum())
        fn = int(((pred != label) & (true == label)).sum())
        if tp + fp + fn == 0:
            continue
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        if precision + recall:
            scores.append(
                2 * precision * recall / (precision + recall)
            )
    return float(np.mean(scores)) if scores else 0.0


def _qwk(pred, true):
    # QWK over 4 ordinal levels; n is the example count, so matrix is a raw pred x true confusion matrix.
    n = len(pred)
    if n == 0:
        return 0.0
    size = 4
    matrix = np.zeros((size, size))
    for p, t in zip(pred, true):
        matrix[int(p), int(t)] += 1

    # Squared distance normalised to [0, 1]; identical labels get weight 0.
    weights = np.array(
        [[(i - j) ** 2 for j in range(size)] for i in range(size)]
    ) / (size - 1) ** 2
    actual = (matrix * weights).sum() / n

    # Marginals yield expected counts totaling n; the later /n turns the weighted sum per-example.
    expected = np.outer(
        matrix.sum(axis=1), matrix.sum(axis=0)
    ) / n
    expected_weighted = (expected * weights).sum() / n
    if expected_weighted == 0:
        return 0.0
    return float(1 - actual / expected_weighted)


def _presence(pred, true):
    # Binary collapse: any positive level is a presence hit; this measures detection regardless of severity.
    pred = pred > 0
    true = true > 0
    tp = int((pred & true).sum())
    fp = int((pred & ~true).sum())
    fn = int((~pred & true).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return precision, recall, f1


def _exact_match(frame, prefix=""):
    # All five categories must match at once across the whole vector.
    pred = _levels(frame, prefix)
    true = frame[[f"gt_{c}" for c in CATEGORIES]]
    return float((pred.values == true.values).all(axis=1).mean())


# Reporting

def _report(frame, prefix, label):
    print(f"\n=== {label} ===")
    print(
        f"exact 5-vector match: "
        f"{_exact_match(frame, prefix):.3f}"
    )
    print(
        f"{'category':16s} {'acc':>6s} {'macroF1':>8s} "
        f"{'QWK':>6s} {'pres_P':>7s} {'pres_R':>7s} {'pres_F1':>8s}"
    )
    for category in CATEGORIES:
        pred = frame[f"{prefix}_{category}"].to_numpy() if prefix else frame[category].to_numpy()
        true = frame[f"gt_{category}"].to_numpy()
        precision, recall, f1 = _presence(pred, true)
        print(
            f"{category:16s} {_accuracy(pred, true):6.3f} "
            f"{_macro_f1(pred, true):8.3f} "
            f"{_qwk(pred, true):6.3f} "
            f"{precision:7.3f} {recall:7.3f} {f1:8.3f}"
        )


def _confusions(frame, prefix, label):
    print(f"\n=== {label}: confusion (pred rows x GT cols) ===")
    for category in CATEGORIES:
        pred = frame[f"{prefix}_{category}"].to_numpy() if prefix else frame[category].to_numpy()
        true = frame[f"gt_{category}"].to_numpy()
        # Reindex to the full 0..3 grid so missing levels show as zero cells instead of shrinking the table.
        table = pd.crosstab(
            pd.Series(pred, name="pred"),
            pd.Series(true, name="gt"),
        ).reindex(index=[0, 1, 2, 3], columns=[0, 1, 2, 3], fill_value=0)
        print(f"\n{category}")
        print(table.to_string())


# CLI

def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split",
        choices=["train", "dev", "test"],
        default="dev",
    )
    parser.add_argument("--final", type=Path, default=None)
    parser.add_argument(
        "--examples",
        type=int,
        default=12,
        help="Number of worst mismatches to print",
    )
    args = parser.parse_args()
    if args.final is None:
        args.final = ROOT / "data/vihsd/silver" / f"vihsd_{args.split}_final.csv"
    return args


def main():
    args = _parse_args()
    final = pd.read_csv(args.final)
    gt = _load_gt()

    # Inner join keeps only GT rows; dedupe stops a duplicated content from inflating every metric.
    merged = final.merge(gt, on="content", how="inner")
    merged = merged.drop_duplicates("content", keep="first")

    # Exclude few-shot examples: they are effectively training input even if present in final predictions.
    excluded_present = merged["content"].isin(EXCLUDED_CONTENTS)
    merged = merged[~excluded_present]

    print(
        f"final rows={len(final)} | overlap={len(merged)} | "
        f"excluded few-shot rows present={int(excluded_present.sum())}"
    )
    print(
        f"ViTHSD batch mix: "
        f"{merged['vith_split'].value_counts().to_dict()}"
    )

    # Subset annotated by ViTHSD dev/test: closest to a fair held-out view.
    cross_batch = merged[
        merged["vith_split"].isin(["dev", "test"])
    ]
    print(f"cross-batch subset (ViTHSD dev+test): {len(cross_batch)}")

    _report(merged, "p1", "Pass 1")
    _report(merged, "p2", "Pass 2")
    _report(merged, "", "Final")

    if len(cross_batch):
        _report(cross_batch, "", "Final (cross-batch)")

    _confusions(merged, "", "Final")

    judged = merged[merged["judged"] == True]
    print(
        f"\njudged rows: {len(judged)}/{len(merged)} "
        f"({len(judged) / len(merged):.1%})"
    )

    # ViHSD-only rows never influenced prompt/GT; max predicted level should still map to the binary label.
    vih = pd.read_csv(
        ROOT / f"data/vihsd/raw/{args.split}.csv"
    )
    vih["source_idx"] = range(len(vih))
    gt_contents = set(gt["content"])
    non_overlap = vih[~vih["free_text"].isin(gt_contents)]
    sanity = non_overlap.merge(final, on="source_idx")
    sanity["max_level"] = sanity[CATEGORIES].max(axis=1)
    print("\n=== sanity on non-overlap rows: max(level) vs ViHSD label ===")
    print(
        pd.crosstab(
            sanity["max_level"], sanity["label_id"]
        ).to_string()
    )
    # ViHSD: 1 == OFFENSIVE, 2 == HATE; expect max level 2 and 3 respectively under 0..3 severity.
    for label, expected in [(1, 2), (2, 3)]:
        subset = sanity[sanity["label_id"] == label]
        if len(subset):
            match = (subset["max_level"] == expected).mean()
            print(
                f"label={label} (OFFENSIVE=1/HATE=2): "
                f"max(level)=={expected} in {match:.3f} of "
                f"{len(subset)} rows"
            )

    # Worst mismatches
    if args.examples:
        merged = merged.copy()
        # L1 distance over the five severity levels; larger means further off.
        merged["distance"] = (
            _levels(merged).values
            - merged[[f"gt_{c}" for c in CATEGORIES]].values
        ).__abs__().sum(axis=1)
        worst = merged.sort_values(
            "distance", ascending=False
        ).head(args.examples)
        print("\n=== worst mismatches (final vs ViTHSD) ===")
        for _, row in worst.iterrows():
            print(
                f"[{int(row['source_idx'])}] "
                f"GT={[int(row[f'gt_{c}']) for c in CATEGORIES]} "
                f"FIN={[int(row[c]) for c in CATEGORIES]} "
                f"| {str(row['content'])[:90]}"
            )


if __name__ == "__main__":
    main()

# data/vithsd_cleaned/

ViTHSD (Vietnamese Targeted Hate Speech Detection, 5 targets x 3 hate levels) in the 0-3
severity scale used by every model in this repo.

```text
vithsd_cleaned/
├── raw/                       clone of the upstream ViTHSD dataset
│   ├── README.md, .git/
│   ├── train.xlsx.csv         7,000 rows (CSV export of the xlsx train split)
│   ├── dev.xlsx.csv           1,201 rows
│   └── test.xlsx.csv          1,800 rows
├── vithsd_train_gold.csv      6,698 rows
├── vithsd_dev_gold.csv        1,180 rows
├── vithsd_test_gold.csv       1,787 rows
└── legacy_target_count/       abandoned target-count annotation passes
```

## How the gold splits exist

`src/data_prep/data_prep.py` reads `raw/{train,dev,test}.xlsx.csv` and writes the three
`vithsd_*_gold.csv` files:

1. drop the exported `Unnamed: 0` index column, drop empty/`#ERROR!` contents;
2. normalise headers (`individual` -> `individuals`, `religion/creed` -> `religion_creed`, ...);
3. collapse duplicate comments by per-category majority vote (one row per `content`);
4. leakage removal: train loses every content in dev+test, dev loses every content in test,
   test is kept intact.

Columns: `content, individuals, groups, religion_creed, race_ethnicity, politics` (int 0-3).

## Consumer

`vithsd_*_gold.csv` is the ViTHSD training/dev/test set for `v0_bamibert_training.ipynb`,
`backbone_v0/v1/v2_training.ipynb`, `scrapped_v1_bamibert_training.ipynb`,
`vithsd_test_inference.ipynb`, `compare_results.ipynb`, `v3_prediction_backfill.ipynb` and the
ViTHSD regression check in `v3_text_training.ipynb`; also `src/vihsd_silver/scrapped_v1_build_train.py`
and `learn/audit_report.py`.

## legacy_target_count/

Intermediate outputs of the earlier "how many targets" annotation experiment:

- `train_with_target_count_m1_p1.csv`, `train_with_target_count_m2_p2.csv` — the two LLM passes;
- `train_with_target_count_final.csv` — pass merge/judge output;
- `train_with_target_count_final_needs_review.csv`, `train_with_target_count_final_scrap.csv` — splits of that merge.

Producers: `src/legacy/vithsd_target_fix_batches_m1_p1.py`,
`vithsd_target_fix_batches_m2_p2.py`, `vithsd_target_fix_compare.py` and
`extract_content_target_count_final.py` (formerly `draft/legacy/*`), reading
`raw/train.xlsx.csv`. No current notebook or script consumes these files.

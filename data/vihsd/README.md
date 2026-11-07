# data/vihsd/

ViHSD (Vietnamese Hate Speech Detection: ~33k social-media comments, comment-level
HATE / OFFENSIVE / CLEAN) plus LLM silver target annotations in the ViTHSD 5-target 0-3 format.

```text
vihsd/
├── raw/                              clone of the upstream ViHSD dataset (README.md, .git/)
│   ├── train.csv                     24,048 rows (free_text, label_id)
│   ├── dev.csv                        2,672 rows
│   └── test.csv                       6,680 rows
└── silver/
    ├── vihsd_dev_m1_p1.csv            pass 1, 2,672 rows
    ├── vihsd_dev_m2_p2.csv            pass 2, 2,672 rows
    ├── vihsd_dev_final.csv            adjudicated, 2,672 rows, 24 columns
    ├── vihsd_test_m1_p1.csv           pass 1, 6,680 rows
    ├── vihsd_test_m2_p2.csv           pass 2, 6,680 rows
    ├── vihsd_test_final.csv           adjudicated, 6,680 rows
    └── pilot1/                        earlier dev-only pilot of the same three passes
```

## How the silver labels exist

1. `src/vihsd_silver/vihsd_annotate_m1_p1.py --split dev|test` reads `raw/<split>.csv`,
   annotates every row with one model and appends to `vihsd_<split>_m1_p1.csv`
   (`source_idx`, `content`, the five categories, `debug`, `needs_review`; resumable on `source_idx`).
2. `src/vihsd_silver/vihsd_annotate_m2_p2.py` does the same to `vihsd_<split>_m2_p2.csv`
   with an independent second method.
3. `src/vihsd_silver/vihsd_adjudicate.py` merges the two passes and runs the judge
   (`llm_target_compare.FinalJudgeSchema`), writing `vihsd_<split>_final.csv`:
   `p1_*` and `p2_*` columns kept for audit, plus the chosen labels, `debug`,
   `needs_review` and `judged`.

`silver/` was produced by that original pipeline. A corrected pipeline,
`src/vihsd_silver/run_silver_fix.py` (modules `llm_silver_fix_m1_p1`, `llm_silver_fix_m1_p2`,
`llm_silver_compare`) re-annotates the same splits with stricter scoring rules and writes
`runs/silver_fix/{dev,test}_{p1,p2,final}.csv` — same 24-column schema, kept as run artifacts
and not copied into `data/`.

`silver/pilot1/` is the earlier ViHSD-dev pilot (same three passes) that preceded the
dev+test run; it is superseded by `silver/vihsd_dev_*.csv`.

## Consumer

- `src/vihsd_silver/scrapped_v1_build_train.py` joins `silver/vihsd_{dev,test}_final.csv`
  with `data/vithsd_cleaned/vithsd_train_gold.csv` into `runs/scrapped_v1/scrapped_v1_train.csv`
  (the training pool for `scrapped_v1_bamibert_training.ipynb`).
- `learn/audit_report.py` aligns silver rows with `raw/<split>.csv` by `source_idx`.
- `src/legacy/eval_vihsd_pilot.py` scores a silver `*_final.csv` against the ViTHSD gold.

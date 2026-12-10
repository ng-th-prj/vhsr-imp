# src/

All Python that is not notebook code. Run everything from the repository root with
`uv run python src/<topic>/<script>.py`; each script resolves its inputs from the repo root
(`Path(__file__).resolve().parents[2]`), so the working directory does not matter.
API keys come from `.env` (see `pyproject.toml` / `.env`): `OPENROUTER_API_KEY` for
`vihsd_silver/llm_*`, `DEEPSEEK_API_KEY` for `labeling/llm_*`.

```text
src/
├── data_prep/
│   ├── data_prep.py                     ViTHSD raw -> vithsd_{train,dev,test}_gold.csv
│   └── join_multimodal_test_data.py     multimodal-test-data_part{1,2,3}.csv -> multimodal-test-data.csv
├── vihsd_silver/
│   ├── vihsd_common.py                  categories, JSON schemas, validation/level helpers
│   ├── vihsd_few_shot.py                few-shot examples + evaluation exclusions
│   ├── vihsd_annotate_m1_p1.py          silver pass 1 -> data/vihsd/silver/vihsd_<split>_m1_p1.csv
│   ├── vihsd_annotate_m2_p2.py          silver pass 2 -> ..._m2_p2.csv
│   ├── vihsd_adjudicate.py              two-pass judge -> ..._final.csv
│   ├── llm_target_fix_m1_p1.py          pass-1 prompt/schema (TargetLevelSchema)
│   ├── llm_target_fix_m2_p2.py          pass-2 prompt/schema
│   ├── llm_target_compare.py            judge prompt/schema (FinalJudgeSchema)
│   ├── run_silver_fix.py                corrected 2-pass+judge runner -> runs/silver_fix/
│   ├── llm_silver_fix_common.py         shared scoring rules/prompt plumbing for the corrected run
│   ├── llm_silver_fix_m1_p1.py          corrected pass 1
│   ├── llm_silver_fix_m1_p2.py          corrected pass 2
│   ├── llm_silver_compare.py            corrected judge
│   └── scrapped_v1_build_train.py       gold + silver -> runs/scrapped_v1/scrapped_v1_train.csv
├── labeling/
│   ├── extract_labeled_text_rows.py     text_chunks_labelled.csv -> text_chunks_training.csv
│   ├── merge_chunk_labels_round1.py     round-1 slice labels -> labeling/train_text_chunks_draft/
│   ├── merge_chunk_labels_round2.py     round-2 slice labels -> train/text_chunks_labelled.csv
│   ├── llm_train_label_images_reddit.py prepare|merge image batches -> train/images_labeled.csv
│   └── llm_train_label_data_reddit.py   text|image LLM labeling (resumed, --dry-run)
├── demo/
│   ├── app.py                           Gradio demo: score one post (text + images) with the exported models
│   └── README.md                        how to run it, checkpoints, first-run downloads, limitations
└── legacy/                              historical one-off scripts, kept for provenance
```

## data_prep

```bash
uv run python src/data_prep/data_prep.py             # writes data/vithsd_cleaned/vithsd_*_gold.csv
uv run python src/data_prep/join_multimodal_test_data.py
```

## vihsd_silver

The modules import each other by bare name, which works because the script's own directory is on
`sys.path` when you run `uv run python src/vihsd_silver/<script>.py`.

```bash
uv run python src/vihsd_silver/vihsd_annotate_m1_p1.py --split dev --output data/vihsd/silver/vihsd_dev_m1_p1.csv
uv run python src/vihsd_silver/vihsd_annotate_m2_p2.py --split dev --output data/vihsd/silver/vihsd_dev_m2_p2.csv
uv run python src/vihsd_silver/vihsd_adjudicate.py --split dev \
    --pass1 data/vihsd/silver/vihsd_dev_m1_p1.csv \
    --pass2 data/vihsd/silver/vihsd_dev_m2_p2.csv \
    --output data/vihsd/silver/vihsd_dev_final.csv
uv run python src/vihsd_silver/run_silver_fix.py annotate --pass p1 --split dev --output runs/silver_fix/dev_p1.csv
uv run python src/vihsd_silver/run_silver_fix.py adjudicate --split dev \
    --pass1 runs/silver_fix/dev_p1.csv --pass2 runs/silver_fix/dev_p2.csv --output runs/silver_fix/dev_final.csv
uv run python src/vihsd_silver/scrapped_v1_build_train.py --silver-weight 0.5
```

Defaults for pass/final outputs point at `data/vihsd/silver/`; `--output`/`--pass1`/`--pass2`
override them. `run_silver_fix.py` aliases the corrected modules under the legacy
`llm_target_*` names so it can reuse the resumable `vihsd_annotate_*` / `vihsd_adjudicate`
drivers unchanged.

## labeling

```bash
uv run python src/labeling/llm_train_label_images_reddit.py prepare   # writes batches under data/reddit_scrape/labeling/train_images/
uv run python src/labeling/llm_train_label_images_reddit.py merge     # writes data/reddit_scrape/train/images_labeled.csv
uv run python src/labeling/extract_labeled_text_rows.py               # writes data/reddit_scrape/train/text_chunks_training.csv
uv run python src/labeling/llm_train_label_data_reddit.py text --dry-run --limit 1
uv run python src/labeling/llm_train_label_data_reddit.py image --dry-run --limit 1
```

`merge_chunk_labels_round1.py` / `merge_chunk_labels_round2.py` consume the slice indices in
`data/reddit_scrape/labeling/train_text_chunks_round{1,2}/`; those `index.json` files still hold
absolute pre-restructure paths, so re-run the labeling step to regenerate batches before merging.

## demo

Local Gradio app that scores one Reddit post (text + optional images) with the exported models:
the text run recommended by `runs/final_evaluation/recommendation.json` (XLM-R large v3 B today;
`DEMO_TEXT_CHECKPOINT` overrides the checkpoint) and the EasyOCR (XLM-R large) + SigLIP2 image
ensemble. Levels follow the ViTHSD scheme (`0 NORMAL`, `1 CLEAN`, `2 OFFENSIVE`, `3 HATE`) per target.

```bash
uv run python src/demo/app.py     # serves http://127.0.0.1:7860
```

`src/demo/README.md` lists the required checkpoints (`models/backbones/xlmrl/v3/B`,
`models/mm_image/{ocr_xlmrl,clip}`, `runs/mm/image/ensemble/summary.json`), the first-run EasyOCR /
SigLIP2 downloads and the limitations. `demo_smoke_test.ipynb` at the repository root reproduces
the recommended run's saved predictions through the same module.

## legacy

Old pipelines kept for provenance, not part of any current notebook:

- `data_preprocessing.py` — inspect the raw ViTHSD train export.
- `eval_vihsd_pilot.py` — score a silver `*_final.csv` against ViTHSD gold
  (`--split dev|test`, `--final` defaults to `data/vihsd/silver/vihsd_<split>_final.csv`).
- `vithsd_target_fix_batches_m1_p1.py`, `vithsd_target_fix_batches_m2_p2.py`,
  `vithsd_target_fix_compare.py`, `extract_content_target_count_final.py` — the abandoned
  target-count annotation, reading/writing `data/vithsd_cleaned/raw/` and
  `data/vithsd_cleaned/legacy_target_count/`.

# data/reddit_scrape/

Scrape of Vietnamese Reddit posts (r/VietNamNation) with attached images, and the LLM/human
labels derived from it. Feeds the multimodal notebooks (`multimodal_baselines.ipynb`,
`v3_text_training.ipynb`, `image_model_training.ipynb`, `ocr_rows_build.ipynb`,
`v3_ocr_augmentation_compare.ipynb`), `image_labels_summary.ipynb` and `scrapped_v1` training.

```text
reddit_scrape/
├── raw/
│   ├── vietnamnation_image_posts_test.csv         600 scraped test posts
│   ├── vietnamnation_image_posts_train.csv      2,344 scraped train posts
│   ├── test_part-1_raw.csv                        198 labelled test posts
│   ├── test_part-2_raw.csv                        197
│   └── test_part-3_raw.csv                        197
├── processed/
│   ├── text_chunks_all.csv                     10,143 title/paragraph chunks
│   └── text_chunks_all_processed.csv           10,143 chunks + cleanup/language routing
├── test/
│   ├── multimodal-test-data.csv                   586 posts, 15 columns (gold text+image levels)
│   ├── multimodal-test-data_part{1,2,3}.csv      the three clean exports
│   └── images/                                  1,059 jpg files (1,045 used by the CSVs)
├── train/
│   ├── images.csv                               4,713 image rows (manifest, no labels)
│   ├── images_labeled.csv                       4,713 image rows (LLM image labels)
│   ├── images/                                  4,713 jpg files
│   ├── text_chunks_labelled.csv                10,143 chunks with LLM labels
│   ├── text_chunks_training.csv                 9,222 labelled chunks (non-empty note)
│   └── multimodal-train-text-data.csv           9,222 rows (identical copy of text_chunks_training)
└── labeling/                                     batch inputs/outputs of every labeling round
    ├── train_images/                            118 batches x 40 images + labels
    ├── train_text_chunks_round1/                24 slices of text_chunks_all
    ├── train_text_chunks_round2/                16 slices of text_chunks_all_processed + labels
    ├── train_text_chunks_draft/                 language-split CSVs + round-1 merged outputs
    ├── test_part1/                              8 batches x 25 test posts + labels
    ├── test_part2/                              7 batches x 25 test posts + labels
    └── test_image_quality_check/                80-image human vs LLM quality check batches
                                                 + gold_image_labels.csv
```

## Text pipeline (test)

`reddit_cleanexport.ipynb` reads `raw/test_part-{1,2,3}_raw.csv` (exports of the Gradio
labeling UI), drops English-only rows (`note = NaN`), normalises line breaks/escapes and
writes `test/multimodal-test-data_part{1,2,3}.csv`.
`src/data_prep/join_multimodal_test_data.py` concatenates the three parts, checks column
identity and unique ids, and writes `test/multimodal-test-data.csv`.
`multimodal_common.load_mm_test()` prefixes each CSV `image` value (`images/<file>.jpg`) with
`test/`, so the resolved paths are `test/images/...`.

Consumers: `multimodal_baselines`, `v3_text_training`, `image_model_training`, `ocr_rows_build`,
`v3_ocr_augmentation_compare`, `image_labels_summary`, `v3_prediction_backfill`
(via `multimodal_common`).

## Image pipeline (train)

`images.csv` is the manifest of the 4,713 images attached to the 2,344 train posts (produced by
the earlier scrape/download step; no producer script survives in the repo).
`reddit_label_image_posts.ipynb` was the human labeling UI; the bulk labels were LLM-generated:

1. `src/labeling/llm_train_label_images_reddit.py prepare` writes `RUBRIC.md`, 11 human-labelled
   calibration images (`EXAMPLES.json`) and 118 batch files of 40 images into
   `labeling/train_images/`, using absolute image paths.
2. One agent per batch wrote `batch_NNN_labels.json`.
3. `... merge` re-validated count, order and schema and wrote `train/images_labeled.csv`
   (`post_id, image_id, image_path, 5x *_image, note`).

`multimodal_common.load_mm_train_images()` resolves `image_path` against `train/`, so the images
are `train/images/...`. Consumers: `image_model_training`, `ocr_rows_build`, `image_labels_summary`.

## Text pipeline (train)

- `processed/text_chunks_all.csv` — title/paragraph chunks of the scraped posts (earlier chunking
  step; no producer script survives).
- `reddit_filter_review_chunks.ipynb` cleans them and runs Lingua language identification,
  writing `processed/text_chunks_all_processed.csv` with an `action` routing column
  (`vi`, `vi-en`, `en`, `review`, `drop`).
- `labeling/train_text_chunks_round1/` (24 slices of `text_chunks_all.csv`) and
  `labeling/train_text_chunks_round2/` (16 slices of `text_chunks_all_processed.csv`) hold the
  labeling batches; the round-2 merge
  (`src/labeling/merge_chunk_labels_round2.py`) writes `train/text_chunks_labelled.csv`.
  Round-1 merged outputs live in `labeling/train_text_chunks_draft/`.
- `src/labeling/extract_labeled_text_rows.py` keeps rows with a non-empty `note` and writes
  `train/text_chunks_training.csv`; `train/multimodal-train-text-data.csv` is a byte-identical copy
  used by the notebooks.
- `src/labeling/llm_train_label_data_reddit.py text|image` is the scripted, resumed form of the
  same prompts (writes under `runs/train_labels/`).

Consumers: `v3_text_training` (`multimodal_common.load_mm_train_text()`), `ocr_rows_build`.

## Notes

- 2,317 of the 2,344 train posts have text pieces; the other 27 are image-only. The text pool
  and the image pool therefore have different post counts and different 10% dev splits: text
  dev is 241 posts / 963 pieces (train 2,076 / 8,259), image dev is 242 posts / 433 images
  (train 2,102 / 4,280). The split rule is the same `crc32(post_id)` hash in both cases.
- The labeling batch JSON files (`batch_*.json`, `slice_*.json`, `index.json`, `EXAMPLES.json`)
  store **absolute paths from before the repository restructure**. They are historical records
  and were intentionally left unchanged, so re-running an old `merge` step needs regenerated
  batches instead (`... prepare` / new slices).
- `labeling/train_text_chunks_round1/_tmp_s09.txt` is a leftover scratch file of that round.
- Images are only reachable through the CSV `images/<file>.jpg` relative paths plus
  `multimodal_common.TEST_IMAGE_ROOT` / `TRAIN_IMAGE_ROOT`.

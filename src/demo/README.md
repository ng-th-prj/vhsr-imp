# demo/

Local Gradio demo that scores **one Reddit post** — text plus optional images — for the five
ViTHSD targets (`individuals`, `groups`, `religion_creed`, `race_ethnicity`, `politics`) on the
four-level scheme `0 NORMAL`, `1 CLEAN`, `2 OFFENSIVE`, `3 HATE`. The post takes the per-category
max of its text and image levels. The text model is the one `runs/final_evaluation/recommendation.json`
picks (XLM-R large v3 B today); the image branch is the OCR XLM-R large + SigLIP2 mean ensemble.

## Run

```bash
uv run python src/demo/app.py          # serves http://127.0.0.1:7860
```

Paste the title/body (one block per line, as in the training data), attach the post's images, and
press **Score post**. The table gives the text level, the image level (max over the images) and the
combined level per target; the second output is the OCR text read from each image.

The same pipeline can be exercised headless from `demo_smoke_test.ipynb` at the repository root
(`uv run jupyter lab demo_smoke_test.ipynb`), which imports this module, checks it against the
saved tuned predictions of the recommended run, builds the UI without launching, times a
one-image and a many-image post and reports peak GPU memory.

## Which text model

The text branch is **whatever `runs/final_evaluation/recommendation.json` recommends** — currently
the **XLM-R large v3 run B** (`FacebookAI/xlm-roberta-large`, checkpoint
`models/backbones/xlmrl/v3/B`, `decoding = tuned`). The module reads `text_checkpoint`,
`text_model_dir` and `decoding` from that file at import time and falls back to those same values
if the file is missing; the image branch (OCR XLM-R large + SigLIP2 mean ensemble) is unchanged.

To score with another exported run without editing the file:

```bash
DEMO_TEXT_CHECKPOINT=models/v3_bamibert/B uv run python src/demo/app.py
```

The override only swaps the checkpoint that is loaded — `best_model.json` supplies its
`model_name`/`max_len`/tuned thresholds, and the UI caption names the model in use. The smoke test
keeps expecting the recommendation's run, so it will flag a mismatched override.

## Measured speed (RTX 4060, 8 GB)

`demo_smoke_test.ipynb` on 2026-11-16, with the XLM-R large OCR branch: a post with **1 image**
takes **0.27 s** end-to-end, a post with **9 images** **3.34 s** (OCR dominates and scales with
image count); peak GPU memory over load plus every scored post is **6.4 GiB allocated /
6.8 GiB reserved** of 7.7 GiB, so two XLM-R large checkpoints plus SigLIP2 fit in fp32 on 8 GB but
with little headroom.

## Inputs it needs

| Path | Used for |
|---|---|
| `runs/final_evaluation/recommendation.json` | picks the text model, its run dir and decoding |
| `models/backbones/xlmrl/v3/B/{best.pt,best_model.json}` | text model (`FacebookAI/xlm-roberta-large`) + its tuned thresholds and `max_len` — the recommendation's `text_checkpoint` |
| `models/mm_image/ocr_xlmrl/{best.pt,best_model.json}` | OCR-text XLM-R large of the image ensemble (own tokenizer); `models/mm_image/ocr` is the archived BamiBERT run |
| `models/mm_image/clip/{best.pt,best_model.json}` | `EmbeddingHead` over SigLIP2 image embeddings |
| `runs/mm/image/ensemble/summary.json` | image ensemble thresholds (`chosen_config = mean`) |
| `data/reddit_scrape/test/multimodal-test-data.csv` (+ `images/`) | only for `demo_smoke_test.ipynb` |

Nothing is loaded at import time beyond the small `recommendation.json` (`import src/demo/app.py`
is cheap); `HateTargetScorer` loads the models once, on `multimodal_common.DEVICE` (CUDA when
available).

## First run: downloads

- **EasyOCR** (`vi` + `en`) fetches its detection/recognition weights the first time the reader is
  built (`~/.EasyOCR/`); the `vi` model is a few tens of MB.
- **XLM-R large** (`FacebookAI/xlm-roberta-large`, ~2.2 GB of fp32 weights + sentencepiece model) is
  shared by both branches: the text encoder of the recommended checkpoint and the encoder of the
  OCR image checkpoint. **SigLIP2** processor and weights
  (`google/siglip2-base-patch16-224`, ~370 MB) come from the Hugging Face Hub.
  Set `HF_TOKEN` to avoid anonymous-rate-limit warnings; everything is cached afterwards.

Uploaded images are OCR'd through a temporary PNG and embedded from the in-memory image, so the
demo never writes into `runs/mm/` caches (which are keyed by repository paths).

## Scoring details

- **Text:** the input is split into title/paragraph pieces exactly as during training
  (`multimodal_common.split_post_text`); each piece is truncated to 192 tokens and decoded with the
  recommended run's decoding — `tuned` applies its presence thresholds
  (`1 - P(level 0) >= threshold`, then argmax over levels 1–3), `argmax` skips the gate; the
  post level is the per-category max over pieces. Empty/whitespace text returns all `0`.
- **Images:** EasyOCR (`vi`+`en`, `paragraph=True`) text goes through the OCR XLM-R large model (with
  its own tokenizer loaded from its checkpoint metadata); the L2-normalised SigLIP2 pooler embedding
  goes through the `clip` head (a small MLP); the
  two probability rows are averaged and decoded with the dev-tuned ensemble thresholds; the post's
  image level is the per-category max over its images. Posts without images report no image levels.
- **Combined:** `max(text, image)` per category.

## Limitations

- **Silver labels.** The models are fine-tuned on ViTHSD gold plus LLM-generated (silver) Reddit
  labels, so scores are agreement with an annotator LLM, not with humans. On the 586-post test set
  the recommended pair scores target-level F1 0.400 (text, tuned), 0.399 (image) and 0.436
  (combined) / 0.444 (post-level union) — this is a research prototype, not a moderation-grade
  classifier.
- **Thresholds** were tuned on the repository's dev split (Reddit screenshots/posts); another
  domain or language mix will be miscalibrated.
- **Truncation:** each text piece and each OCR text is cut to 192 tokens, so long posts lose their
  tail and text-only images with tiny/low-contrast fonts may give empty OCR.
- **Image domain:** the image ensemble was trained on Reddit screenshots; memes from other
  platforms, drawings or photos without text will be scored mostly by the `clip` head and are the
  weakest part of the ensemble.
- **Single post, no caching:** every submit re-runs OCR and both image models for each uploaded
  image (measured 0.27 s for a one-image post and 3.34 s for a nine-image post on the
  RTX 4060; CPU is several times slower). Every submit starts from scratch — nothing is cached.
- **Per-post batching:** a submit scores its pieces as its own small batch, while the saved test
  predictions came from one batched pass, so a probability sitting exactly on a tuned threshold can
  flip. Over all 586 test posts exactly one cell of 2,930 differs between the two; the five posts
  `demo_smoke_test.ipynb` samples match exactly.

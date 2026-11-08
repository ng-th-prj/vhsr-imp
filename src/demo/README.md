# demo/

Local Gradio demo that scores **one Reddit post** — text plus optional images — for the five
ViTHSD targets (`individuals`, `groups`, `religion_creed`, `race_ethnicity`, `politics`) on the
four-level scheme `0 NORMAL`, `1 CLEAN`, `2 OFFENSIVE`, `3 HATE`. The post takes the per-category
max of its text and image levels.

## Run

```bash
uv run python src/demo/app.py          # serves http://127.0.0.1:7860
```

Paste the title/body (one block per line, as in the training data), attach the post's images, and
press **Score post**. The table gives the text level, the image level (max over the images) and the
combined level per target; the second output is the OCR text read from each image.

The same pipeline can be exercised headless from `demo_smoke_test.ipynb` at the repository root
(`uv run jupyter lab demo_smoke_test.ipynb`), which imports this module, checks it against the
saved tuned predictions, builds the UI without launching and times one post.

## Inputs it needs

| Path | Used for |
|---|---|
| `models/v3_bamibert/B/{best.pt,best_model.json}` | text model (v3 run B) + its tuned thresholds and `max_len` |
| `models/mm_image/ocr/{best.pt,best_model.json}` | OCR-text BamiBERT of the image ensemble |
| `models/mm_image/clip/{best.pt,best_model.json}` | `EmbeddingHead` over SigLIP2 image embeddings |
| `runs/mm/image/ensemble/summary.json` | image ensemble thresholds (`chosen_config = mean`) |
| `data/reddit_scrape/test/multimodal-test-data.csv` (+ `images/`) | only for `demo_smoke_test.ipynb` |

Nothing is loaded at import time (`import src/demo/app.py` is cheap); `HateTargetScorer` loads the
four models once, on `multimodal_common.DEVICE` (CUDA when available).

## First run: downloads

- **EasyOCR** (`vi` + `en`) fetches its detection/recognition weights the first time the reader is
  built (`~/.EasyOCR/`); the `vi` model is a few tens of MB.
- **SigLIP2** processor and weights (`google/siglip2-base-patch16-224`, ~370 MB) come from the
  Hugging Face Hub, plus the BamiBERT encoder for the text/OCR checkpoints (same hub repo).
  Set `HF_TOKEN` to avoid anonymous-rate-limit warnings; everything is cached afterwards.

Uploaded images are OCR'd through a temporary PNG and embedded from the in-memory image, so the
demo never writes into `runs/mm/` caches (which are keyed by repository paths).

## Scoring details

- **Text:** the input is split into title/paragraph pieces exactly as during training
  (`multimodal_common.split_post_text`); each piece is truncated to 192 tokens and decoded with the
  run's presence thresholds (`1 - P(level 0) >= threshold`, then argmax over levels 1–3); the
  post level is the per-category max over pieces. Empty/whitespace text returns all `0`.
- **Images:** EasyOCR (`vi`+`en`, `paragraph=True`) text goes through the OCR BamiBERT; the
  L2-normalised SigLIP2 pooler embedding goes through the CLIP head; the two probability rows are
  averaged and decoded with the dev-tuned ensemble thresholds; the post's image level is the
  per-category max over its images. Posts without images report no image levels.
- **Combined:** `max(text, image)` per category.

## Limitations

- **Silver labels.** The models are fine-tuned on ViTHSD gold plus LLM-generated (silver) Reddit
  labels, so scores are agreement with an annotator LLM, not with humans. Test target-level F1 is
  around 0.39 (text), 0.40 (image) and 0.43 (combined/union) — this is a research prototype, not a
  moderation-grade classifier.
- **Thresholds** were tuned on the repository's dev split (Reddit screenshots/posts); another
  domain or language mix will be miscalibrated.
- **Truncation:** each text piece and each OCR text is cut to 192 tokens, so long posts lose their
  tail and text-only images with tiny/low-contrast fonts may give empty OCR.
- **Image domain:** the image ensemble was trained on Reddit screenshots; memes from other
  platforms, drawings or photos without text will be scored mostly by the CLIP head and are the
  weakest part of the ensemble.
- **Single post, no caching:** every submit re-runs OCR and both image models for each uploaded
  image (roughly 0.2–0.5 s per image on GPU; CPU is several times slower). Nothing is batched.

# vhsr-imp — Vietnamese hate speech, text and image

Target-level hate speech detection for Vietnamese social media, across text and multimodal Reddit
posts. An XLM-R large text classifier is combined with an image ensemble of EasyOCR text into XLM-R
large plus a frozen SigLIP2 embedding head, and the two views are unioned per protected-target
category.

## Content warning

This is hate-speech research. The executed notebooks and their outputs may display offensive
social-media examples, including slurs and target-level hate labels, exactly as they appear in the
source corpora. The examples are reproduced for measurement, not endorsement.

## What this is

Per-post hate-speech classification for Vietnamese social media, in the ViTHSD scheme: five
protected-target categories (`individuals`, `groups`, `religion_creed`, `race_ethnicity`,
`politics`), each with four levels — `0 NORMAL`, `1 CLEAN`, `2 OFFENSIVE`, `3 HATE`.

Three views are trained and evaluated separately, then combined:

| view | input | model |
|---|---|---|
| text | post text (title + paragraphs) | XLM-R large, multi-head target+level classifier |
| image | the post's images | mean of two models: EasyOCR text → XLM-R large, and frozen SigLIP2 embedding → MLP head |
| union | both | per-category max of the text and image predictions |

## Results

**ViTHSD test, n=1787** (`runs/backbones/xlmrl/v3/B/results.csv`, the recommended text run):

| decoding | target-only F1 | target+level F1 |
|---|---|---|
| argmax | 0.6775 | 0.4951 |
| tuned (dev presence thresholds) | 0.6613 | 0.4802 |

For context, the earlier BamiBERT v0/v2 pipeline on the same surface reached 76.08/52.32 and
75.96/53.00 target-only / target+level F1 (`runs/compare/compare_table.csv`), and the published
ViTHSD baselines in that table top out at 72.01/51.74 (XLM-R + Bi-GRU-LSTM-CNN). The numbers are
not directly comparable across tables — check the `n` and the split before quoting any of them.

**Reddit multimodal test, n=586 posts**, with human `*_text` and `*_image` labels
(`runs/final_evaluation/recommendation.json`, tuned decoding):

| view | target-only F1 | target+level F1 |
|---|---|---|
| text only | 0.6512 | 0.4005 |
| image only (mean ensemble) | 0.5721 | 0.3985 |
| combined 10-dim | 0.6836 | 0.4363 |
| **post-level union (per-category max)** | **0.7536** | **0.4445** |

**Image-only models**, test per post (`runs/mm/image/*/results.csv`):

| model | argmax | tuned |
|---|---|---|
| OCR text → XLM-R large (`ocr_xlmrl`) | 0.3513 | 0.3589 |
| SigLIP2 + MLP (`clip`) | 0.3585 | 0.3704 |
| early fusion `[CLS] ⊕ SigLIP2` (`fusion_xlmrl`) | 0.3695 | 0.3826 |
| **mean ensemble of `ocr_xlmrl` + `clip`** | **0.3950** | **0.3985** |

The image branch is much weaker than the text branch on its own; it earns its place only in the
union, where it lifts target-only F1 from 0.6512 to 0.7536.

## Data

| source | role | location |
|---|---|---|
| ViTHSD gold | supervised text training and the ViTHSD test surface | `data/vithsd_cleaned/` |
| ViHSD | extra Vietnamese hate-speech data, LLM-labelled into the ViTHSD scheme | `data/vihsd/` |
| Reddit scrape | the multimodal corpus: posts, images, LLM-assisted labels | `data/reddit_scrape/` |
| multimodal test | 586 posts with human `*_text` and `*_image` labels | `data/reddit_scrape/test/multimodal-test-data.csv` |

Raw data and model weights are hosted on Hugging Face and are not tracked in git — only the
provenance READMEs under `data/**/README.md` are. `runs/` and `models/` are gitignored for the same
reason; the numbers in this file are the record.

## Repository layout

```text
*.ipynb                 one notebook per experiment stage (see "Pipeline" below)
multimodal_common.py    shared model/dataset/metric utilities
src/
├── data_prep/          ViTHSD raw -> gold CSVs; multimodal test assembly
├── vihsd_silver/       LLM silver labelling: two passes + judge, corrected and legacy
├── labeling/           Reddit text/image LLM labelling, chunk merging
├── demo/               Gradio app + its README (checkpoints, speed, limitations)
└── legacy/             historical one-off scripts, provenance only
figures/                comparison charts and training curves (PNG, tracked)
learn/                  report (LaTeX + PDF), training configs, status notes
data/  runs/  models/  learn/   gitignored datasets, artifacts, checkpoints, and local notes
```

## Pipeline

1. **Data prep** — `src/data_prep/data_prep.py` builds the ViTHSD gold splits;
   `src/data_prep/join_multimodal_test_data.py` assembles the multimodal test CSV from its three
   labelled parts.
2. **Silver labelling** — `src/vihsd_silver/` runs two LLM passes plus a judge over ViHSD and
   writes `runs/silver_fix/*_final.csv`. Prompt and schema live next to the drivers.
3. **Reddit labelling** — `src/labeling/` produces `data/reddit_scrape/train/images_labeled.csv`
   (image labels) and the text chunk labels.
4. **Text branch** — `v3_text_training.ipynb` (and `backbone_v{0,1,2}_training.ipynb` for the
   earlier iterations) trains target+level heads over several backbones; `v3_ocr_augmentation_compare.ipynb`
   tests whether OCR text helps the text branch; `vithsd_test_inference.ipynb` and
   `vithsd_backbone_significance.ipynb` produce the ViTHSD test numbers and paired bootstrap.
5. **Image branch** — `ocr_rows_build.ipynb` caches EasyOCR text, `image_model_training.ipynb`
   trains `ocr` / `clip` / `fusion`, `image_model_ensemble.ipynb` combines the two views and picks
   the fusion rule on dev, `image_label_quality_check.ipynb` audits the LLM image labels.
6. **Evaluation and demo** — `final_text_model_evaluation.ipynb` scores every text run on the
   multimodal test, combines text with image, and writes
   `runs/final_evaluation/recommendation.json`; `demo_smoke_test.ipynb` checks the Gradio app
   reproduces the saved predictions.

## Quickstart

```bash
uv sync                                    # Python 3.11, torch cu126
uv run python src/demo/app.py              # http://127.0.0.1:7860

# Execute a notebook and save the executed copy (raises on any cell error)
uv run python - <<'PY'
import nbformat
from nbclient import NotebookClient

for path in ("image_model_ensemble.ipynb",):
    nb = nbformat.read(path, as_version=4)
    NotebookClient(nb, timeout=None, kernel_name="python3",
                   resources={"metadata": {"path": "."}}).execute()
    nbformat.write(nb, path)
PY
```

The demo needs `models/backbones/xlmrl/v3/B`, `models/mm_image/ocr_xlmrl`, `models/mm_image/clip`
and `runs/mm/image/ensemble/summary.json`; the first run downloads EasyOCR models and SigLIP2.
Measured on an RTX 4060 (8 GB): 0.27 s for a one-image post, 3.34 s for a nine-image post, peak
6.4 GiB allocated of 7.7 GiB.

## Checkpoints

| path | what |
|---|---|
| `models/backbones/xlmrl/v3/B/` | recommended text model (XLM-R large, tuned thresholds) |
| `models/mm_image/ocr_xlmrl/` | OCR view, XLM-R large — 2,239,802,438 B, SHA-256 `6cf59e6d…` |
| `models/mm_image/clip/` | SigLIP2 embedding head |
| `models/mm_image/fusion_xlmrl/` | early fusion, XLM-R large — 2,240,611,072 B, SHA-256 `5439bb77…` |
| `models/mm_image/{ocr,fusion}/` | archived BamiBERT versions, kept for comparison, not used |

## Limitations

- Dev is small (242 image-dev posts / 433 images; 241 text-dev posts / 963 text pieces), so
  dev-selected choices — fusion rule, seed, epoch — are noisy. The ensemble notebook treats
  sub-1e-3 dev differences as ties for that reason.
- `religion_creed` is the weak category everywhere: 12 gold-present posts in the image dev split,
  presence F1 0.231 on the ensemble.
- Image labels come from an LLM and disagree with the text labels on 483 of 586 posts; the union
  metric is measured against per-modality gold, not a single ground truth.
- The vision branch never fine-tunes the image encoder; 4.7k images cannot support it.

## Where the details live

Tracked documentation in this repository:

- [`src/README.md`](src/README.md) — non-notebook Python scripts: `data_prep`, `vihsd_silver`,
  `labeling`, `demo`, `legacy`.
- [`src/demo/README.md`](src/demo/README.md) — Gradio demo setup, checkpoints, measured speed, and
  limitations.
- [`data/README.md`](data/README.md) — dataset layout and provenance (`vithsd_cleaned`, `vihsd`,
  `reddit_scrape`).
- [`figures/README.md`](figures/README.md) — tracked comparison charts and training-curve figures,
  and how to regenerate them.

The longer written material lives in `learn/`, which is **gitignored and not part of the git
repository** — clone or ask for it separately:

- `learn/multimodal_report.pdf` — the full report: data, labelling, every backbone run, image
  branch, combination, error analysis, limitations.
- `learn/IMAGE_BRANCH_XLMRL.md` — the XLM-R image-branch retrain, the fusion experiment, and the
  ensemble adoption, with per-seed traces and bootstrap intervals.
- `learn/training_configs.md` — hyperparameters and checkpoint provenance per run.
- `learn/PROJECT_STATUS.md` — what is done, what is open.

## License & attribution

Code and documentation in this repository are released under the [MIT License](LICENSE).

Upstream datasets used here are **not redistributed in this repository** and are themselves
MIT-licensed:

- **ViTHSD** ([`sonlam1102/vithsd`](https://huggingface.co/datasets/sonlam1102/vithsd), MIT) —
  Vo, Cuong Nhat, Huynh, Khanh Bao, Luu, Son T, & Do, Trong-Hop (2025). *ViTHSD: exploiting
  hatred by targets for hate speech detection on Vietnamese social media texts*. Journal of
  Computational Social Science, 8(2), 30.
- **ViHSD** ([`sonlam1102/vihsd`](https://huggingface.co/datasets/sonlam1102/vihsd), MIT) —
  Luu, Son T, Nguyen, Kiet Van, & Nguyen, Ngan Luu-Thuy (2021). *A large-scale dataset for hate
  speech detection on vietnamese social media texts*. IEA/AIE 2021, Springer, pp. 415–426.

# Figures

Every PNG here is written by one of two notebooks and is also displayed inline there.
Regenerate from the repo root with (or just open the notebook in Jupyter and run all cells):

```bash
uv run python - <<'PY'
import nbformat
from nbclient import NotebookClient

for path in ("training_curves.ipynb", "model_comparison_charts.ipynb"):
    nb = nbformat.read(path, as_version=4)
    NotebookClient(nb, timeout=None, kernel_name="python3",
                   resources={"metadata": {"path": "."}}).execute()
    nbformat.write(nb, path)
PY
```

All files are 150 dpi.

| File | Source notebook | What it shows |
| --- | --- | --- |
| `training_curves_v0.png` | `training_curves.ipynb` | Stage v0: per-backbone panel, train loss (left axis, solid) and dev target+level F1 (right axis, dashed) per epoch, one colour per seed, best epoch of the selected seed marked. |
| `training_curves_v1.png` | `training_curves.ipynb` | Same for stage v1 (BamiBERT has a single seed: the scrapped v1 silver-0.25 sweep). |
| `training_curves_v2.png` | `training_curves.ipynb` | Same for stage v2. |
| `training_curves_v3.png` | `training_curves.ipynb` | Same for stage v3, run B of every backbone. |
| `training_curves_v3_bamibert_runs.png` | `training_curves.ipynb` | BamiBERT v3 recipes A-E side by side, same axes and seed colours. |
| `training_curves_image_models.png` | `training_curves.ipynb` | Image heads `ocr` and `fusion` per-epoch curves parsed from `runs/mm/image/<run>/log.txt`; `clip` has no per-epoch history and is noted instead of plotted. |
| `training_curves_overview.png` | `training_curves.ipynb` | One panel per backbone with the selected seed's dev F1 curve for each stage v0-v3 on the same axis. |
| `compare_vithsd_by_stage.png` | `model_comparison_charts.ipynb` | ViTHSD test target+level F1 in the paper metric, grouped by backbone with bars for v0-v3, dashed line at the best paper baseline 51.74. |
| `compare_vithsd_v2_bootstrap.png` | `model_comparison_charts.ipynb` | v2 paper-metric ranking plus the 95% bootstrap gap against XLM-R large, with the gaps that are within noise labelled. |
| `compare_multimodal_text_v3.png` | `model_comparison_charts.ipynb` | Multimodal test (586 posts) text-only target+level F1 for every v3 model (run B of seven backbones, plus BamiBERT A, C, D, E), argmax vs tuned. |
| `compare_image_models.png` | `model_comparison_charts.ipynb` | Image models on image labels: OCR text baseline, `ocr`, `clip`, `fusion`, mean ensemble, argmax vs tuned. |
| `compare_category_f1_heatmap.png` | `model_comparison_charts.ipynb` | Per-category presence F1 heatmap for v2 on ViTHSD, v3 run B on the multimodal test and the image ensemble on image labels. |
| `compare_macro_f1.png` | `model_comparison_charts.ipynb` | Category-macro presence F1 (mean over the five categories) for the same rows as the heatmap. |
| `compare_final_views.png` | `model_comparison_charts.ipynb` | Final multimodal views (text, image, combined 10-dim, post-level union), tuned TL F1, BamiBERT v3 B vs XLM-R large v3 B. |

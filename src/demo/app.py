"""Local Gradio demo: score one Reddit post for the five hate targets.

Text: the text model that `runs/final_evaluation/recommendation.json` recommends (currently the
XLM-R large v3 run B, `models/backbones/xlmrl/v3/B`), scored exactly as the evaluation does it —
the post text is split into title/paragraph pieces with `multimodal_common.split_post_text`,
every piece is decoded with the run's tuned presence thresholds (`decoding` in the
recommendation; `argmax` disables the thresholds), and the per-category max over pieces is the
post prediction. `DEMO_TEXT_CHECKPOINT` overrides the checkpoint path for a side-by-side swap.

Images: the dev-chosen mean ensemble of `image_model_ensemble.ipynb` — EasyOCR (vi+en,
paragraph=True) text through the OCR XLM-R large (`models/mm_image/ocr_xlmrl`) plus the frozen
SigLIP2 embedding through the `clip` head (a small MLP), probabilities averaged and decoded with the
ensemble thresholds from `runs/mm/image/ensemble/summary.json`; a post's image prediction is the
per-category max over its images.

Run the demo with `uv run python src/demo/app.py`. Nothing is loaded at import time, so the
module can also be imported from a notebook (see `demo_smoke_test.ipynb`).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

# The repo root is two levels up (src/demo/app.py -> src/demo -> src -> root): mm lives at the root.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

import multimodal_common as mm

LEVEL_NAMES = ["NORMAL", "CLEAN", "OFFENSIVE", "HATE"]

# The final evaluation's recommendation drives the text branch. Only small JSON is read at import
# time; these are the values to fall back on when runs/final_evaluation/recommendation.json is absent.
RECOMMENDATION_JSON = ROOT / "runs" / "final_evaluation" / "recommendation.json"
RECOMMENDED_TEXT_MODEL_DIR = "runs/backbones/xlmrl/v3/B"  # saved test predictions (smoke test)
RECOMMENDED_TEXT_CKPT = "models/backbones/xlmrl/v3/B"  # exported best.pt + best_model.json
RECOMMENDED_DECODING = "tuned"
TEXT_CKPT_ENV = "DEMO_TEXT_CHECKPOINT"

OCR_CKPT = "models/mm_image/ocr_xlmrl"  # XLM-R large; models/mm_image/ocr is the archived BamiBERT run
CLIP_CKPT = "models/mm_image/clip"  # historical run name; the encoder is SigLIP2
IMAGE_SUMMARY = "runs/mm/image/ensemble/summary.json"
EMBED_MODEL = mm.EMBED_MODEL


def _read_recommendation():
    """The recommendation dict, or {} when the file is missing/unreadable (hardcoded fallbacks)."""
    try:
        return json.loads(RECOMMENDATION_JSON.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"{RECOMMENDATION_JSON} unreadable ({exc}); using the hardcoded recommendation")
        return {}


RECOMMENDATION = _read_recommendation()
TEXT_MODEL_DIR = RECOMMENDATION.get("text_model_dir") or RECOMMENDED_TEXT_MODEL_DIR
TEXT_DECODING = RECOMMENDATION.get("decoding") or RECOMMENDED_DECODING
# Env override first, so the demo can be pointed at another exported run without editing the file.
TEXT_CKPT = os.environ.get(TEXT_CKPT_ENV) or RECOMMENDATION.get("text_checkpoint") or RECOMMENDED_TEXT_CKPT


def text_thresholds(meta, decoding):
    """Presence thresholds for `decoding`: the run's tuned ones, or None to argmax over all levels."""
    if decoding == "argmax":
        return None
    if decoding != "tuned":
        raise ValueError(f"unknown decoding {decoding!r}; expected 'tuned' or 'argmax'")
    return {c: float(v) for c, v in meta["thresholds"].items()}



def _read_meta(ckpt_dir):
    return json.loads((mm.ROOT / ckpt_dir / "best_model.json").read_text(encoding="utf-8"))


def level_text(level):
    level = int(level)
    return f"{level} — {LEVEL_NAMES[level]}"


class HateTargetScorer:
    """All four models loaded once; whole-post scoring on `multimodal_common.DEVICE`."""

    def __init__(self):
        self.device = mm.DEVICE

        # Text model: the recommended v3 run (see recommendation.json), its decoding and tokenizer.
        self.text_ckpt = TEXT_CKPT
        self.text_model, self.text_meta = mm.load_text_checkpoint(self.text_ckpt)
        self.text_tokenizer = mm.load_tokenizer(self.text_meta["model_name"])
        self.text_max_len = int(self.text_meta["max_len"])
        self.text_decoding = TEXT_DECODING
        self.text_thresholds = text_thresholds(self.text_meta, self.text_decoding)

        # Image ensemble: OCR XLM-R large + `clip` head over frozen SigLIP2, thresholds tuned on the dev images.
        self.ocr_meta, self.clip_meta = _read_meta(OCR_CKPT), _read_meta(CLIP_CKPT)
        self.ocr_max_len = int(self.ocr_meta["max_len"])
        # Its own tokenizer: loaded from the OCR checkpoint's model_name (kept independent of the text
        # checkpoint so DEMO_TEXT_CHECKPOINT swaps stay safe).
        self.ocr_tokenizer = mm.load_tokenizer(self.ocr_meta["model_name"])
        self.ocr_model = mm.TargetLevelModel(self.ocr_meta["model_name"]).to(self.device)
        self.ocr_model.load_state_dict(
            torch.load(mm.ROOT / OCR_CKPT / self.ocr_meta["checkpoint"], weights_only=True, map_location=self.device)
        )
        self.ocr_model.eval()
        self.clip_model = mm.EmbeddingHead(self.clip_meta["embed_dim"]).to(self.device)
        self.clip_model.load_state_dict(
            torch.load(mm.ROOT / CLIP_CKPT / self.clip_meta["checkpoint"], weights_only=True, map_location=self.device)
        )
        self.clip_model.eval()
        summary = json.loads((mm.ROOT / IMAGE_SUMMARY).read_text(encoding="utf-8"))
        assert summary["chosen_config"] == "mean", summary["chosen_config"]
        self.image_thresholds = {c: float(v) for c, v in summary["thresholds"].items()}

        # Feature extractors used for uploaded images (the repo caches only cover repo paths).
        import easyocr  # Imported here: only needed once the scorer is actually built.

        self.reader = easyocr.Reader(["vi", "en"], gpu=self.device.type == "cuda", verbose=False)

        from transformers import AutoImageProcessor, AutoModel

        self.image_processor = AutoImageProcessor.from_pretrained(EMBED_MODEL)
        self.embed_model = AutoModel.from_pretrained(EMBED_MODEL).to(self.device).eval()

    # ------------------------------------------------------------- text

    def score_text(self, text):
        """(levels (N_CATS,), probs (N_CATS, N_LEVELS)) for the post text.

        Pieces are decoded individually with the run's presence thresholds and the post level is
        the per-category max over pieces (the evaluation rule). The returned probabilities are the
        per-cell max over pieces and are informative only — `levels` is the prediction.
        """
        text = "" if text is None else str(text)
        if not text.strip():
            return np.zeros(mm.N_CATS, dtype=np.int64), np.zeros((mm.N_CATS, mm.N_LEVELS), dtype=np.float32)
        pieces = mm.split_post_text(text)
        probs = mm.predict_probs(self.text_model, self.text_tokenizer, pieces, self.text_max_len)
        levels = mm.decode(probs, self.text_thresholds).max(axis=0).astype(np.int64)
        return levels, probs.max(axis=0)

    # ------------------------------------------------------------ image

    def _ocr_text(self, image):
        try:
            if isinstance(image, (str, Path)):
                return " ".join(self.reader.readtext(str(image), detail=0, paragraph=True))
            # EasyOCR's path branch is what produced the repo OCR cache; a temp PNG reproduces it
            # for in-memory uploads without writing anything into the repo.
            with tempfile.NamedTemporaryFile(suffix=".png") as fh:
                self._pil(image).save(fh.name)
                return " ".join(self.reader.readtext(fh.name, detail=0, paragraph=True))
        except Exception as exc:  # Corrupt/unreadable image: treat as no text, as in mm.ocr_images.
            print(f"OCR failed for {image}: {exc}")
            return ""

    @staticmethod
    def _pil(image):
        return image.convert("RGB") if isinstance(image, Image.Image) else Image.open(image).convert("RGB")

    def _embedding(self, image):
        """L2-normalised SigLIP2 image embedding, the same computation as mm.image_embeddings."""
        inputs = self.image_processor(images=[self._pil(image)], return_tensors="pt").to(self.device)
        with torch.no_grad(), torch.amp.autocast(self.device.type):
            out = self.embed_model.get_image_features(**inputs)
        emb = out.pooler_output if hasattr(out, "pooler_output") else out
        return F.normalize(emb.float(), dim=-1).cpu().numpy()

    def score_image(self, image):
        """((N_CATS, N_LEVELS) ensemble probabilities, OCR text) for one image.

        `image` is a PIL image or a path; a path is read directly so the demo reproduces the
        evaluated pipeline bit-for-bit on repo images.
        """
        ocr_text = self._ocr_text(image)
        ocr_probs = mm.predict_probs(self.ocr_model, self.ocr_tokenizer, [ocr_text], self.ocr_max_len)[0]
        clip_probs = mm.predict_embedding_head(self.clip_model, self._embedding(image))[0]
        return ((ocr_probs + clip_probs) / 2.0).astype(np.float32), ocr_text

    # ------------------------------------------------------------- post

    def score_post(self, text, images=()):
        """Score one post.

        Returns a dict with:
          text_levels      (N_CATS,) post text levels,
          text_probs       (N_CATS, N_LEVELS) per-cell max over text pieces,
          images           per-image [{"levels": (N_CATS,), "probs": (N_CATS, N_LEVELS), "ocr_text": str}],
          image_levels     (N_CATS,) per-category max over the images (zeros without images),
          combined_levels  (N_CATS,) max(text, image) per category.
        """
        text_levels, text_probs = self.score_text(text)
        per_image = []
        for source in images or ():
            probs, ocr_text = self.score_image(source)
            per_image.append(
                {"levels": mm.decode(probs[None], self.image_thresholds)[0].astype(np.int64),
                 "probs": probs,
                 "ocr_text": ocr_text}
            )
        if per_image:
            image_levels = np.max([item["levels"] for item in per_image], axis=0).astype(np.int64)
        else:
            image_levels = np.zeros(mm.N_CATS, dtype=np.int64)
        return {
            "text_levels": text_levels,
            "text_probs": text_probs,
            "images": per_image,
            "image_levels": image_levels,
            "combined_levels": np.maximum(text_levels, image_levels),
        }


# ------------------------------------------------------------------ UI


def build_ui(scorer=None):
    """Gradio Blocks object; loads the models only when no scorer is passed in."""
    import gradio as gr

    scorer = HateTargetScorer() if scorer is None else scorer

    def submit(text, files):
        images = [f for f in (files or []) if f]
        result = scorer.score_post(text, images)
        rows = [
            {
                "category": cat,
                "text": level_text(result["text_levels"][j]),
                "image": level_text(result["image_levels"][j]) if images else "— (no images)",
                "combined": level_text(result["combined_levels"][j]),
            }
            for j, cat in enumerate(mm.CATS)
        ]
        table = pd.DataFrame(rows, columns=["category", "text", "image", "combined"])
        if result["images"]:
            ocr_blocks = [
                f"Image {i}: " + (f"“{item['ocr_text']}”" if item["ocr_text"].strip() else "(no text detected)")
                for i, item in enumerate(result["images"], 1)
            ]
            ocr = "\n\n".join(ocr_blocks)
        else:
            ocr = "(no images attached)"
        return table, ocr

    with gr.Blocks(title="Vietnamese hate-target demo") as demo:
        text_model_name = scorer.text_meta["model_name"]
        text_model_label = (
            f"`{text_model_name}` (v3 run {scorer.text_meta['run']}, `{scorer.text_ckpt}`, "
            f"{scorer.text_decoding} thresholds)" if "run" in scorer.text_meta
            else f"`{text_model_name}` (`{scorer.text_ckpt}`, {scorer.text_decoding} thresholds)"
        )
        gr.Markdown(
            "# Hate-target scoring demo\n"
            "Scores one Reddit post for the five ViTHSD targets: **individuals, groups, religion_creed, "
            "race_ethnicity, politics**.\n\n"
            "Levels follow the ViTHSD / ViHSD scheme: `0 NORMAL` (target not mentioned), `1 CLEAN` "
            "(mentioned, no abuse), `2 OFFENSIVE` (abusive words, not aimed at the target), "
            "`3 HATE` (aimed abuse, including sarcasm/metaphor). A post's level is the max of its text "
            "and image levels.\n\n"
            f"**Models:** the text branch is the recommended {text_model_label} from "
            "`runs/final_evaluation/recommendation.json`; the image branch is an OCR XLM-R large + SigLIP2 "
            "mean ensemble.\n\n"
            "**Research prototype:** the models are fine-tuned baselines trained partly "
            "on LLM-generated (silver) labels, so predictions are indicative, not ground truth."
        )
        with gr.Row():
            with gr.Column(scale=3):
                text_in = gr.Textbox(
                    label="Post text — title and body, one block per line",
                    lines=10,
                    placeholder="Tiêu đề bài viết…\n\nNội dung / bình luận…",
                )
                images_in = gr.File(
                    label="Post images (optional)",
                    file_count="multiple",
                    file_types=["image"],
                    type="filepath",
                )
                submit_btn = gr.Button("Score post", variant="primary")
            with gr.Column(scale=4):
                table_out = gr.Dataframe(
                    label="Predicted levels (0 NORMAL · 1 CLEAN · 2 OFFENSIVE · 3 HATE)",
                    headers=["category", "text", "image", "combined"],
                    datatype="str",
                    interactive=False,
                    wrap=True,
                )
                ocr_out = gr.Textbox(label="OCR text of each image", lines=8, interactive=False, autoscroll=False)
        submit_btn.click(submit, inputs=[text_in, images_in], outputs=[table_out, ocr_out])
        text_in.submit(submit, inputs=[text_in, images_in], outputs=[table_out, ocr_out])
    return demo


if __name__ == "__main__":
    build_ui().launch()

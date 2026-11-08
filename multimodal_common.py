"""Shared code for the multimodal notebooks.

Used by multimodal_baselines.ipynb, v3_text_training.ipynb, image_model_training.ipynb,
ocr_rows_build.ipynb and v3_ocr_augmentation_compare.ipynb.
The BamiBERT model class, decoding and metrics are identical to v0/v2
(v2_bamibert_training.ipynb), so v0/v2 checkpoints load unchanged and scores are
comparable across runs.
"""

import json
import math
import random
import re
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModel,
    AutoTokenizer,
    PreTrainedTokenizerFast,
    RobertaTokenizerFast,
    get_linear_schedule_with_warmup,
)

ROOT = Path(__file__).resolve().parent
CATS = ["individuals", "groups", "religion_creed", "race_ethnicity", "politics"]
N_CATS = len(CATS)
N_LEVELS = 4
TEXT_COLS = [f"{c}_text" for c in CATS]
IMAGE_COLS = [f"{c}_image" for c in CATS]
MODEL_NAME = "Qualcomm-AI-Research/BamiBERT"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MM_TEST = ROOT / "data" / "reddit_scrape" / "test" / "multimodal-test-data.csv"
MM_TRAIN_TEXT = ROOT / "data" / "reddit_scrape" / "train" / "multimodal-train-text-data.csv"
MM_TRAIN_IMAGES = ROOT / "data" / "reddit_scrape" / "train" / "images_labeled.csv"
# CSV image paths are relative ("images/<file>.jpg"), so the roots point at the dirs containing images/.
TEST_IMAGE_ROOT = ROOT / "data" / "reddit_scrape" / "test"
TRAIN_IMAGE_ROOT = ROOT / "data" / "reddit_scrape" / "train"
MM_RUN_DIR = ROOT / "runs" / "mm"
OCR_CACHE = MM_RUN_DIR / "ocr_easyocr.csv"
EMBED_MODEL = "google/siglip2-base-patch16-224"


def read_csv(path):
    # keep_default_na=False: the literal note "NaN" (English-only images) must stay a string.
    return pd.read_csv(path, dtype=str, keep_default_na=False)


# ---------------------------------------------------------------- data


def load_mm_test():
    """Multimodal test posts with absolute image paths and int text/image gold."""
    df = read_csv(MM_TEST)
    df.columns = [c.lstrip("\ufeff") for c in df.columns]
    df["image_paths"] = df["image"].map(
        lambda s: [str(TEST_IMAGE_ROOT / p) for p in s.split("|") if p]
    )
    for col in TEXT_COLS + IMAGE_COLS:
        df[col] = df[col].astype(int)
    return df


def load_mm_train_text():
    df = read_csv(MM_TRAIN_TEXT)
    df.columns = [c.lstrip("\ufeff") for c in df.columns]
    for col in TEXT_COLS:
        df[col] = df[col].astype(int)
    return df


def load_mm_train_images():
    df = read_csv(MM_TRAIN_IMAGES)
    df.columns = [c.lstrip("\ufeff") for c in df.columns]
    df["path"] = df["image_path"].map(lambda p: str(TRAIN_IMAGE_ROOT / p))
    for col in IMAGE_COLS:
        df[col] = df[col].astype(int)
    return df


def is_dev_post(post_id, dev_frac=0.10):
    # Stable hash split: the same post is always on the same side, across runs and notebooks.
    return (zlib.crc32(post_id.encode("utf-8")) % 10_000) < dev_frac * 10_000


def split_post_text(text):
    """Title/paragraph pieces, matching how the training text was chunked (one piece per line block)."""
    parts = [p.strip() for p in re.split(r"\n+", text)]
    return [p for p in parts if p] or [text.strip()]


def max_by_group(levels, groups):
    """Element-wise max of (n, N_CATS) levels per group, in first-appearance group order."""
    order = list(dict.fromkeys(groups))
    index = {g: i for i, g in enumerate(order)}
    out = np.zeros((len(order), levels.shape[1]), dtype=np.int64)
    for row, g in zip(levels, groups):
        out[index[g]] = np.maximum(out[index[g]], row)
    return order, out


# ---------------------------------------------------------------- model


class TargetLevelModel(nn.Module):
    """Shared encoder + one 4-level head per category. State-dict names match v0/v2 checkpoints."""

    def __init__(self, base_name=MODEL_NAME, dropout=0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(base_name)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.heads = nn.ModuleList([nn.Linear(hidden, N_LEVELS) for _ in range(N_CATS)])

    def pooled(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return out.last_hidden_state[:, 0]

    def forward(self, input_ids, attention_mask, extra=None):
        pooled = self.dropout(self.pooled(input_ids, attention_mask))
        return [head(pooled) for head in self.heads]


class FusionModel(TargetLevelModel):
    """BamiBERT [CLS] of the OCR text concatenated with a projected frozen image embedding."""

    def __init__(self, embed_dim, base_name=MODEL_NAME, dropout=0.1, proj_dim=256):
        super().__init__(base_name, dropout)
        hidden = self.encoder.config.hidden_size
        self.img_proj = nn.Sequential(nn.Linear(embed_dim, proj_dim), nn.GELU(), nn.Dropout(dropout))
        self.heads = nn.ModuleList([nn.Linear(hidden + proj_dim, N_LEVELS) for _ in range(N_CATS)])

    def forward(self, input_ids, attention_mask, extra=None):
        text = self.dropout(self.pooled(input_ids, attention_mask))
        joint = torch.cat([text, self.img_proj(extra)], dim=-1)
        return [head(joint) for head in self.heads]


class EmbeddingHead(nn.Module):
    """Image-only baseline: MLP over a frozen image embedding."""

    def __init__(self, embed_dim, hidden=512, dropout=0.1):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(embed_dim, hidden), nn.GELU(), nn.Dropout(dropout))
        self.heads = nn.ModuleList([nn.Linear(hidden, N_LEVELS) for _ in range(N_CATS)])

    def forward(self, extra):
        h = self.body(extra)
        return [head(h) for head in self.heads]


# Backbones whose hub repo ships no loadable tokenizer config: (repo, tokenizer.json) with the same vocabulary.
# uitnlp/visobert has only sentencepiece.bpe.model, which transformers 5 fails to convert; 5CD-AI's
# continued-pretraining copy ships its tokenizer.json (ids = spm ids + 1, the XLM-R fairseq offset, 15,004 rows).
TOKENIZER_FILES = {"uitnlp/visobert": ("5CD-AI/visobert-14gb-corpus", "tokenizer.json")}
# Backbones that reuse another repo's tokenizer: uitnlp/CafeBERT is XLM-R large continued-pretrained on Vietnamese
# and ships the byte-identical sentencepiece.bpe.model (sha256 cfc8146a...), but no loadable tokenizer config.
TOKENIZER_REPOS = {"uitnlp/CafeBERT": "FacebookAI/xlm-roberta-large"}

# Backbones pretrained on word-segmented Vietnamese (syllables of one word joined by "_", e.g. "Tô_Lâm").
# Their vocabulary has the joined forms, so raw comments must be segmented before tokenizing or whole
# words come out as <unk>/fragments. load_tokenizer wraps these so callers keep passing raw text.
SEGMENTED_BACKBONES = {"vinai/phobert-base-v2"}


class SegmentedTokenizer:
    """pyvi word segmentation in front of a hub tokenizer; all other attributes are delegated."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, text, **kwargs):
        from pyvi import ViTokenizer

        if isinstance(text, str):
            text = ViTokenizer.tokenize(text)
        else:
            text = [ViTokenizer.tokenize(t) for t in text]
        return self.tokenizer(text, **kwargs)

    def __len__(self):
        return len(self.tokenizer)

    def __getattr__(self, name):
        # Only attributes the wrapper lacks land here: ids, vocab, save_pretrained, etc. pass through.
        if name == "tokenizer":  # set in __init__; never recurse on a half-built instance
            raise AttributeError(name)
        return getattr(self.tokenizer, name)


def load_tokenizer(model_name=MODEL_NAME):
    """Tokenizer for a backbone. BamiBERT keeps the class v0/v2 were trained with."""
    if model_name == MODEL_NAME:
        return RobertaTokenizerFast.from_pretrained(model_name)
    if model_name in TOKENIZER_FILES:
        from huggingface_hub import hf_hub_download

        return PreTrainedTokenizerFast(
            tokenizer_file=hf_hub_download(*TOKENIZER_FILES[model_name]),
            bos_token="<s>", eos_token="</s>", unk_token="<unk>", pad_token="<pad>",
            cls_token="<s>", sep_token="</s>", mask_token="<mask>",
        )
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_REPOS.get(model_name, model_name))
    return SegmentedTokenizer(tokenizer) if model_name in SEGMENTED_BACKBONES else tokenizer


def load_text_checkpoint(ckpt_dir):
    """Load an exported checkpoint (best.pt + best_model.json) of any backbone for inference."""
    ckpt_dir = ROOT / ckpt_dir
    meta = json.loads((ckpt_dir / "best_model.json").read_text(encoding="utf-8"))
    model = TargetLevelModel(meta["model_name"]).to(DEVICE)
    model.load_state_dict(torch.load(ckpt_dir / meta["checkpoint"], weights_only=True, map_location=DEVICE))
    model.eval()
    return model, meta


# ---------------------------------------------------------------- inference


class TextDataset(Dataset):
    def __init__(self, texts, tokenizer, max_len, labels=None, weights=None, extra=None, masks=None):
        self.texts = list(texts)
        self.tokenizer = tokenizer
        self.max_len = max_len
        # np.array copies: pandas 3 hands out read-only views, which torch.from_numpy warns about.
        self.labels = None if labels is None else np.array(labels, dtype=np.int64)
        self.weights = None if weights is None else np.array(weights, dtype=np.float32)
        self.extra = None if extra is None else np.array(extra, dtype=np.float32)
        # Per-category supervision mask (n, N_CATS) of 0/1: 0 = pseudo-label rejected for that category.
        self.masks = None if masks is None else np.array(masks, dtype=np.float32)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        enc = self.tokenizer(self.texts[i], max_length=self.max_len, truncation=True, padding="max_length")
        item = {
            "input_ids": torch.tensor(enc["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(enc["attention_mask"], dtype=torch.long),
        }
        if self.labels is not None:
            item["labels"] = torch.from_numpy(self.labels[i])
        if self.weights is not None:
            item["weight"] = torch.tensor(self.weights[i])
        if self.extra is not None:
            item["extra"] = torch.from_numpy(self.extra[i])
        if self.masks is not None:
            item["mask"] = torch.from_numpy(self.masks[i])
        return item


def _forward(model, batch):
    extra = batch["extra"].to(DEVICE) if "extra" in batch else None
    return model(batch["input_ids"].to(DEVICE), batch["attention_mask"].to(DEVICE), extra)


def predict_probs(model, tokenizer, texts, max_len, batch_size=32, extra=None):
    """(n, N_CATS, N_LEVELS) softmax probabilities."""
    loader = DataLoader(TextDataset(texts, tokenizer, max_len, extra=extra), batch_size=batch_size, shuffle=False)
    chunks = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            with torch.amp.autocast(DEVICE.type):
                outs = _forward(model, batch)
            chunks.append(torch.softmax(torch.stack(outs, dim=1).float(), dim=-1).cpu().numpy())
    if not chunks:
        return np.zeros((0, N_CATS, N_LEVELS), dtype=np.float32)
    return np.concatenate(chunks, axis=0)


def decode(probs, thresholds=None):
    """Argmax, or v0-style presence gate (1 - P(level 0) >= threshold) then severity argmax."""
    if thresholds is None:
        return probs.argmax(axis=-1)
    pred = np.zeros((probs.shape[0], N_CATS), dtype=np.int64)
    for j, c in enumerate(CATS):
        present = (1.0 - probs[:, j, 0]) >= thresholds[c]
        severity = probs[:, j, 1:].argmax(axis=1) + 1
        pred[present, j] = severity[present]
    return pred


# ---------------------------------------------------------------- metrics (same as v2)


def _sets(row, with_level):
    if with_level:
        return {(j, int(v)) for j, v in enumerate(row) if v > 0}
    return {j for j, v in enumerate(row) if v > 0}


def _item_f1(gold, pred, with_level):
    # Per-item F1 averaged over items; an empty/empty item scores 0.0 (repo convention).
    scores = []
    for g_row, p_row in zip(gold, pred):
        g, p = _sets(g_row, with_level), _sets(p_row, with_level)
        tp, fp, fn = len(g & p), len(p - g), len(g - p)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return float(np.mean(scores)) if scores else 0.0


def tl_metrics(gold, pred):
    gold, pred = np.asarray(gold), np.asarray(pred)
    return {
        "target_only_f1": _item_f1(gold, pred, with_level=False),
        "target_level_f1": _item_f1(gold, pred, with_level=True),
    }


def presence_f1(pred_present, gold_present):
    tp = int((pred_present & gold_present).sum())
    fp = int((pred_present & ~gold_present).sum())
    fn = int((~pred_present & gold_present).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return 2 * prec * rec / (prec + rec) if prec + rec else 0.0


def per_category_report(gold, pred):
    gold, pred = np.asarray(gold), np.asarray(pred)
    return pd.DataFrame(
        {
            c: {
                "gold_present": int((gold[:, j] > 0).sum()),
                "presence_f1": presence_f1(pred[:, j] > 0, gold[:, j] > 0),
                "level_acc": float((pred[:, j] == gold[:, j]).mean()),
            }
            for j, c in enumerate(CATS)
        }
    ).T


def tune_presence_thresholds(gold, probs, grid=None):
    grid = np.arange(0.05, 1.0, 0.05) if grid is None else grid
    best = {}
    for j, c in enumerate(CATS):
        scores = [presence_f1((1.0 - probs[:, j, 0]) >= t, gold[:, j] > 0) for t in grid]
        best[c] = float(grid[int(np.argmax(scores))])
    return best


# ---------------------------------------------------------------- training


def effective_weights(labels, weights, beta=0.999, masks=None):
    """Effective-number class weights per category (Cui et al. 2019), counts weighted by row weight.

    masks: optional (n, N_CATS) 0/1 supervision mask; a category's counts then ignore rows whose
    label for it is a rejected pseudo-label. None counts every row, as before.
    """
    labels = np.asarray(labels)
    weights = np.asarray(weights, dtype=np.float64)
    masks = None if masks is None else np.asarray(masks, dtype=np.float64)
    out = []
    for j in range(N_CATS):
        wj = weights if masks is None else weights * masks[:, j]
        counts = np.array([wj[labels[:, j] == lvl].sum() for lvl in range(N_LEVELS)])
        enc = (1.0 - beta ** np.maximum(counts, 1.0)) / (1.0 - beta)
        w = 1.0 / enc
        out.append(torch.tensor(w / w.sum() * N_LEVELS, dtype=torch.float32))
    return out


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def weighted_ce_loss(outs, labels, row_weight, class_weights, mask=None):
    """v2 loss: per-category class-weighted CE scaled by row weight, normalized by summed weights.

    mask: optional (n, N_CATS) 0/1 supervision mask. A category's cell is dropped from both the
    numerator and the denominator when its mask is 0, so an unsupervised pseudo-label costs
    nothing for that category. None reproduces the v2 loss exactly.
    """
    loss = torch.zeros((), device=labels.device)
    mask = None if mask is None else torch.as_tensor(mask, dtype=torch.float32, device=labels.device)
    for j in range(N_CATS):
        class_w = class_weights[j].to(labels.device)
        ce = F.cross_entropy(outs[j].float(), labels[:, j], weight=class_w, reduction="none")
        numerator = row_weight * ce
        denominator = row_weight * class_w[labels[:, j]]
        if mask is not None:
            numerator = numerator * mask[:, j]
            denominator = denominator * mask[:, j]
        denominator = denominator.sum()
        if denominator > 0:
            loss = loss + numerator.sum() / denominator
    return loss


def train_bamibert(
    model,
    tokenizer,
    train,
    dev,
    checkpoint_path,
    *,
    seed,
    max_len=192,
    batch_size=32,
    epochs=8,
    lr=2e-5,
    head_lr=1e-4,
    warmup_frac=0.10,
    weight_decay=0.01,
    patience=3,
    min_epochs=3,
    beta=0.999,
):
    """Train any TargetLevelModel/FusionModel; keep the epoch with the best dev TL-F1 (argmax).

    train/dev: dicts with "texts", "labels" (n, N_CATS) and optional "weights", "extra", "masks"
    ((n, N_CATS) 0/1 supervision mask; without it every cell is supervised, as in v2).
    Selection uses dev only; test data never enters this function.
    """
    seed_everything(seed)
    weights = train.get("weights", np.ones(len(train["texts"]), dtype=np.float32))
    masks = train.get("masks")
    class_weights = effective_weights(train["labels"], weights, beta, masks)
    loader = DataLoader(
        TextDataset(train["texts"], tokenizer, max_len, train["labels"], weights, train.get("extra"), masks),
        batch_size=batch_size,
        shuffle=True,
    )
    encoder_params = list(model.encoder.parameters())
    encoder_ids = {id(p) for p in encoder_params}
    head_params = [p for p in model.parameters() if id(p) not in encoder_ids]
    optimizer = torch.optim.AdamW(
        [{"params": encoder_params, "lr": lr}, {"params": head_params, "lr": head_lr}],
        weight_decay=weight_decay,
    )
    total_steps = len(loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(warmup_frac * total_steps), total_steps)
    scaler = torch.amp.GradScaler(DEVICE.type)

    best_f1, best_epoch, bad_epochs, history = -1.0, -1, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        for batch in loader:
            optimizer.zero_grad()
            with torch.amp.autocast(DEVICE.type):
                outs = _forward(model, batch)
            loss = weighted_ce_loss(
                outs,
                batch["labels"].to(DEVICE),
                batch["weight"].to(DEVICE),
                class_weights,
                batch["mask"].to(DEVICE) if "mask" in batch else None,
            )
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.item()
        dev_probs = predict_probs(model, tokenizer, dev["texts"], max_len, batch_size, dev.get("extra"))
        dev_f1 = tl_metrics(dev["labels"], dev_probs.argmax(-1))["target_level_f1"]
        history.append({"epoch": epoch, "train_loss": running / len(loader), "dev_tl_f1": dev_f1, "time_s": time.time() - t0})
        print(f"[seed {seed}] epoch {epoch}/{epochs} loss={running / len(loader):.4f} dev TL-F1={dev_f1:.4f} ({time.time() - t0:.0f}s)")
        if dev_f1 > best_f1:
            best_f1, best_epoch, bad_epochs = dev_f1, epoch, 0
            torch.save(model.state_dict(), checkpoint_path)
        elif epoch >= min_epochs:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"early stop at epoch {epoch}")
                break

    model.load_state_dict(torch.load(checkpoint_path, weights_only=True, map_location=DEVICE))
    dev_probs = predict_probs(model, tokenizer, dev["texts"], max_len, batch_size, dev.get("extra"))
    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "dev_tl_f1": tl_metrics(dev["labels"], dev_probs.argmax(-1))["target_level_f1"],
        "dev_probs": dev_probs,
        "history": history,
        "checkpoint_path": str(checkpoint_path),
    }


def train_embedding_head(train, dev, checkpoint_path, *, seed, epochs=60, lr=1e-3, batch_size=128, patience=10, beta=0.999):
    """Train EmbeddingHead on frozen embeddings; same loss and selection rule as train_bamibert."""
    seed_everything(seed)
    x = torch.tensor(np.asarray(train["extra"]), dtype=torch.float32)
    y = torch.tensor(np.asarray(train["labels"]), dtype=torch.long)
    w = torch.tensor(np.asarray(train.get("weights", np.ones(len(x)))), dtype=torch.float32)
    class_weights = effective_weights(train["labels"], w.numpy(), beta)
    dev_x = torch.tensor(np.asarray(dev["extra"]), dtype=torch.float32, device=DEVICE)
    model = EmbeddingHead(x.shape[1]).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    best_f1, best_epoch, bad = -1.0, -1, 0
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(x))
        for start in range(0, len(x), batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            loss = weighted_ce_loss(model(x[idx].to(DEVICE)), y[idx].to(DEVICE), w[idx].to(DEVICE), class_weights)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            dev_probs = torch.softmax(torch.stack(model(dev_x), dim=1), dim=-1).cpu().numpy()
        dev_f1 = tl_metrics(dev["labels"], dev_probs.argmax(-1))["target_level_f1"]
        if dev_f1 > best_f1:
            best_f1, best_epoch, bad = dev_f1, epoch, 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(torch.load(checkpoint_path, weights_only=True, map_location=DEVICE))
    print(f"[seed {seed}] embedding head: best epoch {best_epoch}, dev TL-F1={best_f1:.4f}")
    return model, {"seed": seed, "best_epoch": best_epoch, "dev_tl_f1": best_f1, "checkpoint_path": str(checkpoint_path)}


def predict_embedding_head(model, extra):
    model.eval()
    with torch.no_grad():
        x = torch.tensor(np.asarray(extra), dtype=torch.float32, device=DEVICE)
        return torch.softmax(torch.stack(model(x), dim=1), dim=-1).cpu().numpy()


def select_best(candidates):
    for c in candidates:
        if not math.isfinite(c["dev_tl_f1"]):
            raise ValueError(f"seed {c['seed']} has a nonfinite dev score")
    # Ties go to the lower seed, as in v2.
    return max(candidates, key=lambda c: (c["dev_tl_f1"], -c["seed"]))


# ---------------------------------------------------------------- image features (cached)


def _rel(path):
    return str(Path(path).resolve().relative_to(ROOT))


def ocr_images(paths, cache_path=OCR_CACHE):
    """EasyOCR (vi+en) text per image path; results are cached and only missing paths are run.

    The same OCR must be used for train and test images, so everything goes through this cache.
    """
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache = dict(read_csv(cache_path).values) if cache_path.exists() else {}
    missing = [p for p in dict.fromkeys(paths) if _rel(p) not in cache]
    if missing:
        import easyocr  # Imported lazily: only needed when the cache is incomplete.

        reader = easyocr.Reader(["vi", "en"], gpu=torch.cuda.is_available(), verbose=False)
        t0 = time.time()
        for i, p in enumerate(missing, 1):
            try:
                text = " ".join(reader.readtext(p, detail=0, paragraph=True))
            except Exception as exc:  # Corrupt/unreadable image: record empty text, keep going.
                print(f"OCR failed for {p}: {exc}")
                text = ""
            cache[_rel(p)] = text
            if i % 200 == 0 or i == len(missing):
                pd.DataFrame(sorted(cache.items()), columns=["path", "text"]).to_csv(cache_path, index=False)
                print(f"OCR {i}/{len(missing)} ({(time.time() - t0) / i:.2f}s/img)")
    return [cache[_rel(p)] for p in paths]


def image_embeddings(paths, cache_path, batch_size=32):
    """L2-normalised frozen SigLIP2 image embeddings, cached as .npz keyed by relative path."""
    from PIL import Image
    from transformers import AutoImageProcessor

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache = {}
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=False)
        cache = dict(zip(data["paths"].tolist(), data["emb"]))
    missing = [p for p in dict.fromkeys(paths) if _rel(p) not in cache]
    if missing:
        processor = AutoImageProcessor.from_pretrained(EMBED_MODEL)
        model = AutoModel.from_pretrained(EMBED_MODEL).to(DEVICE).eval()
        for start in range(0, len(missing), batch_size):
            batch = missing[start : start + batch_size]
            images = [Image.open(p).convert("RGB") for p in batch]
            inputs = processor(images=images, return_tensors="pt").to(DEVICE)
            with torch.no_grad(), torch.amp.autocast(DEVICE.type):
                out = model.get_image_features(**inputs)
            emb = out.pooler_output if hasattr(out, "pooler_output") else out
            emb = F.normalize(emb.float(), dim=-1).cpu().numpy()
            for p, e in zip(batch, emb):
                cache[_rel(p)] = e
        keys = sorted(cache)
        np.savez(cache_path, paths=np.array(keys), emb=np.stack([cache[k] for k in keys]))
        del model
        torch.cuda.empty_cache()
    return np.stack([cache[_rel(p)] for p in paths])

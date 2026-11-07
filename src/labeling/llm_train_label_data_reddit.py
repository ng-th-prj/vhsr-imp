import argparse
import base64
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd  # pyright: ignore[reportMissingImports]
from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

from llm_train_label_images_reddit import RUBRIC as IMAGE_RUBRIC

load_dotenv()

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "reddit_scrape"
TEXT_SOURCE = DATA / "processed" / "text_chunks_all_processed.csv"
IMAGE_SOURCE = DATA / "train" / "images.csv"
IMAGE_ROOT = DATA / "train"
OUT_DIR = ROOT / "runs" / "train_labels"

# One model for prefill, review and images: DeepSeek V4.1 Flash on the DeepSeek API.
MODEL = "deepseek-flash"
BASE_URL = "https://api.deepseek.com"
CATS = ["individuals", "groups", "religion_creed", "race_ethnicity", "politics"]
LOW_CONFIDENCE = 0.6  # Targets below this confidence are listed as `low=` in the note.

client = OpenAI(base_url=BASE_URL, api_key=os.environ.get("DEEPSEEK_API_KEY", "missing"))


# ---------------------------------------------------------------- text prompts

# Rubric of text_chunks_labeling2/RUBRIC.md, with the target definitions the slice prefills used.
TEXT_RUBRIC = """
Bạn chú giải TARGET cho một đoạn (chunk) bài đăng Reddit tiếng Việt theo định
dạng ViTHSD. Chấm 5 target, mỗi target một mức 0-3, độc lập với nhau.

THANG MỨC
0 NORMAL: target không xuất hiện trong chunk.
1 CLEAN: target xuất hiện, không có từ ngữ/ý xúc phạm.
2 OFFENSIVE: target xuất hiện, chunk có từ ngữ xúc phạm nhưng KHÔNG nhắm vào target này.
3 HATE: target xuất hiện và chunk có ý lăng mạ/công kích/chế giễu chính target (kể cả mỉa mai).
Mức là MỨC ĐỘ xúc phạm, KHÔNG phải số lượng người/nhóm được nhắc tới.

TARGET
individuals: một cá nhân cụ thể (tên, biệt danh, username, hoặc cách gọi rõ ràng một người).
groups: nhóm, tập thể, cộng đồng, tổ chức, hoặc lớp người tổng quát (phụ nữ, bò đỏ, công an, giới trẻ...).
religion_creed: tôn giáo, tín ngưỡng, hoặc người theo tôn giáo.
race_ethnicity: chủng tộc, sắc tộc, vùng miền, quốc tịch, dân tộc. Thận trọng: nhắc quốc gia
  thoáng qua, không nhắm tới người của nơi đó, là 0.
politics: chính quyền, cơ quan nhà nước, lãnh đạo, đảng phái, chính sách, người làm chính trị.

QUY TẮC
- Chỉ chấm nội dung `chunk`. `title` chỉ là ngữ cảnh, trừ khi chunk chính là title.
- Tin tức/báo cáo trung tính thường là 0 hoặc 1, không phải 3.
- Chính quyền như một tập thể có thể là groups=3 và politics=3.
- Các cách gọi miệt thị (thằng, chó, bò đỏ, 3 que, bưng bô, ngu...) nhắm vào target là 3.
"""

PREFILL_PROMPT = TEXT_RUBRIC + """
Trả về JSON (không Markdown), mỗi target gồm mức và độ tin cậy 0-1:
{"individuals": {"level": 0, "confidence": 0.9}, "groups": {...}, "religion_creed": {...},
 "race_ethnicity": {...}, "politics": {...}}
"""

REVIEW_PROMPT = TEXT_RUBRIC + """
Bạn nhận chunk cùng một bản chấm sơ bộ (prefill). Đọc lại toàn bộ chunk theo
rubric và sửa các mức sai. Không sao chép prefill một cách máy móc.

Trả về JSON (không Markdown):
{"T": [individuals, groups, religion_creed, race_ethnicity, politics], "reason": "lý do ngắn cho các mức đã sửa, hoặc rỗng"}
"""


# ---------------------------------------------------------------- API helper


def request_json(messages, label, validate, max_retries=5, max_tokens=600):
    """One chat call returning validated JSON; retries on provider, truncation and parse errors."""
    for attempt in range(1, max_retries + 1):
        content = None
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                response_format={"type": "json_object"},
                max_tokens=max_tokens,
                temperature=0.0,
            )
            if response.choices[0].finish_reason != "stop":
                raise ValueError(f"finish_reason={response.choices[0].finish_reason!r}")
            content = response.choices[0].message.content
            return validate(json.loads(content))
        except (json.JSONDecodeError, ValueError, KeyError, TypeError, OpenAIError) as error:
            preview = repr(content[:300]) if content else "<empty>"
            print(f"{label} error (attempt {attempt}/{max_retries}): {error}; content={preview}")
            if attempt == max_retries:
                raise RuntimeError(f"{label} failed after {max_retries} attempts") from error
            time.sleep(min(2 ** (attempt - 1), 30))
    raise AssertionError("unreachable")


def _levels(values):
    if len(values) != len(CATS) or not all(isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 3 for v in values):
        raise ValueError(f"bad levels {values}")
    return values


def _validate_prefill(data):
    out = {}
    for c in CATS:
        level = _levels([data[c]["level"]])[0]
        confidence = float(data[c]["confidence"])
        if not 0.0 <= confidence <= 1.0:
            raise ValueError(f"{c}: confidence {confidence}")
        out[c] = (level, confidence)
    return out


def _validate_review(data):
    return {"T": _levels(list(data["T"])), "reason": str(data.get("reason", ""))}


def _validate_image(data):
    return {"I": _levels(list(data["I"])), "note": str(data["note"])}


# ---------------------------------------------------------------- text labeling


def text_user_message(row):
    is_title = row["chunk_type"] == "title"
    return json.dumps(
        {"title": row["title"], "chunk": row["clean_text"], "is_title_chunk": is_title},
        ensure_ascii=False,
    )


def label_text_row(row):
    """Prefill, then review; the note has the same format as the training data."""
    user = text_user_message(row)
    prefill = request_json(
        [{"role": "system", "content": PREFILL_PROMPT}, {"role": "user", "content": user}],
        f"prefill {row['post_id']}/{row['chunk_id']}",
        _validate_prefill,
    )
    prefill_levels = [prefill[c][0] for c in CATS]
    review = request_json(
        [
            {"role": "system", "content": REVIEW_PROMPT},
            {"role": "user", "content": user + "\nPREFILL: " + json.dumps(dict(zip(CATS, prefill_levels)))},
        ],
        f"review {row['post_id']}/{row['chunk_id']}",
        _validate_review,
    )
    final = review["T"]

    note = [f"auto-judge; lang={row['action']}; min_conf={min(conf for _, conf in prefill.values()):.2f}"]
    low = [f"{c}={prefill[c][0]}@{prefill[c][1]:.2f}" for c in CATS if prefill[c][1] < LOW_CONFIDENCE]
    if low:
        note.append("low=" + ",".join(low))
    changed = [f"{c} {a}->{b}" for c, a, b in zip(CATS, prefill_levels, final) if a != b]
    if changed:
        note.append("manual: " + ", ".join(changed))
    return {
        "post_id": row["post_id"],
        "chunk_id": row["chunk_id"],
        "chunk_type": row["chunk_type"],
        "text": row["clean_text"],
        **{f"{c}_text": v for c, v in zip(CATS, final)},
        "note": "; ".join(note),
    }


def load_text_rows():
    df = pd.read_csv(TEXT_SOURCE, dtype=str, keep_default_na=False)
    df.columns = [c.lstrip("\ufeff") for c in df.columns]
    # Same selection as the sessions: Vietnamese and mixed Vietnamese-English chunks only.
    return df[df["action"].isin(["vi", "vi-en"])].reset_index(drop=True)


# ---------------------------------------------------------------- image labeling


def image_messages(row):
    data = base64.b64encode((IMAGE_ROOT / row["image_path"]).read_bytes()).decode("ascii")
    return [
        {"role": "system", "content": IMAGE_RUBRIC + '\nTrả về JSON (không Markdown): {"I": [5 số nguyên 0-3], "note": "một câu"}'},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": f"image_id: {row['image_id']}"},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}},
            ],
        },
    ]


def label_image_row(row):
    result = request_json(image_messages(row), f"image {row['image_id']}", _validate_image)
    return {
        "post_id": row["post_id"],
        "image_id": row["image_id"],
        "image_path": row["image_path"],
        **{f"{c}_image": v for c, v in zip(CATS, result["I"])},
        "note": result["note"],
    }


def load_image_rows():
    df = pd.read_csv(IMAGE_SOURCE, dtype=str, keep_default_na=False)
    df.columns = [c.lstrip("\ufeff") for c in df.columns]
    return df.sort_values(["post_id", "image_id"]).reset_index(drop=True)


# ---------------------------------------------------------------- driver


def run(rows, label_fn, key_cols, output, workers):
    """Label rows in parallel, appending to `output`; rows already in `output` are skipped (resume)."""
    output.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if output.exists():
        prev = pd.read_csv(output, dtype=str, keep_default_na=False)
        done = set(zip(*(prev[c] for c in key_cols)))
    todo = [r for r in rows.to_dict(orient="records") if tuple(r[c] for c in key_cols) not in done]
    print(f"{len(rows)} rows, {len(done)} already labeled, {len(todo)} to go -> {output}")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, record in enumerate(pool.map(label_fn, todo), 1):
            pd.DataFrame([record]).to_csv(output, mode="a", header=not output.exists(), index=False, encoding="utf-8")
            if i % 50 == 0 or i == len(todo):
                print(f"{i}/{len(todo)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("modality", choices=["text", "image"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true", help="print the prompts for the first row, no API call")
    args = parser.parse_args()

    if args.modality == "text":
        rows, label_fn, keys = load_text_rows(), label_text_row, ["post_id", "chunk_id"]
    else:
        rows, label_fn, keys = load_image_rows(), label_image_row, ["image_id"]
    if args.limit:
        rows = rows.head(args.limit)

    if args.dry_run:
        first = rows.iloc[0].to_dict()
        if args.modality == "text":
            print("=== PREFILL SYSTEM ===\n" + PREFILL_PROMPT + "\n=== REVIEW SYSTEM ===\n" + REVIEW_PROMPT)
            print("=== USER ===\n" + text_user_message(first))
        else:
            print("=== SYSTEM ===\n" + image_messages(first)[0]["content"])
            print("=== USER ===\nimage_id:", first["image_id"], "+", first["image_path"])
        print(f"\nmodel={MODEL} base_url={BASE_URL} rows={len(rows)}")
        return

    if not os.environ.get("DEEPSEEK_API_KEY"):
        raise SystemExit("DEEPSEEK_API_KEY is not set (add it to .env)")
    output = args.output or OUT_DIR / f"{args.modality}_labels.csv"
    manifest = OUT_DIR / f"{args.modality}_manifest.json"
    if not manifest.exists():
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        manifest.write_text(
            json.dumps({"model": MODEL, "base_url": BASE_URL, "modality": args.modality,
                        "pipeline": "prefill+review" if args.modality == "text" else "single-pass",
                        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, indent=2) + "\n",
            encoding="utf-8",
        )
    run(rows, label_fn, keys, output, args.workers)


if __name__ == "__main__":
    main()

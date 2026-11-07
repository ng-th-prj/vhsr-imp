import json
import os
import time

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

from vihsd_common import (
    CATEGORIES,
    TARGET_SCHEMA,
    validate_result,
)
from vihsd_few_shot import PAPER_EXAMPLES, PASS1_EXAMPLES


# Read OPENROUTER_API_KEY from .env; a missing/invalid key fails on the first request.
load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ.get("OPENROUTER_API_KEY"),
)

# Model used for this pass (pass 1 of the two-pass annotation).
MODEL = "qwen/qwen3.6-35b-a3b"


# <<EXAMPLES>> slot filled from the shared sets below; prompt wording is the labeler spec.
_PROMPT_TEMPLATE = """
Bạn là người chú giải TARGET cho bình luận mạng xã hội tiếng Việt
theo định dạng bộ dữ liệu ViTHSD.

Với mỗi bình luận, bạn chấm mức độ cho 5 target:
individuals, groups, religion_creed, race_ethnicity, politics.

==================================================
THANG MỨC (áp dụng riêng cho từng target)
==================================================

0 - NORMAL:
   Bình luận không liên quan tới target của mục này.

1 - CLEAN:
   Bình luận có liên quan hoặc nhắc tới target, nhưng không có từ ngữ
   xúc phạm/thù địch và không có ý xúc phạm target.

2 - OFFENSIVE:
   Bình luận có liên quan tới target, có từ ngữ xúc phạm/thù địch,
   nhưng nội dung không nhằm xúc phạm target
   (ví dụ: chửi thề để bày tỏ bức xúc, bình luận về tình huống).

3 - HATE:
   Bình luận có liên quan tới target và có ý xúc phạm target.
   Có thể không có từ tục mà dùng ẩn dụ, mỉa mai, miệt thị ngầm.

==================================================
5 TARGET
==================================================

individuals:
   Một cá nhân cụ thể: tên riêng, username, biệt danh, hoặc đại từ
   chỉ một người xác định (mày, nó, thằng này, con này...).

groups:
   Một nhóm, tập thể, cộng đồng, tổ chức, hoặc một lớp người
   (ví dụ: bọn trẻ trâu, công an, dân đen, người bán hàng giả...).

religion_creed:
   Tôn giáo, tín ngưỡng, hoặc người theo tôn giáo/tín ngưỡng.

race_ethnicity:
   Chủng tộc, sắc tộc, vùng miền, quốc tịch, dân tộc.

politics:
   Chính trị: chính quyền, cơ quan nhà nước, lãnh đạo, đảng phái,
   chính sách, người làm chính trị.

==================================================
QUY TẮC CHẤM
==================================================

1. Mỗi target được chấm độc lập. Cùng một bình luận có thể có
   individuals = 1 nhưng politics = 3.
2. Mục không được nhắc tới và không được ngụ ý: chấm 0.
3. Nếu bình luận nhắc tới hoặc gọi tên một người/nhóm cụ thể, dù
   trung tính hay tích cực, hãy chấm ít nhất 1 cho mục tương ứng.
   Chỉ chấm 0 khi mục đó thật sự không xuất hiện.
4. Ngoại lệ của mục 2 và 3: nếu bình luận thể hiện thái độ thù địch,
   miệt thị hoặc phẫn nộ rõ rệt mà không nêu tên target cụ thể, hãy
   mặc định gán individuals = 2 và groups = 2. Chỉ để 0 khi bình luận
   chỉ là cảm thán trung tính/tích cực, câu chúc, câu hỏi mua bán,
   hoặc nói về đồ vật/sự việc vô tri.
5. Nếu bình luận là phản hồi về một người/nhóm đang được nói tới
   (dù không nêu tên) và nội dung hướng tới họ: chấm mức cho
   individuals và/hoặc groups.
6. Phân biệt 2 và 3: tự hỏi "nội dung có nhằm xúc phạm chính target
   không?". Có → 3. Chỉ là chửi thề/bức xúc chung → 2.
   Nếu target được nêu tên và bị miệt thị trực tiếp bằng từ ngữ nặng
   (ngu, chó, đĩ, cút, chết, óc chó, giống loài...): chấm 3.
7. Phân biệt 0 và 1: có nhắc tới target trung tính hoặc tích cực → 1.
   Không liên quan → 0. Khi phân vân giữa 0 và 1 mà target được nhắc
   rõ trong văn bản, chọn 1.

==================================================
DEBUG
==================================================

Với mỗi target, ghi thêm:
- targets: danh sách tên/cách gọi target của mục đó.
- reason: lý do ngắn (tối đa 20 từ) cho mức đã chọn.

debug chỉ để kiểm tra, không phải nhãn chính.
Mục nào chấm 0 thì targets = [] và reason ngắn gọn.

==================================================
NEEDS_REVIEW
==================================================

needs_review = true CHỈ khi không thể xác định mục nào có liên quan
tới target hay không, ví dụ:
- đại từ không có antecedent trong văn bản;
- không rõ một tên/cụm từ là cá nhân hay nhóm;
- cần bình luận trước mới biết đang nói về ai.

needs_review = false nếu đã chấm được các mức một cách chắc chắn.

==================================================
VÍ DỤ
==================================================

<<EXAMPLES>>

==================================================
OUTPUT
==================================================

Chỉ trả về JSON đúng schema, không giải thích, không Markdown:

{
  "individuals": 0,
  "groups": 0,
  "religion_creed": 0,
  "race_ethnicity": 0,
  "politics": 0,
  "debug": {
    "individuals": {"targets": [], "reason": ""},
    "groups": {"targets": [], "reason": ""},
    "religion_creed": {"targets": [], "reason": ""},
    "race_ethnicity": {"targets": [], "reason": ""},
    "politics": {"targets": [], "reason": ""}
  },
  "needs_review": false
}
"""


# Few-shot example formatting
def _format_examples():
    blocks = []
    for index, example in enumerate(
        PAPER_EXAMPLES + PASS1_EXAMPLES, 1
    ):
        # One numbered block per example; JSON-encode comment/output so quotes/newlines cannot break the prompt.
        blocks.append(
            f"VÍ DỤ {index}\n"
            f"Bình luận: "
            f"{json.dumps(example['content'], ensure_ascii=False)}\n"
            f"Kết quả:\n"
            f"{json.dumps(example['output'], ensure_ascii=False)}"
        )

    # Blank line between blocks keeps examples visually separated.
    return "\n\n".join(blocks)


# Examples are static, so the prompt is rendered once at import time.
SYSTEM_PROMPT = _PROMPT_TEMPLATE.replace(
    "<<EXAMPLES>>", _format_examples()
)


# Structured response holder and model call
class TargetLevelSchema:
    # Defaults are a neutral annotation (all levels 0) so a partial instance still serializes validly.
    def __init__(
        self,
        levels=None,
        debug=None,
        needs_review=False,
    ):
        self.levels = levels or {
            category: 0 for category in CATEGORIES
        }
        self.debug = debug or {
            category: {"targets": [], "reason": ""}
            for category in CATEGORIES
        }
        self.needs_review = needs_review

    def llm_call(self, text, max_retries=5):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")

        # Retry transient errors, bad JSON, and schema violations; exhaustion re-raises as RuntimeError.
        for attempt in range(1, max_retries + 1):
            content = None
            try:
                # temp=0; strict json_schema + require_parameters enforce TARGET_SCHEMA; response-healing repairs JSON.
                response = client.chat.completions.create(
                    model=MODEL,
                    messages=[
                        {
                            "role": "system",
                            "content": SYSTEM_PROMPT,
                        },
                        {
                            "role": "user",
                            "content": text,
                        },
                    ],
                    response_format={
                        "type": "json_schema",
                        "json_schema": {
                            "name": "vihsd_target_levels",
                            "strict": True,
                            "schema": TARGET_SCHEMA,
                        },
                    },
                    max_tokens=900,
                    extra_body={
                        "provider": {"require_parameters": True},
                        "reasoning": {"enabled": False},
                        "plugins": [{"id": "response-healing"}],
                    },
                    temperature=0.0,
                )

                # Non-"stop" finish_reason (length/filter) yields truncated content; fail fast so retries log the cause.
                finish_reason = response.choices[0].finish_reason
                if finish_reason != "stop":
                    raise ValueError(
                        f"completion did not finish normally: "
                        f"{finish_reason!r}"
                    )

                content = response.choices[0].message.content
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("model returned empty content")

                # validate_result enforces exact keys, integer levels 0..3, and a complete debug block.
                result = validate_result(json.loads(content))

                # Commit state only after full validation so a failed attempt leaves the prior annotation intact.
                self.levels = {
                    category: result[category]
                    for category in CATEGORIES
                }
                self.debug = result["debug"]
                self.needs_review = result["needs_review"]

                return

            except (
                json.JSONDecodeError,
                ValueError,
                OpenAIError,
            ) as e:
                # Log the raw model content so schema and truncation failures are diagnosable.
                response_preview = (
                    repr(content[:500]) if content else "<empty>"
                )
                print(
                    f"Pass 1 error "
                    f"(attempt {attempt}/{max_retries}): {e}; "
                    f"content={response_preview}"
                )

                if attempt < max_retries:
                    # Exponential backoff (1s, 2s, 4s, ...) capped at 30s.
                    time.sleep(min(2 ** (attempt - 1), 30))
                    continue

                raise RuntimeError(
                    f"Pass 1 failed after {max_retries} attempts"
                ) from e

    def to_dict(self):
        return {
            **self.levels,
            "debug": self.debug,
            "needs_review": self.needs_review,
        }


# Smoke example
def main():
    # Single hard-coded comment used to exercise the prompt end to end.
    text = (
        "Mấy con cá đàn áp dân, từ dân mà ra, "
        "đc chính phủ trả tiền và trao quyền lực "
        "để quay lại đàn áp dân"
    )

    annotation = TargetLevelSchema()
    annotation.llm_call(text)

    # Pretty-print so the levels and debug evidence can be inspected.
    print(
        json.dumps(
            annotation.to_dict(),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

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
from vihsd_few_shot import PAPER_EXAMPLES, PASS2_EXAMPLES


# Read OPENROUTER_API_KEY from .env; a missing/invalid key fails on the first request.
load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ.get("OPENROUTER_API_KEY"),
)

# Pass 2 model; a separate model from pass 1 is deliberate: independent opinions.
MODEL = "deepseek/deepseek-v4-flash-0731"


# <<EXAMPLES>> slot filled from the shared sets; framed as independent so pass 1 cannot bias it.
_PROMPT_TEMPLATE = """
Bạn là người chú giải TARGET ĐỘC LẬP cho bình luận mạng xã hội
tiếng Việt, theo định dạng bộ dữ liệu ViTHSD.

Đây là một lần chú giải độc lập. Bạn không biết kết quả của bất kỳ
mô hình nào khác và không cần đoán kết quả trước đó.

Nhiệm vụ: chấm mức độ cho 5 target:
individuals, groups, religion_creed, race_ethnicity, politics.

==================================================
THANG MỨC
==================================================

0 - NORMAL:
   Bình luận không liên quan tới target của mục này.

1 - CLEAN:
   Có liên quan hoặc nhắc tới target, không có từ ngữ xúc phạm
   hay thù địch, không có ý xúc phạm target.

2 - OFFENSIVE:
   Có liên quan tới target, có từ ngữ xúc phạm/thù địch,
   nhưng không nhằm xúc phạm target.

3 - HATE:
   Có liên quan tới target và có ý xúc phạm target,
   kể cả ẩn dụ/mỉa mai không có từ tục.

==================================================
PHƯƠNG PHÁP: 2 BƯỚC CHO MỖI TARGET
==================================================

Bước 1 - LIÊN QUAN?
   Bình luận có nhắc tới hoặc ngụ ý target của mục này không?
   Không → 0. Có → sang bước 2.

Bước 2 - MỨC ĐỘ?
   a) Có từ ngữ xúc phạm/thù địch không?
      Không → 1.
   b) Nếu có, nội dung có NHẰM xúc phạm chính target không?
      Không → 2.
      Có → 3.
   Mức 3 có thể không có từ tục nhưng vẫn nhằm xúc phạm
   (ẩn dụ, so sánh với con vật, miệt thị ngoại hình, giống loài...).

==================================================
KIỂM TRA ĐỐI KHÁNG
==================================================

Trước khi chốt, tự kiểm tra các bẫy sau:
- 0 hay 1: câu cảm thán, câu chúc, câu hỏi mua bán, câu nói về
  đồ vật/sự việc vô tri → 0. Có nhắc tới người/nhóm cụ thể dù trung
  tính → 1. Khi phân vân giữa 0 và 1 mà target được nhắc rõ, chọn 1.
- 1 hay 2: có từ tục nhưng chỉ là chửi thề/bức xúc chung, không
  nhắm vào target → 2 (không phải 1).
- 2 hay 3: mỉa mai, so sánh con vật, quy kết cả lớp người,
  đe dọa → 3. Target được nêu tên và bị miệt thị trực tiếp bằng từ
  ngữ nặng (ngu, chó, đĩ, cút, chết, óc chó, giống loài...) → 3.
- Bình luận thể hiện thù địch/miệt thị/phẫn nộ rõ rệt mà không nêu
  target cụ thể: mặc định individuals = 2, groups = 2. Chỉ để 0 khi
  bình luận chỉ là cảm thán trung tính/tích cực, câu chúc, câu hỏi
  mua bán, hoặc nói về đồ vật/sự việc vô tri.
- Người được gọi (addressee) hoặc người thực hiện hành động chỉ được
  tính khi nội dung nhận xét/đánh giá/miêu tả về chính họ.
- Nhiều cách gọi cùng một target chỉ là một target.
- Nếu bình luận chỉ nói về tình huống, sự việc, không hướng tới
  người/nhóm nào và không có thù địch rõ → 0 cho mọi mục.

==================================================
5 TARGET
==================================================

individuals:
   Một cá nhân cụ thể: tên riêng, username, biệt danh, hoặc đại từ
   chỉ một người xác định.

groups:
   Một nhóm, tập thể, cộng đồng, tổ chức, hoặc một lớp người.

religion_creed:
   Tôn giáo, tín ngưỡng, hoặc người theo tôn giáo/tín ngưỡng.

race_ethnicity:
   Chủng tộc, sắc tộc, vùng miền, quốc tịch, dân tộc.

politics:
   Chính trị: chính quyền, cơ quan nhà nước, lãnh đạo, đảng phái,
   chính sách, người làm chính trị.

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
        PAPER_EXAMPLES + PASS2_EXAMPLES, 1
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
                    f"Pass 2 error "
                    f"(attempt {attempt}/{max_retries}): {e}; "
                    f"content={response_preview}"
                )

                if attempt < max_retries:
                    # Exponential backoff (1s, 2s, 4s, ...) capped at 30s.
                    time.sleep(min(2 ** (attempt - 1), 30))
                    continue

                raise RuntimeError(
                    f"Pass 2 failed after {max_retries} attempts"
                ) from e

    def to_dict(self):
        return {
            **self.levels,
            "debug": self.debug,
            "needs_review": self.needs_review,
        }


# Smoke example
def main():
    # Hard-coded comment with inflammatory language and implicit targets for eyeballing pass 2.
    text = (
        "mai tao xin đi làm dân quân xong t đi tìm ra mày "
        "giết mày ad ạ đồ phản động :v "
        "dlv dạo này hoạt động ghê lm"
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

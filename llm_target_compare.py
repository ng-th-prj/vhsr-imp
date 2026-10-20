import json
import os
import time

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

from vihsd_common import (
    CATEGORIES,
    TARGET_SCHEMA,
    clean_annotation,
    validate_result,
)


# Read OPENROUTER_API_KEY from .env; a missing/invalid key fails on the first request.
load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ.get("OPENROUTER_API_KEY"),
)

# Judge model: sees both annotations but must justify its choice from the source text.
MODEL = "openai/gpt-4.1-mini"


# On disagreement the judge re-reads, no majority vote; higher only if both defensible (missed hate costs more).
SYSTEM_PROMPT = """
Bạn là GIÁM KHẢO CUỐI CÙNG cho bài toán chấm mức độ TARGET
trong bình luận mạng xã hội tiếng Việt, theo định dạng ViTHSD.

Đầu vào là JSON gồm: text, annotation_1, annotation_2.
Hai annotation là hai đề xuất độc lập, không phải đáp án.
Văn bản gốc là nguồn duy nhất để phán quyết.
Không bỏ phiếu theo đa số máy móc.

Nhiệm vụ: chấm mức 0-3 cho 5 target:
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
CÁCH XỬ LÝ HAI ANNOTATION
==================================================

Với TỪNG target:

1. Nếu annotation_1 và annotation_2 cùng mức:
   giữ nguyên, TRỪ KHI mức đó vi phạm rõ ràng thang mức,
   ví dụ:
   - mức > 0 nhưng không hề nhắc tới hay ngụ ý target nào;
   - mức 1 nhưng câu chửi trực tiếp target;
   - mức 3 nhưng câu chỉ là chửi thề chung.

2. Nếu hai annotation khác mức:
   tự đọc văn bản, áp dụng thang mức, dùng debug của cả hai bên
   làm bằng chứng, chọn mức đúng hơn.
   Không ưu tiên annotation_1 hay annotation_2.
   Nếu cả hai mức đều có cơ sở và văn bản không đủ để chọn, hãy chọn
   mức cao hơn: bỏ sót target/thù địch tốn kém hơn gán nhầm.
   Nếu mức cao chỉ dựa vào suy diễn không có trong văn bản, chọn mức
   thấp hơn.

3. Nếu cả hai đều sai: sửa lại theo văn bản.

debug của kết quả cuối: lấy từ bên được chọn.
Nếu cả hai sai, tự viết ngắn gọn.

Không sử dụng needs_review của hai annotation làm bằng chứng.

==================================================
QUY TẮC CHẤM
==================================================

- Mỗi target chấm độc lập.
- Không nhắc tới và không ngụ ý → 0.
- Có nhắc tới người/nhóm cụ thể dù trung tính → ít nhất 1.
- Bình luận thể hiện thù địch/miệt thị rõ rệt mà không nêu target:
  individuals = 2, groups = 2 (quy ước ViTHSD), trừ cảm thán trung
  tính/tích cực, câu chúc, câu hỏi mua bán, chuyện đồ vật.
- Chửi thề chung không nhắm vào target: 2 nếu mục có liên quan,
  0 nếu không liên quan.
- Có ý xúc phạm target, kể cả ẩn dụ hoặc so sánh con vật → 3.
- Người được gọi hoặc người thực hiện hành động chỉ được tính khi
  nội dung nhận xét/đánh giá/miêu tả về chính họ.

==================================================
NEEDS_REVIEW
==================================================

needs_review = true CHỈ khi không thể xác định target involvement
từ văn bản (đại từ không rõ antecedent, không rõ tên là người hay
nhóm, phải cần bình luận trước).

needs_review = false khi đã chấm được các mức một cách chắc chắn,
kể cả khi sentiment/severity còn tranh cãi.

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


# Structured response holder and judge call
class FinalJudgeSchema:
    # Defaults are a neutral verdict (all levels 0) so a partial instance still serializes validly.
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

    def llm_call(
        self,
        text,
        annotation_1,
        annotation_2,
        max_retries=5,
    ):
        # clean_annotation normalizes levels/keys so malformed upstream data cannot leak fields into the prompt.
        payload = {
            "text": text,
            "annotation_1": clean_annotation(annotation_1),
            "annotation_2": clean_annotation(annotation_2),
        }

        # Retry transient errors, bad JSON, and schema violations; exhaustion re-raises as RuntimeError.
        for attempt in range(1, max_retries + 1):
            content = None
            try:
                # temp=0; JSON envelope splits text from annotations; strict schema + require_parameters enforce TARGET_SCHEMA.
                response = client.chat.completions.create(
                    model=MODEL,
                    messages=[
                        {
                            "role": "system",
                            "content": SYSTEM_PROMPT,
                        },
                        {
                            "role": "user",
                            "content": json.dumps(
                                payload,
                                ensure_ascii=False,
                            ),
                        },
                    ],
                    response_format={
                        "type": "json_schema",
                        "json_schema": {
                            "name": "vihsd_target_levels_final",
                            "strict": True,
                            "schema": TARGET_SCHEMA,
                        },
                    },
                    max_tokens=900,
                    extra_body={
                        "provider": {"require_parameters": True},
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

                # Commit state only after full validation so a failed attempt leaves the prior verdict intact.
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
                # Log the raw judge content so schema and truncation failures are diagnosable.
                response_preview = (
                    repr(content[:500]) if content else "<empty>"
                )
                print(
                    f"Judge error "
                    f"(attempt {attempt}/{max_retries}): {e}; "
                    f"content={response_preview}"
                )

                if attempt < max_retries:
                    # Exponential backoff (1s, 2s, 4s, ...) capped at 30s.
                    time.sleep(min(2 ** (attempt - 1), 30))
                    continue

                raise RuntimeError(
                    f"Final judge failed after "
                    f"{max_retries} attempts"
                ) from e

    def to_dict(self):
        return {
            **self.levels,
            "debug": self.debug,
            "needs_review": self.needs_review,
        }


# Smoke example
def main():
    text = (
        "Mấy con cá đàn áp dân, từ dân mà ra, "
        "đc chính phủ trả tiền và trao quyền lực "
        "để quay lại đàn áp dân"
    )

    # Conflicting stand-ins: pass 1 and pass 2 flip groups/politics; judge must resolve each target from the text.
    annotation_1 = {
        "individuals": 0,
        "groups": 1,
        "religion_creed": 0,
        "race_ethnicity": 0,
        "politics": 3,
        "debug": {
            category: {"targets": [], "reason": ""}
            for category in CATEGORIES
        },
        "needs_review": False,
    }

    annotation_2 = {
        "individuals": 0,
        "groups": 3,
        "religion_creed": 0,
        "race_ethnicity": 0,
        "politics": 2,
        "debug": {
            category: {"targets": [], "reason": ""}
            for category in CATEGORIES
        },
        "needs_review": False,
    }

    judge = FinalJudgeSchema()
    judge.llm_call(
        text=text,
        annotation_1=annotation_1,
        annotation_2=annotation_2,
    )

    # Pretty-print so the final levels and debug rationale can be inspected.
    print(
        json.dumps(
            judge.to_dict(),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

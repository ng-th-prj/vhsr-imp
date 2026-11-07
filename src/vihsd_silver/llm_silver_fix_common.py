"""Shared definitions for the ViHSD silver relabeling pipeline.

This pipeline is independent of the original `llm_target_fix_*` modules. It
uses one model for both annotation passes and the judge with these scoring
conventions:

- levels are severity 0-3, never counts of targets;
- unnamed hostility is not automatically individuals=2/groups=2;
- politics requires a political target, not any government-related statement;
- race/ethnicity includes region/nationality when people are targeted.
"""

import json
import os
import time

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

from vihsd_common import CATEGORIES, TARGET_SCHEMA, validate_result
from vihsd_few_shot import PAPER_EXAMPLES

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ.get("OPENROUTER_API_KEY"),
)

# One model for both passes and the judge, so disagreement reflects prompt/method, not the model.
MODEL = "deepseek/deepseek-v4.1-flash-1017"


# Example filtering: the excluded paper example scores 2/2 for targetless profanity; order kept.
_EXCLUDED_EXAMPLE_CONTENT = "Loạn hết cmn rồi . Hazz ."
PAPER_EXAMPLES_CURATED = [
    example
    for example in PAPER_EXAMPLES
    if example["content"] != _EXCLUDED_EXAMPLE_CONTENT
]


# Shared prompt fragments: both passes and the judge splice these unchanged, keeping one rubric.
LEVELS_TEXT = """
0 - NORMAL:
   Bình luận không liên quan tới target của mục này.

1 - CLEAN:
   Có liên quan hoặc nhắc tới target, không có từ ngữ xúc phạm/thù địch,
   không có ý xúc phạm target.

2 - OFFENSIVE:
   Có liên quan tới target, có từ ngữ xúc phạm/thù địch, nhưng nội dung
   không nhằm xúc phạm target.

3 - HATE:
   Có liên quan tới target và có ý xúc phạm target, kể cả ẩn dụ/mỉa mai
   không có từ tục.

QUAN TRỌNG: mỗi giá trị 0-3 là MỨC ĐỘ XÚC PHẠM của target đó, KHÔNG phải
số lượng người/nhóm được nhắc tới. Hai người được nhắc tới trung tính vẫn là
mức 1; một người bị xúc phạm nặng vẫn là mức 3.
"""

# Per-column referents, including region/nationality expressions aimed at people of a place.
TARGETS_TEXT = """
individuals:
   Một cá nhân cụ thể: tên riêng, username, biệt danh, hoặc đại từ có
   antecedent rõ ràng trong bình luận (mày, nó, thằng này, con này...).

groups:
   Một nhóm, tập thể, cộng đồng, tổ chức, hoặc một lớp người
   (ví dụ: bọn trẻ trâu, công an, dân đen, người bán hàng giả...).

religion_creed:
   Tôn giáo, tín ngưỡng, hoặc người theo tôn giáo/tín ngưỡng.

race_ethnicity:
   Chủng tộc, sắc tộc, vùng miền, quốc tịch, dân tộc. Bao gồm cả bản sắc
   vùng miền/quốc gia khi lời xúc phạm nhắm vào người dân hoặc nhóm người
   của vùng/quốc gia đó (ví dụ: "Tàu", "miền Bắc", "dân Việt").

politics:
   Chính trị: chính quyền, cơ quan nhà nước, lãnh đạo, đảng phái, chính sách,
   người làm chính trị. Chỉ chấm mục này khi các đối tượng đó là target của
   nhận xét, không chỉ vì bình luận nói về tình hình đất nước.
"""

# Severity per target: no automatic individuals/groups=2; politics needs a political target.
SCORING_RULES = """
1. Mỗi target được chấm độc lập. Cùng một bình luận có thể có
   individuals = 1 nhưng politics = 3.
2. Giá trị 0-3 là mức độ xúc phạm, KHÔNG phải số lượng target.
3. Không nhắc tới và không ngụ ý target: chấm 0. Nhắc tới trung tính hoặc
   tích cực: chấm 1. Khi phân vân giữa 0 và 1 mà target được nhắc rõ: chọn 1.
4. KHÔNG tự động gán individuals = 2 và groups = 2 cho mọi câu chửi thề.
   Chỉ chấm individuals/groups khi văn bản nêu tên, dùng đại từ có antecedent
   rõ ràng, hoặc bình luận là phản hồi trực tiếp nhắm vào người/nhóm đang được
   nói tới. Nếu chỉ là chửi thề chung và không xác định được target:
   individuals = 0 và groups = 0. Nếu không đủ thông tin để xác định target,
   đặt needs_review = true thay vì đoán.
5. Khi target đã xác định và có từ ngữ xúc phạm nhưng nội dung không nhằm
   xúc phạm target: chấm 2. Nếu nhằm xúc phạm target, kể cả ẩn dụ/mỉa mai:
   chấm 3.
6. Nếu target được nêu tên và bị miệt thị trực tiếp bằng từ ngữ nặng
   (ngu, chó, đĩ, cút, chết, óc chó, giống loài...): chấm 3.
7. politics chỉ > 0 khi target là chủ thể chính trị. Không gán politics chỉ
   vì câu nói về tình hình đất nước, thời sự, hoặc có từ "nhà nước". Nhắc tới
   chủ thể chính trị một cách trung tính: chấm 1.
8. race_ethnicity bao gồm vùng miền, quốc tịch, dân tộc và bản sắc quốc gia
   khi lời xúc phạm nhắm vào người dân/nhóm người đó. Nhắc tới trung tính:
   chấm 1.
9. Người được gọi hoặc người thực hiện hành động chỉ được tính khi nội dung
   nhận xét/đánh giá/miêu tả về chính họ.
10. Nhiều cách gọi cùng một target chỉ là một target.
"""

# Output contract for both passes and the judge: five scores, per-target evidence, needs_review.
OUTPUT_TEXT = """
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


# Example formatting
def format_examples(examples):
    # One numbered block per example; json.dumps keeps quotes in text/gold output from breaking layout.
    blocks = []
    for index, example in enumerate(examples, 1):
        blocks.append(
            f"VÍ DỤ {index}\n"
            f"Bình luận: "
            f"{json.dumps(example['content'], ensure_ascii=False)}\n"
            f"Kết quả:\n"
            f"{json.dumps(example['output'], ensure_ascii=False)}"
        )

    return "\n\n".join(blocks)


# Request/retry helper
def request_json(
    system_prompt,
    user_content,
    schema_name,
    label,
    max_retries=5,
):
    """Call the configured model and return a validated target annotation."""
    # Fail fast on empty input rather than spending a network call.
    if not isinstance(user_content, str) or not user_content.strip():
        raise ValueError("text must be a non-empty string")

    # Provider error, truncation, malformed JSON, or schema violation: consume a try and back off.
    for attempt in range(1, max_retries + 1):
        content = None
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                # Schema-constrained decoding pins the five target names and the debug shape.
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema_name,
                        "strict": True,
                        "schema": TARGET_SCHEMA,
                    },
                },
                # Five per-target debug records need headroom; truncated finishes are retried below.
                max_tokens=1200,
                extra_body={
                    "provider": {"require_parameters": True},
                    # Reasoning off saves latency/tokens; rubric adherence comes from rules and examples.
                    "reasoning": {"enabled": False},
                    "plugins": [{"id": "response-healing"}],
                },
                temperature=0.0,
            )

            # Any non-"stop" finish may be truncated/filtered; parsed JSON could be untrustworthy, so retry.
            finish_reason = response.choices[0].finish_reason
            if finish_reason != "stop":
                raise ValueError(
                    f"completion did not finish normally: {finish_reason!r}"
                )

            content = response.choices[0].message.content
            if not isinstance(content, str) or not content.strip():
                raise ValueError("model returned empty content")

            # validate_result enforces the category set and the 0-3 range.
            return validate_result(json.loads(content))

        except (json.JSONDecodeError, ValueError, OpenAIError) as error:
            # Preview the offending payload: main clue when retries keep failing.
            preview = repr(content[:500]) if content else "<empty>"
            print(
                f"{label} error (attempt {attempt}/{max_retries}): "
                f"{error}; content={preview}"
            )
            if attempt < max_retries:
                # Backoff 1, 2, 4, ... s, capped so a long outage does not stall the worker for minutes.
                time.sleep(min(2 ** (attempt - 1), 30))
                continue
            raise RuntimeError(
                f"{label} failed after {max_retries} attempts"
            ) from error


# Shared result container: passes subclass it; the judge mirrors it, as its input is two annotations.
class BaseTargetLevelSchema:
    # Subclasses override prompt/label; the schema name is shared since both passes emit the same shape.
    SYSTEM_PROMPT = ""
    LABEL = "Annotation"
    SCHEMA_NAME = "vihsd_target_levels"

    def __init__(self, levels=None, debug=None, needs_review=False):
        # Missing levels default to 0 ("target not present") per category.
        self.levels = levels or {category: 0 for category in CATEGORIES}
        # Debug mirrors the levels: one empty evidence record per target.
        self.debug = debug or {
            category: {"targets": [], "reason": ""}
            for category in CATEGORIES
        }
        self.needs_review = needs_review

    def llm_call(self, text, max_retries=5):
        # request_json owns retries/validation; map its flat result onto the ordered category set.
        result = request_json(
            self.SYSTEM_PROMPT,
            text,
            self.SCHEMA_NAME,
            self.LABEL,
            max_retries=max_retries,
        )

        # request_json either returns a validated dict or raises.
        assert result is not None
        self.levels = {category: result[category] for category in CATEGORIES}
        self.debug = result["debug"]
        self.needs_review = result["needs_review"]

    def to_dict(self):
        # Flattened form written to CSV: five scores plus diagnostics.
        return {
            **self.levels,
            "debug": self.debug,
            "needs_review": self.needs_review,
        }

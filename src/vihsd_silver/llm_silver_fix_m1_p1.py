"""Silver relabeling, pass 1.

Uses the shared scoring rules (severity is not a count; no automatic
individuals=2/groups=2 for generic profanity; stricter politics and broader
race/ethnicity targets). Independent of `llm_target_fix_m1_p1`.
"""

from llm_silver_fix_common import (
    SCORING_RULES,
    LEVELS_TEXT,
    OUTPUT_TEXT,
    PAPER_EXAMPLES_CURATED,
    TARGETS_TEXT,
    BaseTargetLevelSchema,
    format_examples,
)
from vihsd_few_shot import PASS1_EXAMPLES

# Pass 1 prompt: shared fragments fill the <<...>> markers; only method/debug prose is local.
_PROMPT_TEMPLATE = """
Bạn là người chú giải TARGET cho bình luận mạng xã hội tiếng Việt
theo định dạng bộ dữ liệu ViTHSD.

Với mỗi bình luận, bạn chấm mức độ cho 5 target:
individuals, groups, religion_creed, race_ethnicity, politics.

==================================================
THANG MỨC (áp dụng riêng cho từng target)
==================================================
<<LEVELS>>

==================================================
5 TARGET
==================================================
<<TARGETS>>

==================================================
QUY TẮC CHẤM
==================================================
<<RULES>>

==================================================
DEBUG
==================================================

Với mỗi target, ghi thêm:
- targets: danh sách tên/cách gọi target của mục đó.
- reason: lý do ngắn (tối đa 20 từ) cho mức đã chọn.

Mục nào chấm 0 thì targets = [] và reason ngắn gọn.

==================================================
NEEDS_REVIEW
==================================================

needs_review = true CHỈ khi không thể xác định target involvement từ văn bản:
đại từ không có antecedent, không rõ tên là cá nhân hay nhóm, hoặc cần bình
luận trước mới biết đang nói về ai. Khi chỉ có chửi thề chung mà không xác
định được target, hãy chấm 0 cho individuals/groups và đặt needs_review = true
nếu văn bản thực sự mơ hồ.

needs_review = false nếu đã chấm được các mức một cách chắc chắn.

==================================================
VÍ DỤ
==================================================

<<EXAMPLES>>

==================================================
OUTPUT
==================================================
<<OUTPUT>>
"""


# Fill once: curated paper examples (minus the conflicting one) first, then PASS1 examples.
SYSTEM_PROMPT = (
    _PROMPT_TEMPLATE.replace("<<LEVELS>>", LEVELS_TEXT.strip())
    .replace("<<TARGETS>>", TARGETS_TEXT.strip())
    .replace("<<RULES>>", SCORING_RULES.strip())
    .replace(
        "<<EXAMPLES>>",
        format_examples(PAPER_EXAMPLES_CURATED + PASS1_EXAMPLES),
    )
    .replace("<<OUTPUT>>", OUTPUT_TEXT.strip())
)


# Bind shared retry/result machinery to this pass; drivers import the class as TargetLevelSchema.
class TargetLevelSchema(BaseTargetLevelSchema):
    SYSTEM_PROMPT = SYSTEM_PROMPT
    LABEL = "Silver fix pass 1"
    SCHEMA_NAME = "vihsd_target_levels"

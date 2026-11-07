"""Silver relabeling, pass 2 (independent).

Uses the same scoring conventions as pass 1 but a different method: two-step
presence/severity reasoning plus adversarial checks. Independent of
`llm_target_fix_m2_p2`.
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
from vihsd_few_shot import PASS2_EXAMPLES

# Pass 2 prompt: same shared fragments, different method (presence/severity + adversarial checks).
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
<<LEVELS>>

==================================================
PHƯƠNG PHÁP: 2 BƯỚC CHO MỖI TARGET
==================================================

Bước 1 - LIÊN QUAN?
   Bình luận có nhắc tới hoặc ngụ ý target của mục này không?
   Không -> 0. Có -> sang bước 2.

Bước 2 - MỨC ĐỘ?
   a) Có từ ngữ xúc phạm/thù địch không?
      Không -> 1.
   b) Nếu có, nội dung có NHẰM xúc phạm chính target không?
      Không -> 2.
      Có -> 3.
   Mức 3 có thể không có từ tục nhưng vẫn nhằm xúc phạm target
   (ẩn dụ, so sánh với con vật, miệt thị ngoại hình, giống loài...).

==================================================
KIỂM TRA ĐỐI KHÁNG
==================================================

Trước khi chốt, tự kiểm tra các bẫy sau:
- 0 hay 1: câu cảm thán, câu chúc, câu hỏi mua bán, câu nói về đồ vật/sự việc
  vô tri -> 0. Có nhắc tới người/nhóm cụ thể dù trung tính -> 1.
- 1 hay 2: có từ tục nhưng target đã xác định và nội dung không nhằm vào
  target -> 2.
- 2 hay 3: mỉa mai, so sánh con vật, quy kết cả lớp người, đe dọa -> 3.
  Target được nêu tên và bị miệt thị trực tiếp bằng từ ngữ nặng -> 3.
- KHÔNG tự gán individuals = 2, groups = 2 cho câu chửi thề chung. Nếu không
  xác định được người/nhóm bị nhắm tới, chấm 0 và đặt needs_review = true nếu
  văn bản thực sự mơ hồ.
- politics: chỉ > 0 khi target là chủ thể chính trị; không gán chỉ vì câu nói
  về tình hình đất nước hoặc có từ "nhà nước".
- race_ethnicity: bao gồm vùng miền, quốc tịch, dân tộc khi lời xúc phạm nhắm
  vào người dân/nhóm người đó.
- Người được gọi hoặc người thực hiện hành động chỉ được tính khi nội dung
  nhận xét/đánh giá/miêu tả về chính họ.
- Nhiều cách gọi cùng một target chỉ là một target.
- Nếu bình luận chỉ nói về tình huống, sự việc, không hướng tới người/nhóm nào
  và không có thù địch rõ -> 0 cho mọi mục.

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

needs_review = true CHỈ khi không thể xác định target involvement từ văn bản
(đại từ không rõ antecedent, không rõ tên là người hay nhóm, phải cần bình
luận trước). Không dùng needs_review để thay cho việc chấm mức.

==================================================
VÍ DỤ
==================================================

<<EXAMPLES>>

==================================================
OUTPUT
==================================================
<<OUTPUT>>
"""


# Fill once: curated paper examples (minus the conflicting one) first, then PASS2 examples.
SYSTEM_PROMPT = (
    _PROMPT_TEMPLATE.replace("<<LEVELS>>", LEVELS_TEXT.strip())
    .replace("<<TARGETS>>", TARGETS_TEXT.strip())
    .replace("<<RULES>>", SCORING_RULES.strip())
    .replace(
        "<<EXAMPLES>>",
        format_examples(PAPER_EXAMPLES_CURATED + PASS2_EXAMPLES),
    )
    .replace("<<OUTPUT>>", OUTPUT_TEXT.strip())
)


# Bind this pass's prompt to the shared container; the driver imports the class by its fixed name.
class TargetLevelSchema(BaseTargetLevelSchema):
    SYSTEM_PROMPT = SYSTEM_PROMPT
    LABEL = "Silver fix pass 2"
    SCHEMA_NAME = "vihsd_target_levels"

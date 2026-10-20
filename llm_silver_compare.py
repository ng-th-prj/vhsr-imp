"""Final judge for the silver relabeling pipeline.

Receives the text and both annotations, then decides per target. Independent
of `llm_target_compare`; uses the same scoring conventions and the same model
as both annotation passes.
"""

import json

from llm_silver_fix_common import (
    SCORING_RULES,
    LEVELS_TEXT,
    OUTPUT_TEXT,
    TARGETS_TEXT,
    request_json,
)
from vihsd_common import CATEGORIES, clean_annotation

# Judge prompt: the annotations are proposals, not ground truth; the prose governs agreement/conflict.
SYSTEM_PROMPT = f"""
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
{LEVELS_TEXT.strip()}

==================================================
CÁCH XỬ LÝ HAI ANNOTATION
==================================================

Với TỪNG target:

1. Nếu annotation_1 và annotation_2 cùng mức:
   giữ nguyên, TRỪ KHI mức đó vi phạm rõ ràng thang mức, ví dụ:
   - mức > 0 nhưng không hề nhắc tới hay ngụ ý target nào;
   - mức 1 nhưng câu chửi trực tiếp target;
   - mức 3 nhưng câu chỉ là chửi thề chung.

2. Nếu hai annotation khác mức:
   tự đọc văn bản, áp dụng thang mức, dùng debug của cả hai bên
   làm bằng chứng, chọn mức đúng hơn.
   Không ưu tiên annotation_1 hay annotation_2.
   Nếu cả hai mức đều có cơ sở và văn bản không đủ để chọn, chọn mức cao hơn
   CHỈ KHI văn bản có bằng chứng cho mức cao. Nếu mức cao chỉ dựa vào suy diễn
   không có trong văn bản, chọn mức thấp hơn.

3. Nếu cả hai đều sai: sửa lại theo văn bản.

debug của kết quả cuối: lấy từ bên được chọn.
Nếu cả hai sai, tự viết ngắn gọn.

Không sử dụng needs_review của hai annotation làm bằng chứng.

==================================================
QUY TẮC CHẤM
==================================================
{SCORING_RULES.strip()}

==================================================
5 TARGET
==================================================
{TARGETS_TEXT.strip()}

==================================================
NEEDS_REVIEW
==================================================

needs_review = true CHỈ khi không thể xác định target involvement từ văn bản
(đại từ không rõ antecedent, không rõ tên là người hay nhóm, phải cần bình
luận trước).

needs_review = false khi đã chấm được các mức một cách chắc chắn, kể cả khi
sentiment/severity còn tranh cãi.

==================================================
OUTPUT
==================================================
{OUTPUT_TEXT.strip()}
"""


# Final adjudicator: mirrors the pass surface but never inherits; its input is text plus two annotations.
class FinalJudgeSchema:
    def __init__(self, levels=None, debug=None, needs_review=False):
        # Same defaults as the passes so an unjudged row reads as all-zero.
        self.levels = levels or {category: 0 for category in CATEGORIES}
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
        # clean_annotation zero-fills missing categories and drops metadata, so both proposals match.
        payload = {
            "text": text,
            "annotation_1": clean_annotation(annotation_1),
            "annotation_2": clean_annotation(annotation_2),
        }

        result = request_json(
            SYSTEM_PROMPT,
            json.dumps(payload, ensure_ascii=False),
            # Distinct schema name: same shape as the passes, but judge calls stay identifiable in logs.
            "vihsd_target_levels_final",
            "Silver fix judge",
            max_retries=max_retries,
        )

        assert result is not None
        self.levels = {category: result[category] for category in CATEGORIES}
        self.debug = result["debug"]
        self.needs_review = result["needs_review"]

    def to_dict(self):
        # Same flattened contract the adjudication driver writes.
        return {
            **self.levels,
            "debug": self.debug,
            "needs_review": self.needs_review,
        }

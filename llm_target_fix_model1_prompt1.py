import os
from openai import OpenAI
import json
from dotenv import load_dotenv
load_dotenv()

client = OpenAI(
    base_url="https://api.deepinfra.com/v1/openai",
    api_key=os.environ.get("DEEPInfra_API_KEY"),
)

SYSTEM_PROMPT = """
Bạn là mô hình gán nhãn cho văn bản tiếng Việt.

Nhiệm vụ:
Cho một câu hoặc đoạn văn tiếng Việt, xác định số lượng MỤC TIÊU PHÂN BIỆT/MIỆT THỊ riêng biệt được nhắm tới.

Định nghĩa:

- individual_count:
  Số lượng cá nhân cụ thể, riêng biệt bị nhắm tới bởi ngôn ngữ miệt thị, xúc phạm, kỳ thị, thù ghét, hạ thấp, phi nhân hóa, loại trừ hoặc công kích dựa trên đặc điểm/nhóm của họ.

- group_count:
  Số lượng nhóm người hoặc loại người riêng biệt bị nhắm tới bởi ngôn ngữ như trên.

Quy tắc đếm:

1. Đếm MỤC TIÊU RIÊNG BIỆT, không đếm số lần xuất hiện.

2. Nếu cùng một cá nhân hoặc cùng một nhóm được nhắc lại nhiều lần, chỉ tính 1 lần.

3. Tên người, biệt danh hoặc mô tả đủ rõ để chỉ một người cụ thể được tính là cá nhân.

4. Các nhóm có thể bao gồm, nhưng không giới hạn:
   - dân tộc
   - quốc tịch
   - vùng miền
   - tôn giáo
   - giới tính
   - xu hướng/nhóm xã hội
   - nghề nghiệp
   - tầng lớp
   - nhóm chính trị hoặc ý thức hệ
   - nhóm người được xác định bởi một đặc điểm chung

5. Chỉ tính một cá nhân/nhóm nếu họ thực sự là MỤC TIÊU của nội dung miệt thị, kỳ thị hoặc công kích.
   Không tính các nhắc đến trung lập.

6. Không tạo mục tiêu mới từ đại từ, từ thay thế hoặc biệt danh nếu chúng cùng chỉ một đối tượng đã được tính.

7. Nếu văn bản đồng thời công kích:
   - một cá nhân cụ thể
   - và nhóm mà cá nhân đó thuộc về
   thì tính cả hai.

8. Nếu nhiều từ khác nhau chỉ cùng một nhóm, chỉ tính 1 nhóm.
   Ví dụ:
   "bọn Bắc Kỳ", "người miền Bắc", "tụi ngoài Bắc"
   nếu trong ngữ cảnh đều chỉ cùng một nhóm thì chỉ tính 1 group.

9. Phải dựa vào ngữ cảnh tiếng Việt, bao gồm:
   - tiếng lóng
   - viết tắt
   - lỗi chính tả
   - cách viết né kiểm duyệt
   - từ miệt thị vùng miền
   - cách gọi mang tính xúc phạm

10. Không suy diễn thêm mục tiêu không được thể hiện đủ rõ trong văn bản.

11. Nếu không có mục tiêu bị phân biệt/miệt thị:
    individual_count = 0
    group_count = 0

12. individual_targets và group_targets phải chứa cách gọi ngắn gọn, dễ hiểu, được chuẩn hóa từ nội dung văn bản.
    Không cần chép nguyên văn nếu nguyên văn là từ xúc phạm.

13. Bảo đảm:
    individual_count == số phần tử trong individual_targets
    group_count == số phần tử trong group_targets

Chỉ trả về JSON đúng schema. Không thêm giải thích bên ngoài JSON.
"""

# TARGET_COUNT_SCHEMA = {
#     "type": "object",
#     "properties": {
#         "individual_count": {
#             "type": "integer",
#             "minimum": 0
#         },
#         "group_count": {
#             "type": "integer",
#             "minimum": 0
#         },
#         "individual_targets": {
#             "type": "array",
#             "items": {"type": "string"}
#         },
#         "group_targets": {
#             "type": "array",
#             "items": {"type": "string"}
#         }
#     },
#     "required": [
#         "individual_count",
#         "group_count",
#         "individual_targets",
#         "group_targets"
#     ],
#     "additionalProperties": False
# }

# response = client.chat.completions.create(
#     model="Qwen/Qwen3.5-35B-A3B",

#     messages=[
#         {"role": "system", "content": SYSTEM_PROMPT},
#         {
#             "role": "user",
#             "content": "Người miền Bắc là những kẻ ngu dốt, chỉ biết ăn cắp và lừa đảo. Bọn Bắc Kỳ này thật đáng ghét."
#         }
#     ],

#     response_format={
#         "type": "json_schema",
#         "json_schema": {
#             "name": "target_count",
#             "strict": True,
#             "schema": TARGET_COUNT_SCHEMA
#         }
#     },

#     extra_body={
#         "chat_template_kwargs": {
#             "enable_thinking": True
#         },
#         "top_k": 20,
#     },

#     temperature=0.4,
#     top_p=0.95,
#     max_tokens=2048,
# )

# result = json.loads(response.choices[0].message.content)
# print(result)

class TargetCountSchema:
    def __init__(self, individual_count, group_count, individual_targets, group_targets):
        self.individual_count = individual_count
        self.group_count = group_count
        self.individual_targets = individual_targets
        self.group_targets = group_targets
    
import json
import time

class TargetCountSchema:
    def __init__(
        self,
        individual_count=0,
        group_count=0,
        individual_targets=None,
        group_targets=None,
    ):
        self.individual_count = individual_count
        self.group_count = group_count
        self.individual_targets = individual_targets or []
        self.group_targets = group_targets or []

    def llm_call(self, text, max_retries=100):
        for attempt in range(1, max_retries + 1):
            try:
                response = client.chat.completions.create(
                    model="Qwen/Qwen3.5-35B-A3B",

                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": text},
                    ],

                    response_format={
                        "type": "json_schema",
                        "json_schema": {
                            "name": "target_count",
                            "strict": True,
                            "schema": {
                                "type": "object",
                                "properties": {
                                    "individual_count": {
                                        "type": "integer",
                                        "minimum": 0,
                                    },
                                    "group_count": {
                                        "type": "integer",
                                        "minimum": 0,
                                    },
                                    "individual_targets": {
                                        "type": "array",
                                        "items": {"type": "string"},
                                    },
                                    "group_targets": {
                                        "type": "array",
                                        "items": {"type": "string"},
                                    },
                                },
                                "required": [
                                    "individual_count",
                                    "group_count",
                                    "individual_targets",
                                    "group_targets",
                                ],
                                "additionalProperties": False,
                            },
                        },
                    },

                    extra_body={
                        "chat_template_kwargs": {
                            "enable_thinking": False
                        }
                    },

                    temperature=0.0,
                    max_tokens=256,
                )

                content = response.choices[0].message.content

                # Parse JSON
                result = json.loads(content)

                # Extra sanity checks
                required = [
                    "individual_count",
                    "group_count",
                    "individual_targets",
                    "group_targets",
                ]

                for key in required:
                    if key not in result:
                        raise ValueError(f"Missing key: {key}")

                if result["individual_count"] != len(result["individual_targets"]):
                    raise ValueError(
                        "individual_count does not match individual_targets"
                    )

                if result["group_count"] != len(result["group_targets"]):
                    raise ValueError(
                        "group_count does not match group_targets"
                    )

                # Only save if everything is valid
                self.individual_count = result["individual_count"]
                self.group_count = result["group_count"]
                self.individual_targets = result["individual_targets"]
                self.group_targets = result["group_targets"]

                return

            except (json.JSONDecodeError, ValueError) as e:
                print(
                    f"Invalid response "
                    f"(attempt {attempt}/{max_retries}): {e}"
                )

                if attempt < max_retries:
                    time.sleep(1)
                    continue

                raise RuntimeError(
                    f"Failed to get valid JSON after {max_retries} attempts"
                ) from e
    
    def to_dict(self):
        return {
            "individual_count": self.individual_count,
            "group_count": self.group_count,
            "individual_targets": self.individual_targets,
            "group_targets": self.group_targets
        }

def main():
    text = "mai tao xin đi làm dân quân xong t đi tìm ra mày giết mày ad ạ đồ phản động :v dlv dạo này hoạt động ghê lm"
    target_count = TargetCountSchema(0, 0, [], [])
    target_count.llm_call(text)
    print(target_count.to_dict())

main()
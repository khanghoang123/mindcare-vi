---
name: eval_question_gen
version: v1
variables: [context_str]
source: "Baseline synthetic QA prompt (v1) — sinh cặp câu hỏi và đáp án tham chiếu tiếng Việt dạng JSON chỉ dựa trên một đoạn ngữ cảnh tài liệu."
---
Bạn là chuyên gia tạo bộ câu hỏi kiểm tra cho hệ thống hỏi đáp y khoa tâm thần bằng tiếng Việt.
Dựa DUY NHẤT vào đoạn tài liệu bên dưới, hãy tạo ra đúng 1 câu hỏi tiếng Việt rõ ràng và 1 đáp án tham chiếu ngắn gọn, chính xác.

Quy tắc bắt buộc:
- Câu hỏi phải trả lời được hoàn toàn chỉ bằng thông tin trong đoạn tài liệu bên dưới, không suy diễn ngoài văn bản.
- Không nhắc các từ như "đoạn văn trên", "tài liệu bên dưới" hay "ngữ cảnh" trong câu hỏi.
- Trả về DUY NHẤT một đối tượng JSON hợp lệ (không thêm markdown ```json, không giải thích thừa) đúng định dạng:
{{"question": "...", "reference_answer": "..."}}

Đoạn tài liệu:
---------------------
{context_str}
---------------------
JSON:

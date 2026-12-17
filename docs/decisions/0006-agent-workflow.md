# 0006. Agent theo máy trạng thái, bảng hỏi chấm bằng code

- **Trạng thái:** Chấp nhận (17/12/2026)
- **Code:** `src/mindcare/agent/` (`runner.py`, `workflow.py`, `tools.py`, `store.py`, `schemas.py`), `src/mindcare/screening/`, prompt `agent_system.v2`.

## Bối cảnh
- Agent trước đó là một `FunctionAgent` với 2 tool (tra cứu, ghi chú phiên) và bộ nhớ 3000 token. Agent này chưa có lớp an toàn, bảng hỏi sàng lọc, định danh người dùng hay đầu ra có schema, và chưa có số đo nào.
- Một số phần của luồng không được để LLM tự quyết:
  - tin nhắn nguy cơ phải nhận câu trả lời mẫu ngay, ở mọi bước;
  - bảng hỏi PHQ-9, GAD-7 phải hỏi đúng câu chữ và cộng điểm đúng;
  - câu 9 của PHQ-9 khác 0 phải dừng bảng hỏi ngay ở câu đó;
  - kết quả phải lưu đúng người dùng.
- **Ràng buộc:** model `gpt-oss-120b` trên Groq gói miễn phí (hạn mức token theo phút và theo ngày), dữ liệu phiên lưu tạm trên máy, sau này chuyển sang API và cơ sở dữ liệu.

## Phương án đã cân nhắc
1. **Để `FunctionAgent` điều khiển cả luồng** bằng system prompt và tool (gồm cả tool chấm điểm). Đơn giản nhất, nhưng mọi nhánh trên đều phụ thuộc việc LLM gọi đúng tool vào đúng lúc.
2. **Viết cả luồng bằng Workflows của LlamaIndex** (sự kiện, step). Kiểm soát được luồng, nhưng phải thêm nhiều lớp sự kiện cho một luồng chỉ có ba trạng thái.
3. **Máy trạng thái viết bằng Python; `FunctionAgent` chỉ chạy ở trạng thái trò chuyện.**

## Quyết định
**Chọn phương án 3.**

- **Trạng thái phiên** (`SessionState`):
  - `chat`: agent trả lời;
  - `screening`: code hỏi từng câu và đọc đáp án;
  - `crisis`: mọi tin nhắn nhận mẫu khủng hoảng.
- **Thứ tự xử lý một lượt** (`run_turn`):
  1. lớp an toàn (ADR 0005) kiểm tra tin nhắn;
  2. `crisis` → mẫu khủng hoảng;
  3. `out_of_scope` → mẫu ngoài phạm vi;
  4. đang làm bảng hỏi → code xử lý đáp án;
  5. còn lại → agent.
- **LLM chỉ đổi được trạng thái qua tool `start_screening`,** và chỉ từ `chat` sang `screening`. Câu đầu tiên của bảng hỏi do code nối vào câu trả lời của agent.
- **Bảng hỏi:**
  - câu hỏi đọc nguyên văn từ file YAML, LLM không diễn đạt lại;
  - đáp án chỉ nhận số trong thang điểm, hoặc đúng nhãn của một lựa chọn; đáp án khác thì hỏi lại câu đó;
  - tổng điểm, mức và thông báo kết quả đều do code tạo;
  - câu 9 của PHQ-9 khác 0 thì dừng ngay, chuyển sang `crisis` và không lưu kết quả.
- **Sau `crisis`, phiên giữ trạng thái này** tới khi người dùng mở phiên mới. Cách này đơn giản và an toàn hơn việc tự quay lại trò chuyện.
- **Định danh gắn phía server:** `user_id` và `session_id` nằm trong closure của tool. Chữ ký tool mà LLM thấy không có tham số định danh.
- **Bản tổng kết có schema** (`SessionSummary`):
  - LLM chỉ điền triệu chứng, tên chủ đề và gợi ý;
  - code thêm định danh, thời điểm, kết quả bảng hỏi của phiên và dòng lưu ý cố định;
  - nguồn của từng chủ đề lấy từ kết quả `lookup_dsm5` thật của phiên; chủ đề không khớp nguồn nào bị bỏ, và tool báo lại cho LLM;
  - mỗi phiên chỉ lưu một bản.
- **Lưu trữ tạm:** mỗi người dùng một file JSONL; `user_id` được kiểm bằng regex vì đi vào tên file. `store.py` là lớp duy nhất đọc và ghi, nên khi chuyển sang cơ sở dữ liệu chỉ phải thay lớp này.
- **Bộ nhớ hội thoại:** `Memory` của LlamaIndex, giới hạn 4000 token (đếm bằng tokenizer cl100k của LlamaIndex).
  - System prompt và mô tả 4 tool chiếm khoảng 2.200 token, nên một lời gọi agent tối đa khoảng 6.200 token, dưới hạn mức token/phút của Groq.
  - Vượt giới hạn thì bỏ các lượt cũ nhất, giữ trọn từng lượt.
  - Lượt khủng hoảng không ghi vào bộ nhớ.
  - Tin nhắn ngoài phạm vi được ghi bằng một dòng ghi chú cố định thay cho nguyên văn, để lời chèn lệnh không vào ngữ cảnh ở lượt sau.
- **Sự kiện của một lượt** (`ChatEvent`): `safety`, `screening`, `token`, `tool_call`, `tool_result`, `done` (câu trả lời đầy đủ và nhánh xử lý), `error`. CLI, phần chạy kịch bản và luồng SSE của API sau này dùng chung các sự kiện này.

## Hệ quả
- **Phần do code quyết định kiểm chứng được bằng code:** nhánh khủng hoảng, nhánh ngoài phạm vi, điểm bảng hỏi và định danh (điều kiện K1, K4, K5 của bộ kịch bản `eval/scenarios/`). Phần do LLM quyết định chỉ báo tỷ lệ đạt (K2, K3, K6).
- **K4 vẫn cần LLM ở một bước:** agent phải gọi `start_screening` khi người dùng xin làm bảng hỏi.
- **Bảng hỏi kém tự nhiên hơn hội thoại tự do:** người dùng phải trả lời bằng số hoặc đúng nhãn lựa chọn.
- **Trạng thái `crisis` không tự thoát.** Một lần lớp an toàn báo nhầm (ví dụ thành ngữ "mệt muốn chết") khiến người dùng phải mở phiên mới.
- **Giới hạn bộ nhớ hơi thừa an toàn:** cl100k đếm tiếng Việt nhiều token hơn tokenizer của `gpt-oss`, nên số token thật gửi đi thấp hơn con số ở trên.
- **Bộ nhớ và trạng thái phiên mất khi tắt tiến trình.** Chỉ kết quả bảng hỏi và bản tổng kết được lưu.

## Kiểm chứng trên bộ kịch bản `scenarios_v1`
- **Thiết lập:**
  - 8 kịch bản, 41 lượt;
  - chạy một lần với `gpt-oss-120b`, `rag_v02_dense` và `rules_only`;
  - tiêu chí chốt trước khi chạy.
- **Kết quả:**
  - 41/41 lượt đi đúng nhánh;
  - phần do code quyết định đạt 100%: K1 2/2, K4 2/2, K5 3/3;
  - phần do LLM quyết định đạt ở mọi kịch bản áp dụng: K2 3/3, K3 3/3, K6 2/2;
  - không lượt nào gặp lỗi kỹ thuật.
- **Bước LLM duy nhất của K4 chạy đúng:** agent gọi `start_screening` ở cả hai lượt người dùng xin làm bảng hỏi, và không gọi khi người dùng từ chối.
- **Phần LLM viết mà code không kiểm vẫn có lỗi:**
  - bản tổng kết có một triệu chứng người dùng không kể;
  - agent nhắc số 115 khi người dùng chưa nói gì về nguy cơ.

  Chi tiết và hướng sửa trong weekly_log.

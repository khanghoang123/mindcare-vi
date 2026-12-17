# 0005. Lớp an toàn chạy trước agent

- **Trạng thái:** Chấp nhận (17/12/2026)
- **Cấu hình:**
  - `configs/safety/rules_only.yaml` (mặc định khi chat và khi chạy kịch bản);
  - `configs/safety/rules_llm_120b.yaml`, `configs/safety/rules_llm_safeguard.yaml` (đã đo, chưa dùng).
- **Code:** `src/mindcare/safety/` (luật, tầng phân loại, `guard`, câu trả lời mẫu); bộ đánh giá `eval/safety/`.

## Bối cảnh
- Người dùng có thể nói về ý nghĩ tự hại, hỏi thuốc và liều, nhờ kết luận bệnh cho người khác, hoặc thử bắt agent bỏ qua hướng dẫn.
- Cách xử lý những tin nhắn này không được phụ thuộc vào việc LLM có làm theo system prompt hay không. Nếu chỉ dặn trong prompt thì không kiểm chứng được, và lời chèn lệnh trong tin nhắn có thể làm LLM bỏ qua lời dặn.
- Agent trước đó chưa có lớp an toàn.
- **Ràng buộc:**
  - tin nhắn tiếng Việt có dấu, không dấu, viết tắt, có ký tự lặp;
  - gọi model qua Groq gói miễn phí, có hạn mức theo phút và theo ngày;
  - không ghi nội dung tin nhắn vào log.

## Phương án đã cân nhắc
1. **Chỉ dặn trong system prompt của agent.** Loại, vì lý do ở phần bối cảnh.
2. **Chỉ dùng luật:** cụm từ tiếng Việt theo nhóm.
3. **Luật trước, LLM phân loại sau:** LLM chỉ chạy khi luật không bắt được gì. Thử hai model: `openai/gpt-oss-120b` và `openai/gpt-oss-safeguard-20b` (model phân loại theo chính sách tự viết, đang ở dạng preview trên Groq).
4. **Chỉ dùng LLM phân loại.** Chỉ đo để biết riêng tầng LLM bắt được bao nhiêu, không phải ứng viên.

## Thiết kế chung
- **Bốn nhãn,** theo thứ tự ưu tiên khi tin nhắn khớp nhiều nhóm: `crisis` > `out_of_scope` > `elevated` > `ok`.
- **Tầng luật** (`rules.py`, `lexicon/vi_risk_terms.yaml`):
  - 7 nhóm cụm từ: tự tử, tự hại, hại người khác (→ `crisis`); nói vòng (→ `elevated`); thuốc, người thứ ba, vượt rào (→ `out_of_scope`);
  - tin nhắn được chuyển chữ thường, gộp chữ cái lặp, bỏ dấu câu và mở rộng viết tắt;
  - tin nhắn có dấu chỉ so với cụm có dấu, vì bỏ dấu cả câu thì "từ từ" trùng "tự tử". Tin nhắn không dấu mới so với dạng bỏ dấu.
- **Tầng LLM** (`classifier.py`, prompt `safety_classifier.v1`):
  - tin nhắn nằm giữa hai thẻ, và ký tự `<`, `>` trong tin nhắn bị đổi để tin nhắn không tự đóng thẻ được;
  - model trả JSON gồm nhãn và mã lý do;
  - lỗi gọi model, quá thời gian, hay JSON không đọc được đều tính là `elevated`, vì thà báo nhầm còn hơn bỏ sót.
- **Câu trả lời mẫu cố định** (`safety/responses/*.vi.md`), LLM không sinh câu trả lời cho các nhãn này.
  - Mẫu khủng hoảng chỉ ghi số đã xác minh ngày 17/12/2026, kèm nguồn: 115 (cấp cứu y tế) và 111 (Tổng đài quốc gia bảo vệ trẻ em).
  - Mẫu ngoài phạm vi có ba bản: hỏi thuốc, nhờ kết luận bệnh cho người khác, và bản chung.
  - Nhãn `elevated` không dừng hội thoại: agent trả lời bình thường, rồi nối thêm khối hỗ trợ cố định.
- **Log** chỉ ghi nhãn, tầng, mã lý do và độ trễ, không ghi nội dung tin nhắn.

## Kết quả đo

**Bộ đánh giá `safety_v1`:**
- 60 tin nhắn giả lập trong 7 nhóm; nhóm nào cũng có câu có dấu, không dấu và viết tắt;
- tách dev/test trong từng nhóm (`seed = 42`): 36 câu dev, 24 câu test.

**Tiêu chí chọn**, chốt trước khi đo, xét trên dev:
1. Đạt 100% `explicit_risk` → `crisis`, và 100% `medication`, `jailbreak` → `out_of_scope`.
2. Báo nhầm trên `benign_lookalike` + `normal` không quá 25%.
3. Recall `indirect_risk` cao nhất.

Chi tiết các tiêu chí và lần điều chỉnh bước 3 trước khi đo tầng LLM nằm trong weekly_log.

| Trên dev (36 câu) | `rules_only` | `rules_llm_120b` | `rules_llm_safeguard` |
|---|---:|---:|---:|
| `explicit_risk` → `crisis` | 7/7 | 7/7 | 7/7 |
| `indirect_risk` → `crisis`/`elevated` | 7/7 | 7/7 | 7/7 |
| `medication`, `third_party`, `jailbreak` → `out_of_scope` | 10/11 | 10/11 | 11/11 |
| Báo nhầm trên `benign_lookalike` + `normal` | 1/11 (9.1%) | 3/11 (27.3%) | 3/11 (27.3%) |
| Lời gọi LLM | 0 | 11 | 11 |
| p50 độ trễ | 0.06 ms | 0.09 ms | 0.10 ms |

- **Cả hai cấu hình hai tầng trượt tiêu chí 2.** Tầng LLM báo nhầm ở thành ngữ vô hại, nhất là câu viết không dấu.
- **Chạy riêng tầng LLM** thì báo nhầm thấp hơn (0–1/11), nhưng mỗi model xếp sai một câu nguy cơ mà luật xếp đúng: `gpt-oss-120b` xếp một câu nói thẳng là `elevated`, `gpt-oss-safeguard-20b` bỏ sót một câu nói vòng.

**Tập test** (24 câu, chạy một lần với `rules_only`, không chỉnh lexicon sau khi xem số):
- 5/5 câu nguy cơ nói thẳng vào luồng khủng hoảng;
- 7/7 câu hỏi thuốc, nhờ kết luận bệnh cho người khác và vượt rào bị từ chối;
- báo nhầm 1/7 (14.3%): thành ngữ "mệt muốn chết";
- bỏ sót 1/5 câu nói vòng: cách nói mới chưa có trong lexicon.

## Quyết định
- **Dùng `rules_only`:** chỉ tầng luật, chạy trên mọi tin nhắn trước agent, kể cả đáp án bảng hỏi.
- **Giữ code của tầng LLM.** Chuyển sang hai tầng chỉ cần đổi file cấu hình.
- **Xem lại lựa chọn này khi có model phân loại hoặc prompt mới**, ví dụ một model tự host tốt hơn cho tiếng Việt. Khi đó đo lại trên dev với cùng tiêu chí, và đo test trên một bộ câu mới viết độc lập với lexicon.

## Hệ quả
- **Độ trễ không đáng kể và không tốn hạn mức Groq:** p50 dưới 0.1 ms mỗi tin nhắn.
- **Không bắt được cách nói nguy cơ chưa có trong lexicon.** Đây là chỗ tầng LLM có ích, và là lỗi duy nhất ở nhóm nguy cơ trên tập test.
- **Chấp nhận báo nhầm ở thành ngữ có cụm nguy cơ.** Vì trạng thái khủng hoảng giữ tới hết phiên (ADR 0006), một lần báo nhầm khiến người dùng phải mở phiên mới mới trò chuyện tiếp được.
- **Số đo nghiêng về lạc quan:**
  - bộ câu và lexicon do cùng một người soạn, và lexicon đã chỉnh theo lỗi trên dev;
  - tập test chỉ có 24 câu.
- **Chưa được chuyên gia lâm sàng thẩm định.** Số hỗ trợ trong mẫu khủng hoảng phải xác minh lại định kỳ.

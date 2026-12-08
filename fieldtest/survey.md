# Phiếu khảo sát người dùng — ứng dụng nhận dạng tiếng nói (Nội dung 6)

Hình thức: (1) **trong ứng dụng demo** — sau mỗi lần nhận dạng, người dùng chấm 1–5 cho từng mô hình + nhận xét
(tự động lưu vào `feedback.csv`); (2) **phiếu cuối buổi** dưới đây (Google Form hoặc giấy), làm sau khi dùng thử
ít nhất 5 câu tự nói (không theo kịch bản). Ẩn danh; chỉ ghi mã người tham gia nếu người đó đã tham gia thu âm.

Hai mô hình hiển thị là "Mô hình thầy" và "Mô hình trò", **không nói trước** mô hình nào nhỏ hơn để tránh thiên lệch.

## Phần A — Thông tin chung
A1. Vùng giọng của bạn: ☐ Bắc ☐ Trung ☐ Nam  A2. Tỉnh/thành nơi lớn lên: ________
A3. Bạn có thường dùng trợ lý giọng nói/tổng đài tự động không? ☐ Hằng ngày ☐ Hằng tuần ☐ Hiếm khi ☐ Chưa bao giờ
A4. Trước đây, các hệ thống nhận dạng giọng nói có hiểu giọng của bạn không? (1 = hoàn toàn không … 5 = rất tốt)

## Phần B — Đánh giá chất lượng (thang 1–5: 1 = rất kém, 5 = rất tốt)
| # | Câu hỏi | Mô hình thầy | Mô hình trò |
|---|---|---|---|
| B1 | Văn bản nhận dạng đúng với điều tôi nói | | |
| B2 | Hệ thống nhận đúng **dấu thanh** (hỏi/ngã, sắc/nặng…) | | |
| B3 | Hệ thống nhận đúng **tên riêng, địa danh** | | |
| B4 | Hệ thống nhận đúng **từ địa phương** tôi hay dùng | | |
| B5 | Tốc độ trả kết quả chấp nhận được | | |
| B6 | Tôi sẵn sàng dùng mô hình này trong một ứng dụng thật (tổng đài, trợ lý) | | |

B7. Giữa hai mô hình, bạn thấy: ☐ Thầy tốt hơn rõ ☐ Thầy hơi tốt hơn ☐ Như nhau ☐ Trò hơi tốt hơn ☐ Trò tốt hơn rõ
B8. Bạn có cảm thấy hệ thống **hiểu giọng vùng của bạn kém hơn** giọng vùng khác không? ☐ Có ☐ Không ☐ Không rõ

## Phần C — Câu hỏi mở
C1. Lỗi khó chịu nhất bạn gặp là gì? (ví dụ cụ thể)
C2. Bạn muốn cải thiện điều gì ở ứng dụng?

## Phân tích (dự kiến)
- Điểm trung bình B1–B6 theo **vùng × mô hình**, kèm khoảng tin cậy bootstrap theo người; kiểm định cặp
  (Wilcoxon signed-rank) thầy vs trò trong từng vùng.
- Đối chiếu điểm chủ quan B1 với WER khách quan của chính các câu đó (nếu có câu tham chiếu) — tương quan Spearman.
- Mã hoá chủ đề câu hỏi mở (thanh điệu / tên riêng / từ địa phương / tốc độ / giao diện) → đề xuất điều chỉnh hệ thống.

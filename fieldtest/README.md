# Bộ kiểm thử thực tế (Nội dung 6)

| File | Nội dung |
|---|---|
| `sentences.tsv` | 60 câu đọc, 5 nhóm: thanh điệu, phụ âm đầu dễ lẫn, vần cuối dễ lẫn, tên riêng/địa danh, câu kiểu tổng đài/trợ lý. Số viết bằng chữ; 100% ký tự nằm trong vocab của teacher (đã kiểm tra) |
| `consent_form.md` | Phiếu đồng ý theo Luật BVDLCN 91/2025/QH15 (in ra, ký trước khi thu âm) |
| `recording_protocol.md` | Tuyển chọn, cách thu, đặt tên tệp, kiểm tra, lệnh xử lý và đánh giá |
| `speakers_template.csv` | Mẫu `speakers.csv` (không chứa họ tên) |
| `survey.md` | Phiếu khảo sát cuối buổi và kế hoạch phân tích |
| `survey_responses_template.csv` | Mẫu nhập câu trả lời khảo sát (một dòng mỗi người; region = North/Central/South; B1–B6 chấm 1–5 cho thầy và trò). Dòng ví dụ phải xoá trước khi phân tích |

Dữ liệu thật (`recordings/`, `speakers.csv`) **không commit**. Xử lý: `scripts/build_field_manifest.py` → đánh giá:
`python -m vieasr_kd.evaluate --run <run> --split field --data-root data/field16k`.

Phân tích (WER theo vùng kèm CI, trò − thầy ghép cặp, khảo sát theo vùng × mô hình với Wilcoxon, Spearman giữa điểm
và WER trong demo): `python scripts/analyze_field.py --teacher-run <thầy> --student-run <trò> --survey
fieldtest/survey_responses.csv --feedback demo_feedback/feedback.csv --out reports/field`.
Mô hình dùng cho đánh giá thực tế: thầy `teacher_ctc_dro_s0` (E2, G1) và trò `student_kd_lr3e4_20k_s0` (E4 cấu hình
đề xuất, G14) — đúng cặp đã chấm ở lượt test cuối.

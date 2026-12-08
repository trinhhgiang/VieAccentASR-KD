# Bộ kiểm thử thực tế (Nội dung 6)

| File | Nội dung |
|---|---|
| `sentences.tsv` | 60 câu đọc, 5 nhóm: thanh điệu, phụ âm đầu dễ lẫn, vần cuối dễ lẫn, tên riêng/địa danh, câu kiểu tổng đài/trợ lý. Số viết bằng chữ; 100% ký tự nằm trong vocab của teacher (đã kiểm tra) |
| `consent_form.md` | Phiếu đồng ý theo Luật BVDLCN 91/2025/QH15 (in ra, ký trước khi thu âm) |
| `recording_protocol.md` | Tuyển chọn, cách thu, đặt tên tệp, kiểm tra, lệnh xử lý và đánh giá |
| `speakers_template.csv` | Mẫu `speakers.csv` (không chứa họ tên) |
| `survey.md` | Phiếu khảo sát cuối buổi và kế hoạch phân tích |

Dữ liệu thật (`recordings/`, `speakers.csv`) **không commit**. Xử lý: `scripts/build_field_manifest.py` → đánh giá:
`python -m vieasr_kd.evaluate --run <run> --split field --data-root data/field16k`.

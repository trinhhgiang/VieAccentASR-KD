# Quy trình thu âm bộ kiểm thử thực tế (field set)

**Mục tiêu (PGNV Nội dung 6):** khoảng 30 tình nguyện viên, khoảng 10 người mỗi miền, mỗi người đọc 60 câu trong
`sentences.tsv` → khoảng 1 800 câu, khoảng 2–2.5 giờ âm thanh. Bộ này **độc lập với ViMD** (người nói, nội dung, thiết bị khác).

## Tuyển chọn
- Từ 18 tuổi trở lên. "Vùng giọng" = nơi người đó lớn lên và nói giọng hằng ngày, **không** phải nơi đang sống.
- Cân bằng mỗi miền: cố gắng có ≥ 2 tỉnh/miền, cả nam và nữ.
- Mã người tham gia: `N01…`, `C01…`, `S01…` (Bắc/Trung/Nam). Không dùng tên thật làm mã hay tên thư mục.

## Trước khi thu
1. Giải thích mục đích, đưa **phiếu đồng ý** (`consent_form.md`); chỉ thu âm khi đã ký đủ các mục bắt buộc.
2. Ghi một dòng vào `speakers.csv` (theo `speakers_template.csv`): `speaker_id,region,province_name,gender,age_group`.
   File này **không** chứa họ tên; phiếu có chữ ký lưu riêng (bản giấy/scan).

## Thu âm
- Phòng yên tĩnh, không quạt/điều hoà gần micro; điện thoại cách miệng khoảng 20–30 cm.
- Thiết bị: điện thoại của người tham gia (ứng dụng ghi âm mặc định) **hoặc** ứng dụng web demo. Ghi lại loại thiết bị.
- Mỗi câu một tệp, tên tệp = mã câu: `recordings/<speaker_id>/S001.wav` (chấp nhận wav/m4a/mp3/flac/ogg/webm;
  script tự chuyển về 16 kHz mono).
- Đọc **tự nhiên bằng giọng hằng ngày**, không cố nói giọng chuẩn; đọc sai thì đọc lại cả câu.
- Mỗi người khoảng 15 phút. Nghỉ giữa chừng sau khoảng 30 câu.

## Kiểm tra sau mỗi buổi
- Nghe ngẫu nhiên 3 tệp/người: đủ câu, không bị cắt, không ồn lớn.
- Thiếu câu thì ghi chú; không tự sửa nội dung câu tham chiếu để khớp với lời đọc (trừ khi người đọc đọc khác hẳn → loại tệp đó).

## Xử lý và đánh giá
```bash
python scripts/build_field_manifest.py --recordings fieldtest/recordings --speakers fieldtest/speakers.csv \
    --sentences fieldtest/sentences.tsv [--feedback demo_feedback/feedback.csv] --out data/field16k
for r in teacher_ctc_dro_s0 student_kd_lr3e4_20k_s0; do
  python -m vieasr_kd.evaluate --run outputs/$r --split field --data-root data/field16k
done
python scripts/analyze_field.py --teacher-run outputs/teacher_ctc_dro_s0 --student-run outputs/student_kd_lr3e4_20k_s0 \
    --survey fieldtest/survey_responses.csv --feedback demo_feedback/feedback.csv --out reports/field
python scripts/error_analysis.py --runs outputs/teacher_ctc_dro_s0 outputs/student_kd_lr3e4_20k_s0 --split field \
    --out reports/field_errors
```
Lưu ý thống kê: khoảng 10 người/miền → khoảng tin cậy bootstrap theo người nói sẽ rộng; báo cáo kèm CI, không kết luận
từ chênh lệch nằm trong CI.

## Bảo mật
`fieldtest/recordings/`, `speakers.csv`, `data/field16k/` **không commit** (đã có trong `.gitignore`). Xoá bản ghi âm
theo thời hạn ghi trong phiếu đồng ý.

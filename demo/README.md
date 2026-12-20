# Web demo (Nội dung 6)

Gradio app: thu âm/tải tệp → văn bản từ **teacher** và **student** (FP32; `STUDENT_INT8=1` để chạy bản INT8), thời gian xử lý, RTF; nếu người dùng dán
câu tham chiếu thì tính WER; form đánh giá 1–5 cho từng mô hình + nhận xét + vùng giọng → `feedback.csv`.
Audio **chỉ được lưu khi người dùng tích ô đồng ý** (`audio/<session>.flac`, 16 kHz).

## Chạy local
```bash
pip install gradio
TEACHER_MODEL=outputs/teacher_ctc_dro_s0/best STUDENT_MODEL=outputs/student_kd_lr3e4_20k_s0/best python demo/app.py
# thử giao diện khi chưa có student đã train: bỏ STUDENT_MODEL (dùng __tiny__, kết quả vô nghĩa)
```

## Đưa lên Hugging Face Space (private)
Checkpoint dẫn xuất từ `wav2vec2-base-vietnamese-250h` (CC-BY-NC-SA) và được huấn luyện trên ViMD (CC-BY-NC-ND):
để **model repo, Space và dataset phản hồi ở chế độ private**, chia sẻ link cho người tham gia khảo sát.
```bash
hf auth login
hf repos create <hf-user>/vieasr-kd-teacher --private        # rồi: hf upload <hf-user>/vieasr-kd-teacher outputs/teacher_ctc_dro_s0/best .
hf repos create <hf-user>/vieasr-kd-student --private        # tương tự với checkpoint student đã chọn
hf repos create <hf-user>/vieasr-kd-feedback --repo-type dataset --private
hf repos create <hf-user>/vieasr-kd-demo --repo-type space --space-sdk gradio --private
bash demo/build_space.sh build/space && hf upload <hf-user>/vieasr-kd-demo build/space . --repo-type space
```
Trong *Settings* của Space: thêm secret `HF_TOKEN` (fine-grained: đọc 2 model repo, ghi dataset phản hồi) và
variables `TEACHER_MODEL=<hf-user>/vieasr-kd-teacher`, `STUDENT_MODEL=<hf-user>/vieasr-kd-student`,
`FEEDBACK_REPO=<hf-user>/vieasr-kd-feedback`. Phần cứng *CPU basic* là đủ (RTF đo local ≈ 0.05 cho teacher, 13 s audio).

## Đánh giá field set từ phản hồi
Các dòng có `ref_text` và `audio_file` (người dùng đã đồng ý) dùng được làm field set:
`python scripts/build_field_manifest.py --feedback demo_feedback/feedback.csv ...` (xem `fieldtest/README.md`).

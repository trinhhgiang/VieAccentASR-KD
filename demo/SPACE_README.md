---
title: VieASR-KD demo
emoji: 🎙️
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: false
license: cc-by-nc-sa-4.0
short_description: Vietnamese ASR - teacher vs distilled student (3 dialects)
---

Demo của đồ án tốt nghiệp: so sánh mô hình nhận dạng tiếng nói tiếng Việt (teacher) với mô hình đã nén bằng
chưng cất tri thức (student, INT8). Chỉ dùng cho mục đích nghiên cứu, phi thương mại.

Space secrets / variables: `TEACHER_MODEL`, `STUDENT_MODEL` (repo model private), `HF_TOKEN` (quyền đọc các repo
đó; quyền ghi nếu dùng `FEEDBACK_REPO`), `FEEDBACK_REPO` (dataset private để lưu phản hồi).

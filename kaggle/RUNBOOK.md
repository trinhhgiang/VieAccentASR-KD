# Runbook Kaggle — lịch chạy thí nghiệm (08/12 – 21/12/2026)

Mỗi "session" = một lần *Save & Run All* notebook `kaggle/train/notebook.ipynb` trên **GPU T4 ×2**.
Notebook chạy `JOBS` theo cặp (mỗi GPU một job), sau đó tự `evaluate --split valid` + `benchmark` mọi run vừa
train và chạy `aggregate_results`. Mọi số liệu dùng để chọn mô hình đều lấy trên **valid**; test chỉ chấm ở bước cuối.

## 0. Chuẩn bị một lần

1. Repo GitHub **private** `giangthreact/VieAccentASR-KD` đã được push (xem `docs/11`).
2. Kaggle → *Settings → Add-ons → Secrets*: thêm `GITHUB_TOKEN` (fine-grained token, quyền **Contents: Read-only** cho
   đúng repo này). Bật secret trong cả hai notebook.
3. Sửa `id` trong `kaggle/*/kernel-metadata.json` thành `<kaggle-user>/...` nếu dùng Kaggle CLI.
4. Kiểm tra quota GPU còn lại ở *Settings → Accelerator quota* trước mỗi session. Quota tính theo **giờ session**
   (không theo số GPU) → luôn chạy 2 job song song.

## 1. Session C0 — dữ liệu (CPU, không tốn quota GPU)

`kaggle/prepare_data/notebook.ipynb`, Accelerator **None**, Internet **On** → *Save & Run All*.
Xong: *Output → New Dataset* tên `vimd-16k`, **Private** (ViMD là CC-BY-NC-ND). Ghi lại bảng `prepare_summary.json`
(số giờ / số utt / số speaker theo split × region) vào `docs/11`. Kiểm tra `speaker_overlap_across_splits = 0`.

## 2. Các session GPU (theo mức ưu tiên)

Thời gian mỗi job là **ước lượng** (docs/10 §6.5): teacher ~3 h, student ~2.5 h. Sau G1, cập nhật bảng thời gian
thực tế ở cuối file này rồi mới quyết định gộp 2 hay 4 job một session (session tối đa ~12 h; mỗi job tự dừng ở 8.5 h
và lưu `last/` để chạy tiếp).

### P0 — MVP (bắt buộc, trả lời RQ1–RQ4, có checkpoint cho demo)

**G1** — input: `vimd-16k`
```python
JOBS = [
    {"config": "configs/teacher_ctc_dro.yaml", "set": ["seed=0"]},   # E2 s0 -> teacher cho mọi student
    {"config": "configs/teacher_erm.yaml",     "set": ["seed=0"]},   # E0 s0
]
```
Thêm một ô cuối notebook để chạy **B0 zero-shot** (không train) — đặt tên theo quy ước `<exp>_s<seed>` để
`aggregate_results` nhận:
```python
!cd /tmp/repo && python -m vieasr_kd.evaluate --model nguyenvulebinh/wav2vec2-base-vietnamese-250h \
    --split valid --out /kaggle/working/outputs/b0_zeroshot_s0/eval/valid
```
Sau G1: tải `outputs/*/train_log.jsonl`, `eval/valid/metrics.json`, `efficiency.json` về `VieAccentASR-KD/outputs/`
(lệnh ở §4). **Ghi lại thời gian/step thực tế.**

**G2** — input: `vimd-16k` + output của version G1 (notebook tự đặt `TEACHER_CKPT` từ `teacher_ctc_dro_s0/best`)
```python
JOBS = [
    {"config": "configs/student_hard.yaml", "set": ["seed=0"]},   # E3 s0
    {"config": "configs/student_kd.yaml",   "set": ["seed=0"]},   # E4 s0
    {"config": "configs/student_grkd.yaml", "set": ["seed=0"]},   # E5 s0 (step_size 1e-4)
    {"config": "configs/student_grkd.yaml", "set": ["seed=0", "experiment=student_grkd_eta3e-5",
                                                    "dro.step_size=3.0e-5"]},   # E5 sweep (README: sweep step_size)
]
```
Nếu thời gian thực tế ở G1 cho thấy 4 job vượt ~11 h → tách 2 job cuối sang G2b.

**Chọn cấu hình E5 chính** = biến thể có `worst_wer` trên valid thấp hơn (cùng quy tắc chọn như mọi phương pháp).
Ghi quyết định vào `docs/11`. Các seed P1 của E5 dùng cấu hình đã chọn.

### P1 — đủ 3 seed theo PGNV cho cấu hình chính

**G3** — input: `vimd-16k`
```python
JOBS = [
    {"config": "configs/teacher_ctc_dro.yaml",   "set": ["seed=1"]},  # E2 s1
    {"config": "configs/teacher_ctc_dro.yaml",   "set": ["seed=2"]},  # E2 s2
    {"config": "configs/teacher_naive_dro.yaml", "set": ["seed=0"]},  # E1 s0
    {"config": "configs/teacher_erm.yaml",       "set": ["seed=1"]},  # E0 s1
]
```
**G4, G5** — input: `vimd-16k` + output G1 (teacher **luôn là `teacher_ctc_dro_s0`**, kể cả với seed student 1/2 —
seed chỉ thay đổi khởi tạo/thứ tự dữ liệu của student, giữ teacher cố định để tách biến):
```python
JOBS = [{"config": c, "set": [f"seed={s}"]} for s in (1,)   # G5: (2,)
        for c in ("configs/student_hard.yaml", "configs/student_kd.yaml", "configs/student_grkd.yaml")]
# nếu E5 chính là biến thể eta3e-5: thêm "experiment=student_grkd_eta3e-5", "dro.step_size=3.0e-5" cho student_grkd
```

### P2 — ablation và sweep (1 seed), chạy nếu còn quota

**G6** — input: `vimd-16k` + output G1
```python
A = "configs/student_grkd.yaml"   # thêm cờ step_size của cấu hình E5 chính nếu khác mặc định
JOBS = [
    {"config": A, "set": ["seed=0", "experiment=abl_fixed_batch",  "batching.sampler=fixed"]},       # A1
    {"config": A, "set": ["seed=0", "experiment=abl_no_smoothing", "dro.smoothing=0"]},              # A2
    {"config": A, "set": ["seed=0", "experiment=abl_group_mean",   "dro.group_reduction=mean"]},     # A3
    {"config": "configs/student_kd.yaml", "set": ["seed=0", "experiment=kd_logit_only", "kd.w_feature=0"]},
]
```
Sweep thêm (nếu còn): `dro.step_size=1.0e-5`, `kd.temperature ∈ {1, 4}` (mỗi cái 1 job, đặt `experiment=` riêng).

## 3. Bước cuối (chỉ một lần, sau khi chốt cấu hình)

Trên Kaggle (GPU) hoặc local (CPU, chậm hơn), cho các run cuối:
```bash
python -m vieasr_kd.evaluate --run outputs/<run> --split test --final
```
Rồi `aggregate_results --split test --compare student_grkd student_kd --compare student_kd student_hard`.

## 4. Tải output về máy (để tổng hợp, phân tích lỗi, viết báo cáo)

Trên trang notebook: *Output → Download* hoặc Kaggle CLI:
```bash
kaggle kernels output <kaggle-user>/vieasr-kd-train -p kaggle_out/G1
rsync -a --exclude 'best/' --exclude 'last/' kaggle_out/G1/outputs/ outputs/    # bỏ checkpoint nặng
rsync -a kaggle_out/G1/outputs/teacher_ctc_dro_s0/best outputs/teacher_ctc_dro_s0/   # chỉ checkpoint cần cho demo
```

## 5. Nhật ký thực tế (điền sau mỗi session)

| Session | Ngày | Jobs | Giờ session | Quota còn | Thời gian/job thực tế | Ghi chú |
|---|---|---|---|---|---|---|
| C0 | | prepare_data | | (CPU) | | |
| G1 | | E2 s0, E0 s0, B0 | | | | |
| G2 | | E3/E4/E5 s0, E5 η=3e-5 | | | | |

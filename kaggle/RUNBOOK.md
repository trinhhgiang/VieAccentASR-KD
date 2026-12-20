# Runbook Kaggle — lịch chạy thí nghiệm (08/12 – 21/12/2026)

Mỗi "session" = một notebook Kaggle riêng `honggiangtrnh/vieaccentasr-kd-<session>` (riêng tư), sinh từ
`kaggle/train/notebook.ipynb` bằng `kaggle/push_session.py`, chạy trên **GPU T4 ×2**. Mỗi session là một kernel riêng
để session sau gắn được output của session trước qua `kernel_sources` (một kernel không gắn được output của chính nó).
Notebook chạy `JOBS` theo cặp (mỗi GPU một job), sau đó tự `evaluate --split valid` + `benchmark` mọi run vừa
train và chạy `aggregate_results`. Mọi số liệu dùng để chọn mô hình đều lấy trên **valid**; test chỉ chấm ở bước cuối.

## 0. Chuẩn bị một lần

1. Repo GitHub **public** `trinhhgiang/VieAccentASR-KD` (chỉ có mã; dữ liệu, checkpoint, âm thanh không bao giờ
   commit) → notebook `git clone` không cần secret.
2. Kaggle CLI đã cấu hình (`~/.kaggle/kaggle.json`, user `honggiangtrnh`); tài khoản đã xác minh số điện thoại để bật
   Internet/GPU.
3. Kiểm tra quota GPU còn lại ở *Settings → Accelerator quota* trước mỗi session. Quota tính theo **giờ session**
   (không theo số GPU) → luôn chạy 2 job song song.

**Đẩy một session GPU:** `python kaggle/push_session.py g2 --after g1 --jobs student_hard:seed=0 student_kd:seed=0`
(job = `<tên config>[:k=v,k=v]`). Kaggle CLI không chọn được T4 ×2, nên lần chạy tự động sau khi push dùng GPU mặc
định và **dừng ngay** ở chốt `REQUIRE_GPUS = 2` (~1 phút). Sau đó mở notebook trên kaggle.com → *Accelerator:
GPU T4 x2* → *Save & Run All*.

## 1. Session C0 — dữ liệu (CPU, không tốn quota GPU)

`kaggle kernels push -p kaggle/prepare_data` (Accelerator None, Internet On; chạy ngay sau khi push).
Output của notebook này (`vimd-16k/`, ~6,5 GB) được các session GPU gắn trực tiếp qua `kernel_sources` — không cần tạo
Dataset; notebook để **Private** (ViMD là CC-BY-NC-ND). Ghi lại bảng `prepare_summary.json`
(số giờ / số utt / số speaker theo split × region) vào `docs/11`. Kiểm tra `speaker_overlap_across_splits = 0`; ViMD gốc có 2 người nói nằm ở nhiều split → mặc định bỏ câu của họ khỏi train (giữ nguyên valid/test chính thức), danh sách ở `speaker_overlap_dropped`.

## 2. Các session GPU (theo mức ưu tiên)

Thời gian mỗi job là **ước lượng** (docs/10 §6.5): teacher ~3 h, student ~2.5 h. Sau G1, cập nhật bảng thời gian
thực tế ở cuối file này rồi mới quyết định gộp 2 hay 4 job một session (session tối đa ~12 h; mỗi job tự dừng ở 8.5 h
và lưu `last/` để chạy tiếp).

### P0 — MVP (bắt buộc, trả lời RQ1–RQ4, có checkpoint cho demo)

**G1** — input: output C0
```python
JOBS = [
    {"config": "configs/teacher_ctc_dro.yaml", "set": ["seed=0"]},   # E2 s0 -> teacher cho mọi student
    {"config": "configs/teacher_erm.yaml",     "set": ["seed=0"]},   # E0 s0
]
```
Đẩy: `python kaggle/push_session.py g1 --jobs teacher_ctc_dro:seed=0 teacher_erm:seed=0 --b0` (`--b0` = đánh giá
zero-shot B0 vào `outputs/b0_zeroshot_s0/eval/valid`).
Sau G1: tải `outputs/*/train_log.jsonl`, `eval/valid/metrics.json`, `efficiency.json` về `VieAccentASR-KD/outputs/`
(lệnh ở §4). **Ghi lại thời gian/step thực tế.**

**G2** — input: output C0 + output G1 (`--after g1`; notebook tự đặt `TEACHER_CKPT` từ `teacher_ctc_dro_s0/best`)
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

**G3** — input: output C0
```python
JOBS = [
    {"config": "configs/teacher_ctc_dro.yaml",   "set": ["seed=1"]},  # E2 s1
    {"config": "configs/teacher_ctc_dro.yaml",   "set": ["seed=2"]},  # E2 s2
    {"config": "configs/teacher_naive_dro.yaml", "set": ["seed=0"]},  # E1 s0
    {"config": "configs/teacher_erm.yaml",       "set": ["seed=1"]},  # E0 s1
]
```
**G4, G5** — input: output C0 + output G1 (teacher **luôn là `teacher_ctc_dro_s0`**, kể cả với seed student 1/2 —
seed chỉ thay đổi khởi tạo/thứ tự dữ liệu của student, giữ teacher cố định để tách biến):
```python
JOBS = [{"config": c, "set": [f"seed={s}"]} for s in (1,)   # G5: (2,)
        for c in ("configs/student_hard.yaml", "configs/student_kd.yaml", "configs/student_grkd.yaml")]
# nếu E5 chính là biến thể eta3e-5: thêm "experiment=student_grkd_eta3e-5", "dro.step_size=3.0e-5" cho student_grkd
```

### P2 — ablation và sweep (1 seed), chạy nếu còn quota

**G6** — input: output C0 + output G1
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

Trên Kaggle, phiên chỉ chấm (không train) cho các checkpoint đã có trong output các phiên trước:
```bash
python kaggle/push_session.py g6 --after g1 g3 g4 g5 --b0 --split test --require-gpus 1 --commit <sha> \
    --eval-runs teacher_ctc_dro_s0 teacher_ctc_dro_s1 ...
```
Hoặc trực tiếp (Kaggle GPU hoặc local CPU, chậm hơn), cho các run cuối:
```bash
python -m vieasr_kd.evaluate --run outputs/<run> --split test --final
```
Rồi `aggregate_results --split test --compare student_grkd student_kd --compare student_kd student_hard`.

## 4. Tải output về máy (để tổng hợp, phân tích lỗi, viết báo cáo)

Trên trang notebook: *Output → Download* hoặc Kaggle CLI:
```bash
kaggle kernels output honggiangtrnh/vieaccentasr-kd-g1 -p kaggle_out/G1
rsync -a --exclude 'best/' --exclude 'last/' kaggle_out/G1/outputs/ outputs/    # bỏ checkpoint nặng
rsync -a kaggle_out/G1/outputs/teacher_ctc_dro_s0/best outputs/teacher_ctc_dro_s0/   # chỉ checkpoint cần cho demo
```

## 5. Nhật ký thực tế (điền sau mỗi session)

| Session | Ngày | Jobs | Giờ session | Quota còn | Thời gian/job thực tế | Ghi chú |
|---|---|---|---|---|---|---|
| C0 | 08/12 | prepare_data (v2) | ~0,25 h | (CPU) | ~12 phút cho 130 shard, 4 worker | v1 dừng ở kiểm tra trùng người nói → `--speaker-overlap drop` |
| G1 | 08/12 | E2 s0, E0 s0, B0 | ~2,7 h | ? | thầy 4000 bước: E2 ~1,65 s/bước (~1,85 h), E0 ~1,87 s/bước (~2,1 h); eval valid ~1 phút | chạy ở phiên **tương tác** (T4 ×2) → phải *Save Version* để G2 gắn output. ⇒ G2 xếp được 4 job/session (2 vòng ≈ 4,5–5 h) |
| G2 | 08/12 | E3/E4/E5 s0, E5 η=3e-5 | ~3,3 h | ? | trò 4000 bước: E3 ~65 phút, E4/E5 ~91–108 phút (chạy thầy song song); WER valid ≈ 42% cả 4, còn giảm ở bước cuối | q của GR-KD bám KL (tỉ lệ độ dài câu) → dồn về Bắc; sửa ở G4 bằng `dro.signal=ctc` |
| G3 | 08/12 | E2 s1, E2 s2, E1 s0, E0 s1 | ~4,5 h | ? | thầy như G1 (~1,9–2,1 h/job) | chạy sau G2 (Kaggle xếp hàng phiên GPU thứ hai); commit `e697df4` |
| G4 | 09/12 | E4 10k, E5 (q từ CTC) 10k, E3 10k (s0) | ~6,6 h | ? | E3 139 phút, E4 228, E5 248; WER valid E3 33,56 / E4 33,74 / E5 33,86 | E5−E4 gap −0,33 [−0,59; −0,06], worst −0,10 (ns); KD ≈ hard; q dồn về Trung. E4/E5 khác cả sampler → đối chứng ở G5 |
| G5 | 09/12 | `student_kd_gd_10k` s0, `student_kd_fullkl_10k` s0, `student_grkd_ctcq_10k` s1, `student_kd_gd_10k` s1 | ~8,4 h | ? | ~250 phút/lượt (2 job song song) | E5−E4b gap −0,31 [−0,43; −0,20] (s0), −0,25 [−0,37; −0,13] (s1), worst ns; 77–88% mức thu hẹp do Bắc kém đi (+0,22–0,24, có ý nghĩa). E4b ≈ E4 (sampler không ảnh hưởng). fullkl worst +1,50 [1,20; 1,82] → không chạy lại |
| G6 | 09/12 | chấm test `--final`: B0 + 13 run (thầy E0/E1/E2 mọi seed, trò 10k) | notebook 35 phút | ? | ~1,5 phút/run | kiểm tra chéo E2 s0 valid khớp 0,16642. Test: E5−E4b gap −0,38/−0,25, worst −0,10 (sig s0)/−0,03; E4b−E4 worst +0,22 [0,03; 0,42] (sampler hại Trung) → E5 không hơn E4; trò−thầy gap +3,1 |
| G7 | 09/12 | chẩn đoán Giai đoạn 0 (docs/12, D1–D4): `--diagnose` E3/E4/E4b/E5 10k s0 so với thầy E2 s0, input G1+G4+G5, 1 GPU, commit `cf06293` | xong | ? | — | D1: 80% phần trò kém thầy là underfit train (E3 train 29,84 / valid 33,56; thầy 16,29 / 16,64); khoảng cách vùng có sẵn trên train (6,46 vs 3,98). D2: init [2,5,8,11] 92,6% < [0,1,2,11] 99,6% < [0,1,2,3] 100%. D3: E4 trùng thầy 87,9% vs E3 69,6% (khung không blank) nhưng WER không giảm; E4 blank 51,6% < thầy 64,2%. D4: KD 61,5% chuẩn gradient, cos > 0. Chi tiết docs/12 §9 |
| G8 | 09/12 | P1 + sàng lọc P2: `student_kd_20k`, `student_hard_20k` (s0, 20k bước); lượt 2 `student_hard_l0-1-2-11`, `student_hard_l0-1-2-3` (4k), input G1, T4 ×2 | 9,9 h | ? | E3 20k 293 phút; **E4 20k 27,5 phút/1k bước → chạm ngân sách 8,5 h ở bước 18 513** (best 17k); P2 58–66 phút; đỉnh bộ nhớ 5,03 GB (KD) / 4,68 GB (chỉ nhãn) | valid: 20k − 10k = −4,3 (E3) / −4,5 (E4) điểm, gap −0,6/−0,4 (sig); E4 20k − E3 20k ≈ 0; P2 [0,1,2,11] +12,7, [0,1,2,3] +15,6 → xen kẽ đúng. docs/12 §9.8 |
| G9 | 09/12 | song song với G8 — Giai đoạn 1 (docs/12 §9.7), so với E4 10k s0: lượt 1 P9 `student_grkd_mixed_10k` (ctc_dro, batch trộn, mean, η=3e-4) + P5 `student_kd_bal_10k` (`dro.mode=balanced`); lượt 2 P4 `student_kd_sym1_10k` (`kd.blank_neighbors=1`) + P3 `student_kd_klonly_10k`; input G1, T4 ×2, commit `9ace4ec` | 8,0 h | ? | ~229–237 phút/job | valid vs E4 10k: P9 gap −0,29 nhưng Bắc +0,27, gộp +0,13 (levelling down); P5 gap −0,49, worst −0,08 [−0,18; +0,01], gộp +0,07 [+0,01; +0,13] → không thắng; P4 +2,34 (xoá ↑), `kl_sel` 0,59; P3 ≈ E4 (không tiết kiệm). docs/12 §9.8 |
| G10 | 10/12, tài khoản khác (gói `build/upload_g10`: notebook dữ liệu + G10 có kiểm tra manifest so với C0, dataset checkpoint thầy + `student_kd_20k_s0`) | Giai đoạn 2: lượt 1 `student_kd_20k` s1 (`runtime.time_budget_hours=10`) + `student_hard_20k` s1; lượt 2 chạy nốt `student_kd_20k` s0 từ bước 18 513 (`last/` của G8); T4 ×2, commit `9ace4ec` | train 03:15–12:35 UTC (~9,3 h), phiên ~9,5 h | ? | E4 s1 8 h 37 phút (best 19 500), E3 s1 5 h 03 phút (best 18 500), E4 s0 nốt 41 phút ("resumed at step 18513", best 20 000) | valid (1 898 câu trùng G8): E4 20k 28,98/29,01, E3 20k 29,25/29,03 (s0/s1). E4−E3 gộp s0 −0,26 [−0,47; −0,05], s1 −0,02, TB 2 seed −0,14 [−0,34; +0,05]; nhiễu seed E3 −0,22 → KD ≈ chỉ nhãn; gap/worst ns. E4 20k s0 − 10k gap −0,23 ns (bản dừng sớm −0,44). docs/12 §9.10 |
| G11 | 11/12, tài khoản khác (gói `build/upload_g11`) | chấm test `--final` một lần: `student_kd_20k` s0/s1, `student_hard_20k` s0/s1; input output dữ liệu + output G10 + dataset `vieaccentasr-kd-e3-20k-s0-g11` (không gắn dataset checkpoint cũ), T4 ×1 | ? | ? | ~1,5 phút/run | kiểm tra chéo `student_kd_20k_s0` valid 0,289848 = đã lưu. Test: E4 20k 28,03/28,07, E3 20k 28,38/28,34; E4−E3 TB 2 seed −0,31 [−0,50; −0,12] (mỗi seed sig), worst −0,34 [−0,67; +0,01], gap ns; 20k−10k gap −0,88 (E4)/−0,64 (E3) sig; trò 20k − thầy gap +2,23 (10k: +3,1). docs/12 §9.11 |
| G12 | 11/12, tài khoản phụ (gói `build/upload_g12`) | LR và năng lực, 10k bước s0 so với E3/E4 10k của G4: lượt 1 `student_hard_lr2e4_10k` + `student_hard_lr3e4_10k`; lượt 2 `student_hard_6l_10k` (`[1,3,5,7,9,11]`, 51,9 M, 1,82×) + `student_kd_lr2e4_10k`; chấm valid và benchmark; chẩn đoán `student_hard_20k_s1`, `student_kd_20k_s1`; input dữ liệu + dataset ckpt + output G10, T4 ×2, commit `9ace4ec` | train 05:08–12:02 UTC ~6,9 h (lượt 1 ~2,6 h, lượt 2 ~4,2 h) + chấm/benchmark | ? | lr2e-4 154 phút, lr3e-4 157 phút, 6 lớp 190 phút (19 phút/1k bước), KD lr2e-4 253 phút; đỉnh bộ nhớ 4,68–5,03 GB | valid (so với E3 10k 33,56): lr2e-4 29,25 (−4,31, = E3 20k: +0,00 [−0,14; +0,14]); **lr3e-4 27,51** (−6,05; gap −0,82 sig; tốt hơn E3 20k −1,73, E4 20k −1,47); KD lr2e-4 29,27 (− E4 10k −4,48; − E3 lr2e-4 +0,02 ns); 6 lớp 22,94 (−10,63, gap −1,05 sig; − lr3e-4 −4,58, gap ns). LR là nút thắt chính; grad ổn định ở 3e-4. **Chẩn đoán lỗi**: `input_run` chỉ tìm `outputs/<run>/best`, thầy trong dataset ckpt nằm ở gốc → đã sửa notebook mẫu. docs/12 §9.13 |
| G12L | 11/12, tài khoản phụ, song song G12 (gói `build/upload_g12l`) | giải mã có LM 3-gram KN (`vieasr_kd.ngram`, chỉ text train) + pyctcdecode, lưới α∈{0,3; 0,5; 0,8} × β∈{0; 1; 2}, beam 50, chỉ valid: `teacher_ctc_dro_s0`, `student_hard_20k_s1`, `student_kd_20k_s1` (`vieasr_kd.lm_sweep`, kiểm tra chéo WER tham lam); T4 ×1 | ~1 h (mô hình 1–3,5 phút/run, giải mã 80–147 s/điểm lưới × 27, 4 tiến trình) | ? | lần 1: cài `kenlm` lỗi build trên Kaggle → bỏ KenLM, chấm ARPA bằng Python (`fe29418`); kiểm tra chéo tham lam khớp cả 3 run | valid: thầy 16,64 → 11,30, E3 20k s1 29,03 → 17,50, E4 20k s1 29,01 → 17,17 (LM tốt nhất; giữa lưới α 0,5 β 1: 11,33/17,83/17,85); gap giảm −0,87/−1,49/−1,84 (sig); trò E4 + LM − thầy tham lam +0,53 [+0,27; +0,83]; E4−E3 với LM: +0,02 ở giữa lưới, −0,34 sig ở α 0,8 β 2. docs/12 §9.12 |
| G13 | 11/12, tài khoản phụ (gói `build/upload_g13`) | sau G12 (LR là nút thắt), so với E3 lr 3e-4 10k (27,51): lượt 1 `student_kd_lr3e4_10k` (KD ở LR tốt) + `student_hard_lr3e4_20k` (học lâu hơn ở LR tốt); lượt 2 `student_hard_lr5e4_10k` (trần LR) + `student_hard_6l_lr3e4_10k` (năng lực ở LR tốt); chẩn đoán `student_hard_20k_s1`, `student_kd_20k_s1`, `student_hard_lr3e4_10k_s0`; input dữ liệu + ckpt + G10 + G12, T4 ×2, commit `b3a296f` | train 13:36–22:26 UTC ~8,8 h (lượt 1 ~5,3 h, lượt 2 ~3,4 h) + chấm/benchmark/chẩn đoán, tổng ~9,5 h | ? | KD lr3e-4 248 phút, lr3e-4 20k 321 phút, lr5e-4 149 phút, 6 lớp lr3e-4 205 phút; grad hữu hạn | valid (so với E3 lr3e-4 10k 27,51): lr5e-4 10k 25,72 (−1,79); **lr3e-4 20k 25,34** (−2,17, gap −0,54 sig; − E4 20k −3,64); KD lr3e-4 10k 27,28 (−0,23 [−0,43; −0,03], gap ns); 6 lớp lr3e-4 20,57 (− thầy +3,94, gap +1,00 sig). Chẩn đoán chạy được: E3 lr3e-4 10k train 20,57 → phần kém thầy 38% không khớp, 62% tổng quát hoá. docs/12 §9.14 |
| G14 | 13/12, **tài khoản chính** (`push_session.py g14 --after g1`) | KD ghép cặp với chỉ nhãn G13 (chỉ khác `kd.enabled`), một lượt: `student_kd_lr3e4_20k` (lr 3e-4, 20k, `runtime.time_budget_hours=10.0`; cặp `student_hard_lr3e4_20k_s0`, cấu hình đề xuất) + `student_kd_lr5e4_10k` (cặp `student_hard_lr5e4_10k_s0`); input dữ liệu + G1, T4 ×2, commit `9997376` | train 09:44–18:00 UTC ~8,3 h (KD 20k 496 phút, KD lr5e-4 10k 251 phút) + chấm/benchmark | ? | đỉnh bộ nhớ 5,03 GB; một bước tràn fp16 (17 780) được GradScaler bỏ qua | valid: **KD lr3e-4 20k 24,17** (− E3 cùng cấu hình −1,17 [−1,39; −0,95], worst −0,97 sig, gap ns); KD lr5e-4 10k 25,18 (− E3 −0,54 sig). Khai báo trước: lượt test cuối chấm cặp E3/E4 lr 3e-4 20k, tham lam + LM. docs/12 §9.15 |
| G15 | 16/12, tài khoản chính (notebook viết tay `build/kaggle/g15`, push bằng CLI, chạy ngay) | **lượt test cuối, chấm một lần** như đã khai báo ở G14: `student_hard_lr3e4_20k_s0` (dataset riêng tư `vieaccentasr-kd-g13-hard-lr3e4-20k`, `best/` G13) và `student_kd_lr3e4_20k_s0` (output G14). Mỗi run: lưới LM α∈{0,5; 0,8; 1,1; 1,4} × β∈{1; 2; 3; 4} chỉ trên valid (kiểm tra chéo WER tham lam đã lưu), chọn WER valid thấp nhất; test tham lam `evaluate --final`; test LM ở α, β đã chọn (`lm_sweep --final`, kiểm tra chéo phần tham lam). Commit `cb49728` | ~1,1 h (valid 2 × 16 điểm lưới, khoảng 25 phút/run; test khoảng 7 phút) | ? | α, β chọn trên valid: chỉ nhãn a0.8_b4 (valid 25,34 → 16,09), KD a0.8_b3 (24,17 → 15,24); mọi kiểm tra chéo khớp | test: chỉ nhãn 24,62 / LM 15,00; **KD 23,22 / LM 13,94**; KD − chỉ nhãn −1,40 [−1,62; −1,18] (tham lam), −1,06 [−1,22; −0,88] (LM); worst −1,32 / −0,94 sig; gap ns. KD + LM − thầy tham lam (15,95) −2,00. docs/12 §9.16 |
| G16 | 16/12, **tài khoản chính** (`push_session.py g16 --after g1`), song song G17 | **chỉ valid** (khai báo trước, không chấm test): một lượt `student_kd_lr3e4_20k` seed 1 (lặp seed cấu hình đề xuất; cặp với `student_hard_lr3e4_20k_s1` ở G17) + `student_grkd_mixed_lr3e4_20k` seed 0 (GR-KD E7 ở lr mới: chỉ khác `student_kd_lr3e4_20k_s0` ở `dro.*` = ctc_dro, signal ctc, mean, step 3e-4); cả hai `runtime.time_budget_hours=10.0`; input dữ liệu + G1, T4 ×2, commit `06c6951` | xong 17/12 | ? | đủ 20k bước cả hai, grad hữu hạn | valid: KD s1 24,06 (− chỉ nhãn s1 −1,27 [−1,48; −1,06]; trung bình hai seed −1,22, worst −1,03 sig, gap ns); GR-KD 24,24 (− KD s0 +0,07, gap/worst ns). docs/12 §9.17 |
| G17 | 16/12, **tài khoản chính** (`push_session.py g17 --after g1`), song song G16 | **chỉ valid** (khai báo trước): lượt 1 `student_hard_lr3e4_20k` seed 1 + `student_hard_lr3e4_10k_specA` (`model.mask_time_prob=0.25`); lượt 2 `student_hard_lr3e4_10k_specB` (A + `model.mask_feature_prob=0.1`, `mask_feature_length=64`). SpecAugment so với `student_hard_lr3e4_10k_s0` (G12, 27,51), chỉ khác khoá che; thắng theo §7 thì chỉ ghi hướng phát triển, không chạy lại 20k. Input dữ liệu + G1, T4 ×2, commit `06c6951` | xong 17/12 | ? | đủ bước; chỉ nhãn s1 có một bước tràn fp16 được GradScaler bỏ qua | valid: chỉ nhãn lr3e-4 20k s1 25,33 (s0 25,34); SpecAugment A 28,51 (+0,99 sig), B 28,60 (+1,08 sig) so với 27,51 → điều chuẩn mạnh hơn làm tệ đi, không chạy 20k. docs/12 §9.17 |
| G18 | sau khi quota tài khoản phụ sang tuần mới (gói `build/upload_g18`, notebook viết tay) | **test, chấm một lần** (khai báo trước): (1) B0 chấm lại phải ra 0,1750 ± 0,001 (G6; bài báo ViMD 17,47) không thì dừng; (2) thầy `teacher_ctc_dro_s0` + LM 3-gram: lưới α∈{0,3; 0,5; 0,8; 1,1} × β∈{0; 1; 2; 3} chỉ trên valid (kiểm tra chéo WER tham lam 0,1664), chọn WER valid thấp nhất, test tham lam phải ra 0,1595 ± 0,001, rồi test LM một lần ở α, β đã chọn; (3) mô hình ngoài zero-shot, tham lam, chỉ test, không dùng để chọn cấu hình (`vieasr_kd.eval_external`): Zipformer-30M-RNNT-6000h (sherpa-onnx, CPU), ChunkFormer-CTC-large-vie, PhoWhisper tiny/base/small/medium/large (gated, secret `HF_TOKEN`), Whisper large-v3; RTF CPU 4 luồng cho Zipformer, ChunkFormer, PhoWhisper tiny/base. Loại PhoASR (huấn luyện trên ViMD). Input dữ liệu + dataset ckpt, T4 ×1, commit `a07cec4` | xong 17/12 | ? | B0 17,50 và thầy 15,95 khớp; 8/8 mô hình ngoài ok | test: thầy + LM (α 0,8 β 3) 10,17; Zipformer-30M 7,28 (gap 2,53), ChunkFormer 11,77, PhoWhisper tiny/base/small/medium/large 23,57/18,53/14,09/11,35/11,34, Whisper large-v3 18,28; trò KD − PhoWhisper-tiny −0,33 ns, gap −7,14 sig. docs/12 §9.18 |
| G19a | sau khi quota **tài khoản chính** sang tuần mới (`push_session.py g19a --after g1`), song song G19b | **chỉ valid** (khai báo trước 17/12, không chấm test). So sánh phương pháp KD đã công bố ở cấu hình đề xuất (lr 3e-4, 20k bước, `runtime.time_budget_hours=10.0`, seed 0), mỗi run chỉ khác `student_kd_lr3e4_20k_s0` (G14) ở `kd.*`: `student_kd_hinton_lr3e4_20k` = KL mọi khung, τ 2, α_ctc 0,5, không đặc trưng (Hinton 2015 §4.1; baseline "KL-div" của Tian 2022); `student_kd_hilmes_lr3e4_20k` = chọn khung đối xứng n=2, τ 1, α_ctc 0 (không CTC), không đặc trưng (Hilmes 2025 §3.2.1, §5.2). So với E4 (G14, 24,17) và E3 (G13, 25,34) bằng bootstrap ghép cặp trên valid, quy tắc §7; đây là so sánh giữa các phương pháp, không phải ablation một yếu tố. Input dữ liệu + G1, T4 ×2, commit `d9232f2` | xong | ~8 h | đủ 20k bước, grad hữu hạn, không chạm ngân sách | valid: Hinton **26,18** (so E4 +2,00 [+1,81; +2,19]; so E3 **+0,83 [+0,61; +1,06]**, kém hơn chỉ nhãn); Hilmes **28,81** (so E3 +3,47 [+3,22; +3,74]). Khoảng cách vùng không khác. Bootstrap `kaggle_out/G19/bootstrap_g19.txt` |
| G19b | như G19a, song song | **chỉ valid** (khai báo trước 17/12): `student_kd_carl_lr3e4_20k` = CARL đầy đủ (Tian 2022): giai đoạn 1 chỉ 1 − cos ở đầu ra encoder trong 3 300 bước (≈ 1/6, như 10/60 epoch TED-LIUM), giai đoạn 2 = 0,5 CTC + 0,5 KL-BE + 0,5 CTC(lm_head thầy ∘ h_trò) + 0,5 KL-BE(lm_head thầy ∘ h_trò); không Conv1d vì cùng chiều 768; γ, λ, α không được bài báo công bố nên đặt bằng nhau. `student_kd_feat_lr3e4_20k` = chỉ đặc trưng (cosine 4 cặp lớp + 0,5 CTC; kiểu FitNets, không phải DistilHuBERT tiền huấn luyện). So sánh như G19a. Commit `d9232f2` | xong | ~8 h | đủ 20k bước, grad hữu hạn, không chạm ngân sách; CARL ghi giai đoạn 1 tới bước 3 300, giai đoạn 2 có carl_ctc/carl_kl | valid: CARL đầy đủ **24,09** (so E4 −0,08 [−0,24; +0,07]; so E3 −1,25 [−1,45; −1,03]); chỉ đặc trưng **23,63** (so E4 **−0,54 [−0,72; −0,35]**, vùng Trung −0,42 [−0,76; −0,08]; so E3 −1,71 [−1,91; −1,49]); khoảng cách vùng không khác. Một seed, chọn trong 4 phương pháp |
| G20 | 17/12, **tài khoản phụ** (gói `build/upload_g20`), input chỉ dữ liệu | **chỉ valid** (khai báo trước): thầy E2 theo công thức ViMD (EMNLP 2024, Phụ lục C Bảng 12: 15 epoch, lr 1e-4): `teacher_ctc_dro_lr1e4_15ep` và `teacher_ctc_dro_lr2e4_15ep`, cả hai 13 700 bước (81 h ÷ 320 s/bước ≈ 911 bước/epoch); chỉ khác `teacher_ctc_dro_s0` (G1) ở `optim.lr`, `optim.max_steps`. Quy tắc: chọn thầy có WER valid thấp nhất; nếu không thầy nào < 0,1664 thì **không chạy G21** và ghi "15 epoch không giúp". T4 ×2, commit `d9232f2` | xong 17/12 | ~7 h | đủ 13 700 bước cả hai, grad hữu hạn, không chạm ngân sách | valid: lr 1e-4 **14,41**, lr 2e-4 **14,16** (thầy G1 16,64). Ghép cặp với thầy G1: −2,23 [−2,41; −2,03] và −2,48 [−2,70; −2,25]; vùng kém nhất (Trung) −2,55 và −2,65; khoảng cách vùng −0,55 [−0,98; −0,10] và −0,39 [−0,89; +0,12]. lr 2e-4 so với 1e-4: −0,26 [−0,40; −0,12]. **Chọn `teacher_ctc_dro_lr2e4_15ep_s0` cho G21** (theo quy tắc). Bootstrap `kaggle_out/G20/bootstrap_g20.txt` |
| G21 | sau G20, **tài khoản phụ** (gói `build/upload_g21`, `TEACHER_RUN = teacher_ctc_dro_lr2e4_15ep_s0`, run `student_hard_lr3e4_20k_t2`, `student_kd_lr3e4_20k_t2`), input dữ liệu + output G20 | **chỉ valid** (khai báo trước 17/12): `student_hard_lr3e4_20k` và `student_kd_lr3e4_20k` (cùng cấu hình G13/G14) khởi tạo và chưng cất từ thầy mới, seed 0, `runtime.time_budget_hours=10.0`. So sánh: E4 với E3 cùng thầy mới (KD còn lợi không khi thầy mạnh hơn); E3/E4 thầy mới với E3/E4 thầy cũ (hiệu ứng thầy, gồm cả khởi tạo). Không chấm test | xong 18/12 | E3 ~4,9 h, E4 ~7,7 h | đủ 20k bước, grad hữu hạn, không chạm ngân sách; `init_from` là thầy G20 lr 2e-4 | valid: E3_t2 **24,56**, E4_t2 **23,43**. KD so với chỉ nhãn (cùng thầy mới) **−1,13 [−1,33; −0,92]**, vùng Trung −0,86 [−1,25; −0,46], khoảng cách vùng không khác. Thầy mới so với thầy cũ: E3 −0,78 [−0,95; −0,60], E4 −0,74 [−0,93; −0,54]. Khoảng cách trò–thầy rộng ra (E4_t2 − thầy mới +9,28, trước là +7,53). Bootstrap `kaggle_out/G21/bootstrap_g21.txt` |
| G22 | 18/12, **tài khoản phụ** (gói `build/upload_g22`), input dữ liệu + dataset ckpt (thầy cũ) + output G20 (thầy mới) | **chỉ valid** (khai báo trước 18/12, không chấm test): `student_kd_feat_lr3e4_20k` seed 1 (thầy cũ; chỉ khác run G19 seed 0 ở seed) và `student_kd_feat_lr3e4_20k_t2` seed 0 (thầy G20 qua `model.init_from`; chỉ khác `student_kd_lr3e4_20k_t2` (G21) ở `kd.w_logit=0`); `runtime.time_budget_hours=10.0`. So sánh: feat s1 với E4 s1 (G16) và E3 s1 (G17); trung bình hai seed feat với E4; feat_t2 với E4_t2 và E3_t2 (G21). Quy tắc §7; nếu feat thắng E4 ở cả hai seed thì ghi "lặp lại ở hai seed" (chỉ valid), không chấm test. Commit `d9232f2` | xong 19/12 | ~8,5 h | đủ 20k bước, không chạm ngân sách; mỗi run đúng một bước tràn fp16 (15 080; 19 140) được GradScaler bỏ qua như G14; `init_from` đúng thầy | valid: feat s1 **23,77** (so E4 s1 −0,30 [−0,49; −0,13], vùng Trung −0,38 [−0,73; −0,04]); trung bình hai seed so E4 **−0,42 [−0,59; −0,25]**, vùng Trung −0,40 [−0,70; −0,12], khoảng cách +0,04 n.s.; feat thầy mới **23,07** (so E4 thầy mới −0,36 [−0,52; −0,19], vùng Trung −0,65 [−0,95; −0,34], khoảng cách −0,43 [−0,83; +0,00]). Theo §7 chỉ đặc trưng thắng E4 cả chất lượng lẫn nhóm kém nhất, lặp lại ở hai seed và hai thầy (chỉ valid). Bootstrap `kaggle_out/G22/bootstrap_g22.txt` |
| G23-int8 | 19/12, **tài khoản chính**, notebook CPU `build/kaggle/int8` (push bằng CLI, chạy ngay, không tốn quota GPU); input: prepare-vimd, output G14, G19b, G1 | **chỉ valid** (khai báo trước 19/12, không chấm test). Lượng tử hoá động INT8 (lớp Linear) có làm giảm độ chính xác và có làm giọng Trung kém đi nhiều hơn không. Mỗi run chấm valid trên CPU hai lần, FP32 và INT8, cùng thiết bị: `student_kd_lr3e4_20k_s0` (E4 cuối), `student_kd_feat_lr3e4_20k_s0`, `teacher_ctc_dro_s0` (E2). Phân tích: bootstrap ghép cặp theo người nói INT8 − FP32 cho WER gộp, từng vùng và khoảng cách vùng; quy tắc §7 (INT8 "không làm hại" nếu CI của WER gộp và khoảng cách chứa 0 hoặc nằm dưới 0). Kiểm tra chéo: FP32 CPU phải gần WER đã lưu (GPU fp16), lệch ≤ 0,002. | INT8 − FP32 (valid, CPU, ghép cặp): E4 +0,72 [+0,60; +0,83], Trung +0,95, khoảng cách +0,37 [+0,09; +0,65]; chỉ đặc trưng +1,12 [+1,00; +1,25], khoảng cách +0,19 (không có ý nghĩa); thầy E2 +0,47 [+0,32; +0,60], khoảng cách +0,54 [+0,19; +0,89]. INT8 làm hại có ý nghĩa ở mọi mô hình; ở E4 và E2 hại giọng Trung nhiều nhất (khoảng cách rộng ra). Sau INT8, chỉ đặc trưng ≈ E4 (−0,11 [−0,31; +0,07]). Kiểm tra chéo FP32 CPU khớp GPU fp16 (≤ 0,0001). `kaggle_out/G23int8/bootstrap_int8.txt`. |
| G23 | sau khi kiểm quota **tài khoản chính** (`push_session.py g23 --teacher-run teacher_ctc_dro_lr2e4_15ep_s0`, thêm dataset riêng tư `vieaccentasr-kd-g20-teacher-lr2e4` chứa `best/` thầy G20; ô kiểm tra dừng nếu thầy không đúng), T4 ×2, khoảng 10–11 h | **chỉ valid** (khai báo trước 19/12, không chấm test). Trò 6 lớp [1,3,5,7,9,11], lr 3e-4, 20k bước, thầy mới: `student_kd_feat_6l_lr3e4_20k_t2` (chỉ chưng cất đặc trưng, `kd.w_logit=0`) và `student_hard_6l_lr3e4_20k_t2` (chỉ nhãn). Mỗi run chỉ khác run 4 lớp tương ứng (G22 `student_kd_feat_lr3e4_20k_t2_s0`, G21 `student_hard_lr3e4_20k_t2_s0`) ở tên, `student_keep_layers`, đường dẫn thầy (cùng checkpoint) và ngân sách 11 h. So sánh: (i) KD 6 lớp − chỉ nhãn 6 lớp (KD còn lợi khi trò lớn hơn không); (ii) 6 lớp − 4 lớp cho từng phương pháp (lợi ích của năng lực); (iii) khoảng cách trò–thầy. Bootstrap ghép cặp theo người nói, quy tắc §7. | Đủ 20k bước, không chạm ngân sách, grad hữu hạn. Trò 6 lớp (51,9M tham số, INT8 75,3 MB, nhỏ hơn thầy 1,82 lần): chỉ đặc trưng 17,86 (Bắc 15,27 / Trung 20,57 / Nam 18,52, khoảng cách 5,30), chỉ nhãn 19,15. KD − chỉ nhãn −1,29 [−1,48; −1,11], Trung −1,35, khoảng cách −0,16 (không có ý nghĩa). 6 lớp − 4 lớp: −5,21 (KD), −5,41 (chỉ nhãn), khoảng cách không đổi. Cách thầy mới: +3,71 (4 lớp +8,92). `kaggle_out/G23/bootstrap_g23.txt`. |

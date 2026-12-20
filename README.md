# VieAccentASR-KD

Group-robust knowledge distillation cho ASR tiếng Việt đa phương ngữ. Mục tiêu: nén một mô hình wav2vec2
tiếng Việt thành student nhỏ hơn, đồng thời **không để khoảng cách WER giữa giọng Bắc / Trung / Nam rộng ra**.

Dữ liệu: [ViMD](https://huggingface.co/datasets/nguyendv02/ViMD_Dataset) (102.6 h, 63 tỉnh, nhãn `region`).
Teacher khởi đầu: [`nguyenvulebinh/wav2vec2-base-vietnamese-250h`](https://huggingface.co/nguyenvulebinh/wav2vec2-base-vietnamese-250h).
Cơ chế trọng số nhóm: [CTC-DRO](https://arxiv.org/abs/2502.01777) (code gốc Apache-2.0, xem `NOTICE.md`).

Kế hoạch nghiên cứu: `../docs/09_vieaccentasr_kd_research_plan.md`; kế hoạch triển khai: `../docs/10_vieaccentasr_kd_kaggle_repo_plan.md`.

## Thí nghiệm

| ID | Config | Nội dung | Trả lời |
|---|---|---|---|
| B0 | `evaluate --model <250h>` | teacher zero-shot | mốc tham chiếu |
| E0 | `teacher_erm.yaml` | fine-tune ERM, batch trộn nhóm đóng gói theo thời lượng | RQ1 |
| E1 | `teacher_naive_dro.yaml` | group DRO (Sagawa): batch cố định số câu, loss trung bình nhóm | RQ2 |
| E2 | `teacher_ctc_dro.yaml` | CTC-DRO: batch một nhóm, cân bằng thời lượng + cập nhật có smoothing | RQ1–2 |
| E3 | `student_hard.yaml` | student 4 lớp, chỉ CTC | mốc dưới |
| E4 | `student_kd.yaml` | KD chuẩn kiểu CARL (logit KL + blank elimination + feature cosine) | RQ3 |
| E5 | `student_grkd.yaml` | GR-KD: trọng số CTC-DRO áp lên loss KD tổng hợp | RQ4–5 |

Ablation trên E5 (chỉ đổi config): `batching.sampler=fixed` (bỏ length-matched batching),
`dro.smoothing=0`, `dro.group_reduction=mean`; E4 biến thể `kd.w_feature=0` (chỉ logit) / `kd.w_logit=0`
(chỉ feature). Sweep: `dro.step_size`, `dro.smoothing`, `kd.temperature`.

## Cài đặt (local)

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest            # 67 test (unit + smoke end-to-end), chạy CPU, không cần tải model/dữ liệu
```

## Chạy pipeline

```bash
# 1) Dữ liệu (CPU). Thử nhanh 1 shard; bỏ --max-shards để chạy toàn bộ (~6.5 GB đầu ra)
python -m vieasr_kd.data.prepare_vimd --out data/vimd16k --splits test --max-shards 1
python scripts/eda.py --manifest data/vimd16k/manifest.csv --out reports/eda \
    --vocab nguyenvulebinh/wav2vec2-base-vietnamese-250h

# 2) Teacher
python -m vieasr_kd.evaluate --model nguyenvulebinh/wav2vec2-base-vietnamese-250h --split valid --out outputs/b0_zeroshot
python -m vieasr_kd.train --config configs/teacher_erm.yaml --set seed=0
python -m vieasr_kd.train --config configs/teacher_naive_dro.yaml --set seed=0
python -m vieasr_kd.train --config configs/teacher_ctc_dro.yaml --set seed=0      # lặp lại seed=1,2

# 3) Student (teacher = checkpoint tốt nhất của E2)
export TEACHER_CKPT=outputs/teacher_ctc_dro_s0/best
python -m vieasr_kd.train --config configs/student_hard.yaml --set seed=0
python -m vieasr_kd.train --config configs/student_kd.yaml   --set seed=0
python -m vieasr_kd.train --config configs/student_grkd.yaml --set seed=0

# 4) Đánh giá trên valid + đo hiệu năng; tổng hợp
python -m vieasr_kd.evaluate --run outputs/student_grkd_s0 --split valid
python -m vieasr_kd.benchmark --run outputs/student_grkd_s0 --devices cuda cpu --quantize int8
python scripts/aggregate_results.py --runs outputs/*/ --split valid --out reports/results \
    --compare student_grkd student_kd
python scripts/error_analysis.py --runs outputs/teacher_ctc_dro_s0 outputs/student_kd_s0 outputs/student_grkd_s0 \
    --split valid --out reports/errors

# 5) Chỉ ở bước cuối cùng: chấm test một lần
python -m vieasr_kd.evaluate --run outputs/student_grkd_s0 --split test --final
```

Smoke test nhanh trên CPU (model tí hon, không tải gì): thêm `--set debug=true model.teacher_name=__tiny__`.

## Chạy trên Kaggle

1. **Dữ liệu (một lần, CPU — không tốn quota GPU):** `kaggle kernels push -p kaggle/prepare_data` (notebook riêng tư
   `<user>/vieaccentasr-kd-prepare-vimd`). Output `vimd-16k/` được các session GPU gắn trực tiếp qua `kernel_sources`.
2. **Huấn luyện (GPU T4×2):** mỗi session là một notebook riêng, đẩy bằng
   `python kaggle/push_session.py g1 --jobs teacher_ctc_dro:seed=0 teacher_erm:seed=0 --b0`
   (mỗi GPU một job, chạy song song). Đường dẫn dữ liệu được tự dò qua `manifest.csv` dưới `/kaggle/input`. CLI không
   chọn được T4×2: lần chạy tự động dừng ngay ở chốt `REQUIRE_GPUS`, rồi mở notebook trên web → *GPU T4 x2* →
   *Save & Run All*.
3. **Student:** `--after g1` gắn output session đã train `teacher_ctc_dro_s0` — notebook tự đặt `TEACHER_CKPT`.
4. **Chạy tiếp khi hết giờ:** mỗi job tự lưu `last/` và thoát sau `runtime.time_budget_hours` (8.5 h). Đẩy session mới
   với cùng `--jobs` và `--after <session cũ>` — notebook tự thêm `runtime.resume_from`.
5. Repo public nên không cần secret. Ghim `--commit <SHA>` để tái lập; SHA được ghi vào `run_meta.json`.

Theo dõi và tải kết quả: `kaggle kernels status <user>/vieaccentasr-kd-g1`,
`kaggle kernels output <user>/vieaccentasr-kd-g1 -p outputs/`.

## Demo web và bộ kiểm thử thực tế (Nội dung 6)

- `demo/app.py` (Gradio): thu âm/tải tệp → văn bản từ teacher và student (FP32 mặc định, INT8 tuỳ chọn), RTF, WER nếu có câu tham chiếu, form
  đánh giá 1–5; audio chỉ lưu khi người dùng đồng ý. Chạy: `pip install -e ".[demo]" && python demo/app.py`.
  Đưa lên HF Space private: `demo/README.md`.
- `fieldtest/`: 60 câu đọc, phiếu đồng ý (Luật 91/2025/QH15), quy trình thu âm, phiếu khảo sát.
  `scripts/build_field_manifest.py` → `python -m vieasr_kd.evaluate --run <run> --split field --data-root data/field16k`.
- Lịch chạy Kaggle theo mức ưu tiên: `kaggle/RUNBOOK.md`. `aggregate_results.py --latex` xuất bảng cho báo cáo.

## Cấu trúc

```text
configs/            base.yaml + một file cho mỗi thí nghiệm (chỉ ghi phần khác base)
src/vieasr_kd/
  config.py         base <- experiment <- debug <- `--set`; khoá lạ bị từ chối; tự dò đường dẫn Kaggle
  data/             prepare_vimd (parquet -> FLAC 16k), text (chuẩn hoá NFC), dataset, samplers
  models/           teacher (load, blank = pad id), student (giữ một số lớp của teacher)
  losses/           kd (CTC/KL/feature theo từng câu), group_dro (ERM / group DRO / CTC-DRO)
  train.py          một entry point cho mọi thí nghiệm; AMP, grad accumulation, resume, time budget
  evaluate.py       giải mã greedy, WER/CER theo nhóm, chỉ số fairness, bootstrap theo speaker
  metrics.py, benchmark.py
scripts/            eda, aggregate_results (bảng + Pareto + paired bootstrap), error_analysis
kaggle/             notebook launcher + kernel-metadata
tests/              unit + smoke test end-to-end
```

Mỗi run: `outputs/<experiment>_s<seed>/` gồm `config.yaml`, `run_meta.json` (commit, phiên bản thư viện, GPU),
`train_log.jsonl` (loss, lr, trọng số nhóm `q` theo step, kết quả valid), `best/`, `last/`, `eval/`, `efficiency.json`.

## Các quyết định đã kiểm chứng

- **CTC blank = `pad_token_id` (109)**, không phải 0 như mặc định của `DROCTCLoss` gốc.
- **Không truyền `attention_mask`**: feature extractor dạng group-norm của wav2vec2-base được thiết kế để
  nhận input pad 0; mỗi câu được chuẩn hoá zero-mean/unit-variance trước khi pad (giống processor).
- **Audio ViMD trộn 44.1 kHz stereo và 48 kHz mono** → downmix + resample (soxr HQ) về 16 kHz.
- **Chuẩn hoá text NFC + lowercase + bỏ dấu câu**, dùng chung cho nhãn và chấm WER; vocab teacher phủ 100%
  ký tự ViMD.
- **CTC-DRO khớp code gốc**: test so sánh với bản chép nguyên văn thuật toán (sai khác < 1e-15). Batch chứa
  **một nhóm**, các batch cân bằng tổng thời lượng; trọng số cập nhật khi mọi nhóm đã xuất hiện.
- **Group DRO baseline (E1)** theo paper CTC-DRO: batch cố định số câu, trộn nhóm, loss trung bình nhóm.
- Trọng số nhóm tính trên loss **thô** của từng câu (đúng thang mà step size của CTC-DRO được hiệu chỉnh);
  scalar để backprop được chia cho tổng số frame của batch để độ lớn không phụ thuộc độ dài.
- **Chọn checkpoint giống nhau cho mọi phương pháp**: worst-group WER trên valid. Test chỉ chấm với `--final`.
- Student giữ lớp `[2, 5, 8, 11]` của teacher (giữ lớp cuối để `lm_head` khớp biểu diễn), cùng tokenizer
  và frame rate với teacher.

## Hạn chế đã biết

- Đo trên CPU 4 luồng, audio 10 s: teacher 94.5 M tham số, 360 MB, RTF 0.122; student 4 lớp 37.8 M tham số,
  144 MB (61.7 MB INT8), RTF 0.073. Student nhỏ hơn ~2.5× về tham số nhưng chỉ nhanh hơn ~1.7× trên CPU,
  vì CNN front-end có chi phí cố định; INT8 dynamic chỉ lượng tử hoá lớp `Linear`.
- Loss KD tổng hợp lớn hơn loss CTC của teacher nhiều lần, nên cùng `dro.step_size` thì `q` dao động mạnh
  hơn ở GR-KD → cần sweep `step_size` cho E5.
- `torch.ao.quantization.quantize_dynamic` đã bị đánh dấu deprecated (vẫn chạy trên torch 2.12).
- Teacher 250h được pretrain trên YouTube + VLSP; không kiểm chứng được trùng lặp audio với ViMD. Mọi
  phương pháp xuất phát từ cùng checkpoint nên so sánh tương đối không bị ảnh hưởng.
- Bộ nhớ: batch đánh giá mặc định 240 s audio phù hợp GPU 16 GB; trên CPU ít RAM, giảm `eval.batch_seconds`.

Giấy phép dữ liệu/model và ghi công: `NOTICE.md`.

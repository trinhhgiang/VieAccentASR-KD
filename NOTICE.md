# Third-party code, data and models

## Code
- `src/vieasr_kd/losses/group_dro.py` (mode `ctc_dro`) and `src/vieasr_kd/data/samplers.py`
  (`GroupDurationBatchSampler`) adapt `ctc_dro.py` and `duration_batch_sampler.py` from
  https://github.com/Bartelds/ctc-dro — Copyright the CTC-DRO authors, Apache License 2.0
  (full text: `licenses/ctc-dro_Apache-2.0.txt`). Changes: loss-agnostic weighting (any per-utterance loss,
  used for group-robust KD), log-space update with identical results, checkpointable state, per-epoch
  reshuffling of the precomputed batches, no ESPnet dependency. `tests/test_group_dro.py` checks the
  group weights against a statement-by-statement transcription of the original algorithm.

## Data — not distributed with this repository
- ViMD (`nguyendv02/ViMD_Dataset`, Nguyen et al., EMNLP 2024) — **CC-BY-NC-ND-4.0**. The 16 kHz conversion
  produced by `prepare_vimd.py` is a derivative: keep it private (e.g. a private Kaggle dataset) and use it for
  non-commercial research only.

## Models — not distributed with this repository
- `nguyenvulebinh/wav2vec2-base-vietnamese-250h` — the model card states CC BY-NC 4.0 while the repository
  ships a CC-BY-NC-SA-4.0 license file. Treat checkpoints fine-tuned or distilled from it as non-commercial
  and share-alike; do not publish them without checking the terms.

## Citations
- Nguyen et al. Multi-Dialect Vietnamese: Task, Dataset, Baseline Models and Challenges. EMNLP 2024. arXiv:2410.03458
- Bartelds et al. CTC-DRO: Robust Optimization for Reducing Language Disparities in Speech Recognition.
  ICLR 2026. arXiv:2502.01777
- Sagawa et al. Distributionally Robust Neural Networks for Group Shifts. ICLR 2020. arXiv:1911.08731
- Tian et al. Knowledge Distillation for CTC-based Speech Recognition via Consistent Acoustic Representation
  Learning (CARL). Interspeech 2022.

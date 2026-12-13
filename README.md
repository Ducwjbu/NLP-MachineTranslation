# English–Vietnamese Neural Machine Translation

Course project for **Natural Language Processing** at VNU University of Engineering and Technology (VNU-UET), Hanoi.
*Tiếng Việt: xem [README_vi.md](README_vi.md).*

The project covers two English↔Vietnamese translation tasks:

1. **Transformer from scratch** on general-domain data (IWSLT'15 En–Vi).
2. **Medical-domain translation** by LoRA fine-tuning of a small pre-trained LLM (Qwen3-1.7B) on VLSP 2025 data.

All systems are evaluated with **BLEU, chrF, TER, METEOR and COMET**.

## Results

### Task 1 — Transformer from scratch (IWSLT'15, beam size 3)

| Direction | BLEU ↑ | chrF ↑ | TER ↓ | METEOR ↑ | COMET ↑ |
|-----------|-------:|-------:|------:|---------:|--------:|
| EN → VI   | 28.95  | 47.41  | 51.70 | 57.38    | 74.79   |
| VI → EN   | 24.45  | 47.04  | 59.65 | 56.36    | 71.92   |

Greedy vs. beam search (EN → VI): BLEU 28.21 → 28.95, COMET 73.63 → 74.79.

### Task 2 — Medical-domain LoRA fine-tuning of Qwen3-1.7B (3,000-pair test set)

| Direction | BLEU ↑ | chrF ↑ | TER ↓ | METEOR ↑ | COMET ↑ |
|-----------|-------:|-------:|------:|---------:|--------:|
| EN → VI   | 41.90  | 57.33  | 48.85 | 62.91    | 0.8539  |
| VI → EN   | 32.75  | 55.73  | 62.63 | 62.15    | 0.8205  |

## Method

### Task 1 — Transformer from scratch
- **Data cleaning:** length and length-ratio filtering, de-duplication, language checks (regex + `langdetect`); kept ~128,068 of 133,317 sentence pairs (~96%).
- **Tokenisation:** SentencePiece BPE, ~16K vocabulary.
- **Model:** 4-layer encoder–decoder, d_model 256, 4 heads, FFN 1024.
- **Training:** Adam with a Noam-style warmup learning-rate schedule in the initial run (training was later resumed from a checkpoint with a constant learning rate of 1e-4), dropout 0.3, weight decay, label smoothing 0.1, gradient clipping (L2 norm 1.0), padded batches with attention masks.
- **Decoding:** greedy and beam search; beam size 3 gave the best BLEU/COMET.

### Task 2 — Medical-domain fine-tuning
- **Data:** VLSP 2025 medical MT, ~344,426 En–Vi pairs after noise, duplicate and length filtering; 3,000-pair test set.
- **Model:** Qwen3-1.7B, 4-bit quantised, fine-tuned with LoRA (rank 32) using Unsloth.
- **Three-stage schedule:**
  1. 2,000 steps, batch size 64 (both directions);
  2. 2,000 further steps with dropout 0.05;
  3. 1,000 steps per direction, trained separately.
- **Observations:** meaning is well preserved, especially VI → EN; long or highly technical medical phrases remain the main source of errors.

## Repository structure

```
NLP/
├── Bai1/                 # Task 1: Transformer from scratch
│   ├── Data_Processing/  # IWSLT'15 cleaning
│   ├── Training/         # EN→VI and VI→EN training
│   └── Testing/          # evaluation
└── Bai2/                 # Task 2: medical-domain fine-tuning
    ├── Data_Processing/
    ├── Training/
    ├── Validation/
    └── Testing/
```

## How to run

The notebooks are written for **Kaggle** (GPU).

1. Create a Kaggle notebook and upload the `.ipynb` file you want to run.
2. Attach the datasets:
   - [IWSLT'15 English–Vietnamese](https://www.kaggle.com/datasets/tuannguyenvananh/iwslt15-englishvietnamese) (Task 1)
   - VLSP 2025 Medical MT (Task 2)
3. Run the notebooks in order: data processing → training → testing.

## Team

- Trịnh Trung Đức
- Nguyễn Đoàn Hoài Thương
- Nguyễn Thị Thanh Tuyền

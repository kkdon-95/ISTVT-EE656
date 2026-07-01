# ISTVT: Interpretable Spatial-Temporal Video Transformer for Deepfake Detection

Implementation and evaluation of **ISTVT** (Zhao et al., *IEEE TIFS*, 2023) — a
transformer-based deepfake detector with built-in interpretability. This project
implements the model, trains it on FaceForensics++, generates attention heatmaps,
analyzes its cross-dataset generalization, and closes the generalization gap through
mixed-dataset fine-tuning.

---
## Final Trained Model

Download the trained model(.pth file) from
[Google Drive](https://drive.google.com/file/d/1n5v8MIs0sgf_0knEytRh-3cqPGKsu_Ah/view?usp=sharing)

## Headline Results

| Model | FF++ AUROC | Celeb-DF AUROC |
|---|---|---|
| Original (FF++ only) | 99.64% | 62.18% |
| **Fine-tuned (mixed)** | **99.80%** | **97.32%** |

Mixed fine-tuning closed the cross-dataset gap (Celeb-DF 62% → 97%) **without**
degrading FaceForensics++ performance.

Full generalization sweep (fine-tuned model, video-level AUROC):

| Test set | AUROC | Setting |
|---|---|---|
| FF++ Deepfakes | 99.80% | trained method |
| FF++ FaceSwap | ~80% | cross-method |
| FF++ NeuralTextures | 81.82% | cross-method (hardest FF++) |
| Celeb-DF v2 | 97.32% | cross-dataset (fine-tuned on) |
| DFDC | 60.41% | cross-dataset (fully unseen) |

---

## Repository Structure

### Core model & training
| File | Purpose |
|---|---|
| `model.py` | Full ISTVT architecture (Xception entry flow + decomposed spatial-temporal transformer). |
| `dataset.py` | `FFSequenceDataset` — loads `<root>/<split>/<real\|fake>/<video>/<idx>.npy` sequences. |
| `train.py` | Training / fine-tuning. Balanced sampler, weighted loss, pure-numpy AUROC, best-by-AUROC checkpointing, weights-only resume for fine-tuning. |
| `evaluate.py` | Sequence- and video-level **accuracy** on a test split. |
| `auroc.py` | Sequence- and video-level **AUROC** (pure-numpy Mann-Whitney; no sklearn dependency). |
| `visualize.py` | Interpretability heatmaps (gradient-weighted attention rollout, Algorithm 1). |
| `download.py` | FaceForensics++ download helper. |

### Preprocessing (one per data source / purpose)
| File | Purpose |
|---|---|
| `preprocess_ff_lightning.py` | **Main FF++ training data.** Builds dense balanced sequences using the official FF++ train/val/test splits. |
| `preprocess_celebdf.py` | Celeb-DF v2 → sequences. |
| `preprocess_mixed.py` | **Mixed FF++ + Celeb-DF** fine-tuning set (both datasets in both classes; parallelized GPU preprocessing). |
| `preprocess_dfdc.py` | DFDC cross-test (reads `metadata.json` labels; all-to-test). |
| `preprocess_ff_xtest.py` | FF++ cross-method cross-test (FaceSwap / NeuralTextures / Face2Face; all-to-test). |

### Trained models
| File | Description |
|---|---|
| First download the model from drive file and then put it into folder named as  director 'models/finetuned_model_mixed.pth'
| `models/finetuned_model_mixed.pth` | Fine-tuned model (FF++ + Celeb-DF mixed).Final Model. |

### Documentation & outputs
| File | Description |
|---|---|
| `istvt_report.pdf` / `.tex` | Full project report (method, results, problems & fixes, future work). |
| `ISTVT_PROJECT_SUMMARY.txt` | Plain-text summary of all stages and metrics. |
| `heatmaps/` | Spatial + temporal attention heatmaps (3 fake, 3 real). |
| `requirements.txt` | Python dependencies. |

---

## Data Layout (expected by `dataset.py`)

```
<root>/
  train/  real/<video>/0000.npy ...   fake/<video>/0000.npy ...
  val/    real/...                     fake/...
  test/   real/...                     fake/...
```
Each `.npy` is one 6-frame sequence of shape `(6, 300, 300, 3)`, uint8.
**Label convention: 0 = FAKE, 1 = REAL.**

---

## How to Reproduce

### 1. Install
```bash
pip install -r requirements.txt
```

### 2. Preprocess FF++ training data
```bash
python preprocess_ff_lightning.py --ff_root ff --out seqs --methods Deepfakes --splits ff/splits
```

### 3. Train
```bash
python train.py --data seqs --out experiments \
  --epochs 9 --batch_size 16 --accum_steps 2 --workers 8 --lr 1e-4
```

### 4. Evaluate (accuracy + AUROC)
```bash
python evaluate.py --data seqs --ckpt experiments/best.pth --split test
python auroc.py    --data seqs --ckpt experiments/best.pth --split test
```

### 5. Heatmaps
```bash
SEQ=$(ls -d seqs/test/fake/*/ | head -1)0000.npy
python visualize.py --ckpt experiments/best.pth --seq "$SEQ" --out heatmap_fake.png
```

### 6. Mixed fine-tuning (closes the generalization gap)
```bash
python preprocess_mixed.py --ff_root ffpp --celeb_root celebdf_raw \
  --out mixed_seqs --ff_n 500 --celeb_n 500

python train.py --data mixed_seqs --out experiments_mixed \
  --epochs 6 --batch_size 16 --accum_steps 2 --workers 12 --lr 5e-5 \
  --resume experiments/best.pth
```

### 7. Cross-dataset tests
```bash
# Celeb-DF
python evaluate.py --data celebdf_seqs --ckpt experiments_mixed/best.pth --split test
python auroc.py    --data celebdf_seqs --ckpt experiments_mixed/best.pth --split test
# DFDC
python preprocess_dfdc.py --root dfdc_raw --out dfdc_seqs --max_per_class 77
python auroc.py --data dfdc_seqs --ckpt experiments_mixed/best.pth --split test
```

---

## Key Configuration

| Setting | Value | Note |
|---|---|---|
| Sequence length `T` | 6 | frames per clip |
| Face crop | 300×300 | nose-centered, 1.25× |
| Sampling | stride 2, max 120 frames | dense ≈ 10 seqs/video |
| Transformer blocks | 12 | `--depth 12` |
| Batch / accum | 16 / 2 | effective 32 (batch 32 OOMs on 40 GB) |
| LR (train / fine-tune) | 1e-4 / 5e-5 | warmup 2 + cosine |
| GPU | A100 40 GB | TF32 + AMP enabled |

---

## Notes

- **AUROC is the primary metric** (threshold-independent). `auroc.py` is used because a
  numpy/sklearn binary mismatch breaks `sklearn.roc_auc_score` in this environment.
- **Cross-test AUROC below 50%** indicates a label-orientation flip, **not** corrupt data
  (a useless model scores ≈50%); the true value is `100 − reported`.
- Splits are **video-level** (all sequences of a video stay in one split) to prevent
  data leakage and keep test results honest.
- The **mixed fine-tuning** is this project's extension beyond the original paper, which
  documents the generalization gap but does not close it here.

---

## Reference
Zhao et al., "ISTVT: Interpretable Spatial-Temporal Video Transformer for Deepfake
Detection," *IEEE Transactions on Information Forensics and Security*, vol. 18, 2023.

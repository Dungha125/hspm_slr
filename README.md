# HSPM-SLR

**Skeleton-based Sign Language Recognition** with Hierarchical Motion Modeling, Bi-Mamba Temporal Modeling, and Contrastive Pretraining.

Standalone research project — not coupled to any prior training pipeline.

## Architecture

```
Skeleton [T, J, C]
  → Hierarchical Partition (body, left hand, right hand, face)
  → Motion Encoding (position + velocity + acceleration)
  → Branch Encoders (Transformer or GCN)
  → Cross-Branch Fusion
  → Bi-Mamba Temporal Module (forward + backward scan)
  → Contrastive Projection Head
  → Classification Head
```

## Requirements

- Python 3.11
- CUDA GPU recommended (single-GPU training supported)
- Miniconda3

```powershell
conda create -n hspm python=3.11 -y
# PowerShell: conda activate may need hook first:
& "C:\Users\<user>\miniconda3\shell\condabin\conda-hook.ps1"
conda activate hspm
pip install -r requirements.txt
```

**Windows:** Do not install `mamba-ssm` from pip (build fails). The project uses a **fallback temporal mixer** automatically.

**Linux + CUDA** (real Mamba):

```bash
pip install -r requirements-linux-gpu.txt
```

## Project layout

```
hspm_slr/
├── configs/          # YAML configs (default, wlasl, msasl)
├── datasets/         # loaders + augmentations
├── models/           # full PyTorch model
├── trainers/         # pretrain + finetune
├── utils/            # metrics, losses, EMA, viz
├── scripts/          # skeleton extraction
├── train.py          # classification / fine-tuning
├── pretrain.py       # contrastive pretraining
├── evaluate.py       # metrics + plots
├── infer.py          # single-file inference
├── checkpoints/
└── logs/
```

## Data format

Skeleton files: `*.npy` with shape `[T, J, C]` (e.g. `[120, 67, 3]`).

CSV columns: `video`, `label` (configurable).

Default **67-joint** layout:

| Part        | Indices   | Count |
|-------------|-----------|-------|
| Left hand   | 0–20      | 21    |
| Right hand  | 21–41     | 21    |
| Face        | 42–56     | 15    |
| Body        | 57–66     | 10    |

WLASL (143 joints) and custom layouts are configured in `configs/*.yaml`.

## Quick start

### 1. Extract skeletons from video

```bash
python scripts/extract_skeletons.py \
  --csv data/labels.csv \
  --video-root data/videos \
  --out data/skeletons \
  --num-joints 67 \
  --num-frames 120
```

### 2. Contrastive pretraining

```bash
python pretrain.py --config configs/default.yaml
```

### 3. Fine-tune / train classifier

```bash
python train.py --config configs/default.yaml --pretrained checkpoints/best.pt
```

### 4. Evaluate

```bash
python evaluate.py --config configs/default.yaml --checkpoint checkpoints/best.pt --out-dir logs/eval
```

### 5. Inference

```bash
python infer.py --config configs/default.yaml --checkpoint checkpoints/best.pt --input sample.npy
```

## WLASL / MS-ASL

```bash
# WLASL (143 joints) — set paths in configs/wlasl.yaml
python scripts/extract_skeletons.py --csv ... --num-joints 143 ...
python pretrain.py --config configs/wlasl.yaml
python train.py --config configs/wlasl.yaml

# MS-ASL (67 joints)
python train.py --config configs/msasl.yaml
```

## Training features

- Mixed precision (AMP)
- Gradient clipping & accumulation
- Cosine LR + warmup
- EMA weights
- Checkpoint resume (`--resume checkpoints/epoch_10.pt`)
- Early stopping
- W&B logging (`logging.use_wandb: true` in config)

## Long-tail options

In `configs/default.yaml` → `long_tail`:

- `loss`: `ce` | `focal` | `class_balanced` | `logit_adjust`
- Prototype memory bank + proto logits fusion
- Supervised contrastive pretraining

## Ablations (config switches)

| Switch | Key |
|--------|-----|
| Transformer vs GCN branch encoder | `model.encoder_type` |
| Mamba depth | `model.mamba_layers` |
| Disable motion PVA | `model.use_motion_pva: false` |
| Branch width | `model.d_branch` |
| Self-supervised only pretrain | `pretrain.self_supervised: true` |

## Metrics

- Top-1 / Top-5 accuracy
- Macro-F1
- Confusion matrix (saved by `evaluate.py`)
- t-SNE embedding plot

## Citation

If you use this codebase in research, please cite your project paper and acknowledge `mamba-ssm`, MediaPipe Holistic, and dataset licenses (WLASL, MS-ASL).

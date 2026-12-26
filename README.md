# Multi-Scale Solar Filament Instance Segmentation

Deep learning pipeline for solar filament instance segmentation in full-disk H-alpha imagery using a custom three-stage Hybrid Task Cascade (HTC), ResNet-50 + FPN, semantic supervision, multi-scale test-time augmentation, and score-weighted mask fusion.

## Pipeline Structure

```text
Solar-Filament-Segmentation/
├── README.md
├── requirements.txt
├── configs/
│   ├── base_htc.yaml
│   └── tta_fusion.yaml
├── docs/
│   └── architecture.md
├── notebooks/
│   ├── 01_mask_rcnn_r101_baseline.ipynb
│   ├── 02_htc_resnet50_baseline.ipynb
│   └── 03_htc_tta_mask_fusion.ipynb
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   └── infer_fusion.py
└── src/
    ├── data.py
    ├── model.py
    ├── metrics.py
    ├── fusion.py
    └── export.py
```

1. **Dataset Preparation & Mask R-CNN Baseline (`01_mask_rcnn_r101_baseline.ipynb`)**
   - Explores MAGFiLO 1.0 H-alpha imagery and COCO-style annotations: 1,154 records, 8,199 annotations, and 707 unique JPEG images.
   - Handles polygon and RLE masks, crowd annotations, and grayscale image preprocessing.
   - Uses source-image grouping for leakage-aware validation splitting (`seed=42`, `val_frac=0.20`).
   - Establishes a Mask R-CNN ResNet-101 baseline with validation PQ of **0.2869**.

2. **Custom Hybrid Task Cascade (`02_htc_resnet50_baseline.ipynb`)**
   - Implements a three-stage HTC architecture with ResNet-50 + FPN and cascade IoU thresholds of `0.5`, `0.6`, and `0.7`.
   - Incorporates COCO-initialized ROI heads, elongated anchor ratios, semantic segmentation supervision, and inter-stage mask information flow.
   - Uses AdamW, mixed precision, cosine learning-rate scheduling, warmup, and gradient clipping.
   - Achieves a reported validation PQ of **0.4049** (SQ: 0.6579, RQ: 0.6155).

3. **Multi-Scale TTA & Instance-Level Mask Fusion (`03_htc_tta_mask_fusion.ipynb`)**
   - Performs **8 inference passes per image** across resolutions of `1024`, `1280`, and `1536`, using horizontal and vertical flip augmentations.
   - Restores predictions to the original image coordinates and associates instances using mask IoU.
   - Applies confidence-weighted pixel voting, duplicate control, and winner-take-all overlap resolution.
   - Selects confidence thresholds using validation PQ.
   - Achieves a reported validation PQ of **0.4183** (SQ: 0.6668, RQ: 0.6273).

## Results

| **Experiment** | **Validation PQ** | **SQ** | **RQ** |
|---|---:|---:|---:|
| Mask R-CNN ResNet-101 | 0.2869 | — | — |
| HTC ResNet-50 | 0.4049 | 0.6579 | 0.6155 |
| HTC + Multi-Scale TTA + Mask Fusion | **0.4183** | **0.6668** | **0.6273** |

### Test Prediction Verification

| **Check** | **Result** |
|---|---:|
| Test images covered | 180 / 180 |
| Exported instance rows | 1,159 |
| Overlapping pixels | 0 |
| CSV round-trip consistency | Verified |

## Setup

```bash
git clone https://github.com/abdullah1934/Solar-Filament-Segmentation.git
cd Solar-Filament-Segmentation
pip install -r requirements.txt
```

Run the notebooks sequentially (`01` → `02` → `03`) to explore the complete experimental workflow.

Python scripts for training, evaluation, and multi-scale inference are provided in `scripts/`. Dataset files, model checkpoints, intermediate caches, and generated submission artifacts are excluded from the repository.

## Implementation Notes

- Validation splitting is performed at the source-image level to reduce leakage between training and validation records.
- The training script saves the latest checkpoint and training history; validation evaluation is handled separately.
- The reported HTC baseline and TTA fusion results involve different experimental checkpoints, so the comparison is not a strictly controlled same-checkpoint ablation.
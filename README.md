# Multi-Scale Instance Segmentation of Solar Filaments Using Hybrid Task Cascade

An end-to-end deep learning pipeline for automated solar filament segmentation in full-disk H-alpha imagery using a custom three-stage **Hybrid Task Cascade (HTC)** architecture. This project explores domain-adapted instance segmentation, multi-scale inference, test-time augmentation, and score-weighted mask fusion to improve the delineation of thin, curved, and potentially overlapping solar filaments.

---

## Overview

Solar filaments are elongated structures of relatively cool, dense plasma suspended in the solar atmosphere by magnetic fields. Their identification and accurate delineation are important for studying solar activity, monitoring filament evolution, and understanding solar eruptive phenomena.

Automated segmentation of these structures presents several challenges:

- **Elongated geometry:** Filaments are often thin, curved, and irregularly shaped, making them difficult to detect using conventional object detection approaches.
- **Complex morphology:** Filaments can exhibit varying sizes, orientations, shapes, and spatial distributions.
- **Fine boundary delineation:** Accurate segmentation requires preserving narrow structures and intricate boundaries.
- **Instance separation:** Multiple filament structures may occur within the same solar image, requiring instance-level rather than purely semantic segmentation.

This project investigates a multi-stage instance segmentation framework based on **Hybrid Task Cascade (HTC)**, combining progressive bounding-box refinement, mask information flow, and semantic segmentation supervision.

The final inference pipeline further explores multi-scale predictions, horizontal and vertical flip augmentation, and instance-level mask fusion to improve segmentation consistency.

The implementation uses a pure PyTorch/torchvision-based pipeline, with custom components for cascade refinement, mask information flow, semantic supervision, evaluation, and prediction fusion.

## Key Contributions

### 1. Leakage-Aware Dataset Preparation

A validation strategy based on source-image grouping rather than individual annotation records.

- Groups records using normalized `source_filename.lower()` identifiers.
- Uses a reproducible split with `seed=42` and `val_frac=0.20`.
- Prevents duplicate or re-annotated versions of the same source image from appearing across training and validation sets.
- Handles polygon and RLE segmentation annotations.
- Filters crowd annotations and normalizes segmentation representations.

### 2. Domain-Adapted Hybrid Task Cascade

A custom three-stage cascade architecture designed to improve instance segmentation of thin and elongated solar structures.

- Three cascade stages with progressively increasing IoU thresholds: `0.5`, `0.6`, and `0.7`.
- Stage-specific loss weights of `1.0`, `0.5`, and `0.25`.
- ResNet-50 backbone with Feature Pyramid Network (FPN).
- COCO-initialized bounding-box and mask heads.
- Elongated anchor aspect ratios ranging from `0.25` to `4.0`.
- Semantic segmentation supervision with foreground weighting.
- Sequential mask information flow between cascade stages.

### 3. Multi-Scale Test-Time Augmentation

Inference across multiple image resolutions and geometric transformations to capture filament structures at different spatial scales.

- Three inference resolutions: `1024`, `1280`, and `1536`.
- Four flip configurations at the primary scale: identity, horizontal, vertical, and horizontal + vertical.
- Two flip configurations at the remaining scales.
- Predictions are transformed back into the original `2048 × 2048` image coordinate system before fusion.

### 4. Instance-Level Mask Fusion

A post-processing framework that combines predictions from multiple inference passes.

- Groups corresponding detections using mask IoU.
- Uses score-weighted pixel voting to construct fused instance masks.
- Restricts duplicate detections from the same inference pass within a cluster.
- Applies winner-take-all conflict resolution to ensure disjoint instance masks.
- Performs validation-based score threshold selection.

### 5. Prediction Integrity and Export Verification

The final export pipeline includes structural and consistency checks:

- Unique instance identifiers.
- Complete image-level prediction coverage.
- ASCII Run-Length Encoding (RLE) decoding.
- Zero pixel overlap between exported instance masks.
- CSV serialization and round-trip consistency checks.

---

## Methodology

The project follows a three-stage experimental workflow, progressing from baseline evaluation to cascade-based segmentation and finally multi-scale inference with mask fusion.

### Stage 1: Mask R-CNN Baseline and Dataset Analysis

**Notebook:** `notebooks/01_mask_rcnn_r101_baseline.ipynb`

The initial experiment establishes a baseline using Mask R-CNN with a ResNet-101 backbone.

The dataset is audited and prepared before model training and evaluation.

Dataset statistics:

| Dataset characteristic  | Value |
| ----------------------- | ----: |
| COCO annotation records | 1,154 |
| Total annotations       | 8,199 |
| Unique JPEG images      |   707 |
| Validation fraction     |   20% |
| Random seed             |    42 |

Key implementation details:

- Annotation inspection and dataset consistency checks.
- Filtering of `iscrowd` instances.
- Normalization of polygon and RLE segmentation formats.
- Source-image-based grouping to avoid data leakage.
- Baseline instance segmentation and validation evaluation.

**Baseline result:**

| Metric               |  Value |
| -------------------- | -----: |
| Validation PQ        | 0.2869 |
| Evaluation threshold |   0.25 |
| True Positives       |  1,180 |
| False Positives      |  2,246 |
| False Negatives      |    634 |

This experiment provides a reference point for evaluating the improvements introduced by the subsequent HTC architecture.

### Stage 2: Hybrid Task Cascade Architecture

**Notebook:** `notebooks/02_htc_resnet50_baseline.ipynb`

The second experiment introduces a custom three-stage Hybrid Task Cascade implementation.

Unlike conventional single-stage instance segmentation, HTC progressively refines object localization and mask predictions through multiple cascade stages.

**Architecture configuration:**

| Component                   | Configuration                            |
| --------------------------- | ---------------------------------------- |
| Backbone                    | ResNet-50                                |
| Feature extractor           | Feature Pyramid Network                  |
| Architecture                | Hybrid Task Cascade                      |
| Cascade stages              | 3                                        |
| Bounding-box IoU thresholds | 0.5 / 0.6 / 0.7                          |
| Stage loss weights          | 1.0 / 0.5 / 0.25                         |
| Initialization              | COCO-pretrained detection and mask heads |
| Anchor aspect ratios        | 0.25, 0.5, 1.0, 2.0, 4.0                 |
| Semantic foreground weight  | 3.0                                      |
| Mask information flow       | Enabled                                  |

**Domain-specific adaptations**

Solar filaments have geometric characteristics that differ considerably from conventional object detection datasets.

To address these characteristics, the implementation incorporates:

- Grayscale-to-three-channel input normalization.
- Polygon rasterization at training resolution.
- Elongated anchor configurations to accommodate thin structures.
- Semantic segmentation supervision to provide additional foreground guidance.
- Sequential mask information flow across cascade stages.

**Training strategy**

The training pipeline incorporates:

- AdamW optimizer.
- Mixed-precision training.
- Cosine learning-rate scheduling with warmup.
- Gradient clipping.
- Model checkpointing using `last.pt` and `best.pt`.
- Training history logging through `history.csv`.

**HTC baseline result:**

| Metric                    |  Value |
| ------------------------- | -----: |
| Validation PQ             | 0.4049 |
| Evaluation threshold      |   0.35 |
| Selected epoch            |      9 |
| Segmentation Quality (SQ) | 0.6579 |
| Recognition Quality (RQ)  | 0.6155 |
| True Positives            |  1,098 |
| False Positives           |    656 |
| False Negatives           |    716 |

The HTC architecture improves the baseline validation PQ from `0.2869` to `0.4049`, demonstrating the potential of multi-stage refinement and domain-specific architectural adaptations for solar filament segmentation.

### Stage 3: Multi-Scale TTA and Mask Fusion

**Notebook:** `notebooks/03_htc_tta_mask_fusion.ipynb`

The final stage investigates whether combining predictions from multiple scales and geometric transformations can further improve segmentation quality.

Instead of relying on a single forward pass, the model performs inference across multiple resolutions and image orientations.

**Inference configuration:**

| Image resolution | Flip configurations                                   |
| ---------------- | ----------------------------------------------------- |
| 1024 × 1024      | Identity, horizontal, vertical, horizontal + vertical |
| 1280 × 1280      | Identity, horizontal                                  |
| 1536 × 1536      | Identity, horizontal                                  |

This produces eight inference passes per image.

The resulting predictions are mapped back to the original `2048 × 2048` coordinate system before fusion.

**Mask fusion pipeline**

1. **Coordinate restoration:** Predictions from flipped images are transformed back into their original spatial orientation.
2. **Mask alignment:** Predictions from different inference resolutions are mapped to the original image dimensions.
3. **Detection grouping:** Corresponding instances are grouped using mask IoU greater than `0.5`.
4. **Duplicate control:** At most one detection from each inference pass is retained within an instance cluster.
5. **Score-weighted voting:** Instance masks are combined using confidence-weighted pixel-level voting.
6. **Overlap resolution:** Winner-take-all conflict resolution assigns overlapping pixels to the most suitable instance.
7. **Threshold selection:** Confidence thresholds are evaluated using validation PQ.

The objective is to combine complementary predictions while reducing duplicate instances and maintaining spatial consistency.

**HTC + TTA fusion result:**

| Metric                    |  Value |
| ------------------------- | -----: |
| Validation PQ             | 0.4183 |
| Evaluation threshold      |   0.50 |
| Segmentation Quality (SQ) | 0.6668 |
| Recognition Quality (RQ)  | 0.6273 |
| True Positives            |  1,063 |
| False Positives           |    512 |
| False Negatives           |    751 |

The multi-scale TTA and mask fusion pipeline achieves a validation PQ of `0.4183`, compared with `0.4049` for the HTC baseline.

---

## Experimental Results

The following table summarizes the progression across the three experiments.

| Experiment                          | Validation PQ |         SQ |         RQ |
| ----------------------------------- | ------------: | ---------: | ---------: |
| Mask R-CNN R101 Baseline            |        0.2869 |          — |          — |
| HTC ResNet-50 Baseline              |        0.4049 |     0.6579 |     0.6155 |
| HTC + Multi-Scale TTA + Mask Fusion |    **0.4183** | **0.6668** | **0.6273** |

\<details>
\<summary>\<strong>Detailed detection statistics\</strong>\</summary>

| Experiment       |    TP |    FP |  FN |
| ---------------- | ----: | ----: | --: |
| Mask R-CNN R101  | 1,180 | 2,246 | 634 |
| HTC Baseline     | 1,098 |   656 | 716 |
| HTC + TTA Fusion | 1,063 |   512 | 751 |

\</details>

### Key Observations

- **Improved segmentation quality:** The HTC architecture increases validation PQ from `0.2869` to `0.4049` compared with the Mask R-CNN baseline.
- **Improved recognition quality:** Multi-stage cascade refinement and semantic supervision contribute to stronger instance-level predictions.
- **Benefits of multi-scale inference:** Combining predictions from different resolutions and orientations further increases validation PQ to `0.4183`.
- **Reduced false positives:** The final fusion pipeline reduces false positives from `656` to `512` compared with the HTC baseline.
- **Instance consistency:** The overlap-resolution mechanism ensures that exported instance masks remain disjoint.

The final fusion experiment represents an absolute PQ improvement of `0.0134` over the HTC baseline.

---

## Test Prediction Verification

The final inference and export pipeline was evaluated for prediction integrity across the test images.

| Verification               |    Result |
| -------------------------- | --------: |
| Test images covered        | 180 / 180 |
| Exported instance rows     |     1,159 |
| Overlapping pixels         |         0 |
| Mask encoding              | ASCII RLE |
| CSV round-trip consistency |  Verified |

These checks ensure that the generated predictions satisfy the expected structural and serialization requirements.

**Note:** Prediction integrity checks are separate from segmentation accuracy measurements. Zero mask overlap verifies output consistency, not ground-truth segmentation correctness.

---

## Repository Structure

```text
Solar-Filament-Segmentation/
│
├── configs/
│   ├── base_htc.yaml
│   └── tta_fusion.yaml
│
├── docs/
│   └── architecture.md
│
├── notebooks/
│   ├── 01_mask_rcnn_r101_baseline.ipynb
│   ├── 02_htc_resnet50_baseline.ipynb
│   └── 03_htc_tta_mask_fusion.ipynb
│
├── reports/
│   └── figures/
│       └── curves.png
│
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   └── infer_fusion.py
│
├── src/
│   ├── data.py
│   ├── model.py
│   ├── metrics.py
│   ├── fusion.py
│   └── export.py
│
├── requirements.txt
├── .gitattributes
├── .gitignore
└── README.md
```

### Code Organization

| Directory / File   | Description                                      |
| ------------------ | ------------------------------------------------ |
| `configs/`         | Model training and inference configurations      |
| `docs/`            | Architecture documentation                       |
| `notebooks/`       | Sequential experimental notebooks                |
| `reports/figures/` | Training and evaluation visualizations           |
| `scripts/`         | Training, evaluation, and inference entry points |
| `src/data.py`      | Dataset loading and annotation processing        |
| `src/model.py`     | HTC model implementation                         |
| `src/metrics.py`   | Evaluation metrics and PQ computation            |
| `src/fusion.py`    | Multi-scale inference and mask fusion            |
| `src/export.py`    | Prediction serialization and export validation   |

---

## Installation

Clone the repository:

```bash
git clone https://github.com/abdullah1934/Solar-Filament-Segmentation.git

cd Solar-Filament-Segmentation
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

For GPU acceleration, install a PyTorch and torchvision combination compatible with your CUDA environment.

---

## Dataset

This project uses **MAGFiLO 1.0**, a dataset of H-alpha solar imagery and corresponding solar filament annotations.

The dataset is expected to provide:

- Solar H-alpha images.
- COCO-style annotation records.
- Polygon and/or RLE segmentation annotations.
- Source image filenames for grouping and leakage-aware splitting.

The dataset is not included in this repository.

Organize the downloaded dataset according to the expected paths used by the training and inference scripts.

---

## Running the Experiments

The project can be reproduced through the three experimental notebooks or through the Python scripts.

### 1. Mask R-CNN Baseline

Open and execute:

```text
notebooks/01_mask_rcnn_r101_baseline.ipynb
```

This notebook performs dataset inspection, split auditing, baseline model experimentation, and validation evaluation.

### 2. HTC Model Training

Execute:

```text
notebooks/02_htc_resnet50_baseline.ipynb
```

Alternatively, use the training script:

```bash
python scripts/train.py \
    --config configs/base_htc.yaml \
    --ann-path /path/to/annotations.json \
    --images-dir /path/to/train_images
```

### 3. Model Evaluation

Evaluate a trained checkpoint using:

```bash
python scripts/evaluate.py \
    --config configs/base_htc.yaml \
    --ckpt /path/to/best.pt \
    --ann-path /path/to/annotations.json \
    --images-dir /path/to/train_images
```

### 4. Multi-Scale Inference and Mask Fusion

Execute:

```text
notebooks/03_htc_tta_mask_fusion.ipynb
```

Or use the inference script:

```bash
python scripts/infer_fusion.py \
    --config configs/tta_fusion.yaml \
    --model-config configs/base_htc.yaml \
    --ckpt /path/to/best.pt \
    --test-dir /path/to/test_images \
    --out-csv submission.csv
```

**Note:** The command-line examples assume the scripts expose the listed arguments. Check the corresponding `--help` output if your local implementation uses different argument names.

---

## Reproducibility and Implementation Notes

Several implementation decisions are important for understanding and reproducing the experiments.

**Leakage-aware validation:** The split is performed at the source-image level rather than the annotation-record level. This is particularly important when multiple annotation records or re-annotated versions originate from the same JPEG image.

**Explicit inference parameters:** The `infer_pass` implementation accepts scale and batch-size parameters directly, avoiding unintended changes to global configuration state during multi-pass inference.

**Checkpoint provenance:** The HTC baseline result corresponds to the epoch-9 checkpoint. The TTA fusion experiment also evaluated an epoch-12 checkpoint with a selection PQ of `0.4028`, alongside the epoch-9 baseline run (`0.4049`). These are separate experimental checkpoints and should not be interpreted as a direct controlled comparison of inference strategies using identical weights.

**Artifact management:** Model checkpoints (`.pt`), intermediate prediction caches (`.pkl`), and generated submission artifacts are excluded through `.gitignore` to keep the repository focused on source code, configurations, notebooks, and documentation.

---

## Technologies Used

- **Programming Language:** Python
- **Deep Learning:** PyTorch, Torchvision
- **Computer Vision:** Image processing and instance segmentation
- **Model Architecture:** Mask R-CNN, Hybrid Task Cascade, ResNet-50, ResNet-101, Feature Pyramid Network
- **Training:** AdamW, mixed precision, cosine learning-rate scheduling
- **Inference:** Multi-scale inference, test-time augmentation, mask voting
- **Data Handling:** COCO annotations, polygon masks, RLE encoding
- **Development:** Jupyter Notebook, Git, GitHub

---

## Future Work

Potential directions for further investigation include:

- Ablation studies to quantify the individual contributions of cascade refinement, semantic supervision, and mask information flow.
- Systematic evaluation of different backbone architectures and feature extraction strategies.
- Improved handling of extremely thin and low-contrast filament structures.
- Investigation of alternative instance association and mask fusion strategies.
- Evaluation across different solar observation conditions and datasets.
- Model efficiency improvements for large-scale solar image processing.
- Further analysis of segmentation quality across filament size, shape, and morphology.

---

## Acknowledgements and Dataset Attribution

This project uses the MAGFiLO 1.0 H-alpha solar filament imagery and annotations.

Please refer to the original dataset release and its accompanying documentation for the appropriate dataset citation, attribution, and usage conditions.

The project builds upon established research in instance segmentation, including Mask R-CNN, Feature Pyramid Networks, and Hybrid Task Cascade.

---

##

---

mentation.

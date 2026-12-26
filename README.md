# Multi-Scale Instance Segmentation of Solar Filaments Using Hybrid Task Cascade

Pure PyTorch/torchvision instance segmentation pipeline for full-disk H-alpha solar
filament imagery (`MAGFiLO 1.0`), with leak-free JPEG-grouped validation, multi-scale/flip
test-time fusion, and disjoint-mask export checks.

## Validation Progression (Same Split)
| Stage | Configuration | Val PQ | Thr | TP / FP / FN |
| --- | --- | --- | --- | --- |
| Baseline | Mask R-CNN R101 | 0.2869 | 0.25 | 1180 / 2246 / 634 |
| HTC Base | ResNet-50-FPN (COCO init) | 0.4049 | 0.35 | 1098 / 656 / 716 |
| HTC + TTA Fusion | 1024x4-flip + 1280/1536x2-flip | 0.4183 | 0.50 | 1063 / 512 / 751 |

## Caveats
- Threshold selection and checkpoint choice are tuned on the validation split.
- Final fusion notebook 03 loaded the epoch-12 (0.4028) checkpoint rather than the epoch-9 run (0.4049).
- Checkpoints and dataset files are attached externally rather than committed to Git.

# Architecture Notes

- **Split**: Grouped by `source_filename.lower()` (`seed=42`, `val_frac=0.20`) so duplicate/re-annotated frames do not leak across train and val.
- **Model**: Pure PyTorch/torchvision 3-stage HTC (`IoU 0.5/0.6/0.7`), elongated anchor ratios (`0.25-4.0`), COCO head init, semantic branch (`SEM_FG_W=3.0`), and mask information flow.
- **Fusion**: Flip un-mapping, mask-IoU grouping, score-weighted pixel voting, and disjoint overlap resolution (`resolve_instances`).

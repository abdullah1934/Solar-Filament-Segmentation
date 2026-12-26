import numpy as np
import pandas as pd
from pycocotools import mask as mask_utils
from src.data import segmentation_to_rle

def greedy_match(iou, thr=0.5):
    pairs = np.argwhere(iou > thr)
    if len(pairs) == 0: return 0, 0.0
    vals = iou[pairs[:, 0], pairs[:, 1]]
    used_p, used_g, tp, total = set(), set(), 0, 0.0
    for k in np.argsort(-vals):
        p, g = int(pairs[k, 0]), int(pairs[k, 1])
        if p in used_p or g in used_g: continue
        used_p.add(p); used_g.add(g); tp += 1; total += float(vals[k])
    return tp, total

def build_pq_cache(preds_by_path, records):
    cache = []
    for r in records:
        inst = preds_by_path[r["file_name"]]["inst"]
        gts = [g for g in (segmentation_to_rle(a["segmentation"], r["height"], r["width"]) for a in r["annotations"]) if g is not None]
        scores = np.array([d["score"] for d in inst], dtype=np.float64)
        iou = np.asarray(mask_utils.iou([d["rle"] for d in inst], gts, [0] * len(gts))).reshape(len(inst), len(gts)) if (inst and gts) else np.zeros((len(inst), len(gts)))
        cache.append((scores, iou, len(gts)))
    return cache

def pq_at(cache, thr):
    tp = fp = fn = 0; s_sum = 0.0
    for scores, iou, ng in cache:
        keep = scores >= thr; sub = iou[keep]; npred = sub.shape[0]
        t, s = greedy_match(sub) if (npred and ng) else (0, 0.0)
        tp += t; fp += npred - t; fn += ng - t; s_sum += s
    den = tp + 0.5 * fp + 0.5 * fn
    return {"PQ": s_sum / den if den else 0.0, "SQ": s_sum / tp if tp else 0.0, "RQ": tp / den if den else 0.0,
            "TP": tp, "FP": fp, "FN": fn, "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1)}

def pq_sweep(cache, thr_grid):
    return pd.DataFrame([{"thr": t, **pq_at(cache, t)} for t in thr_grid])

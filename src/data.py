import copy, json, math, os, random
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from pycocotools import mask as mask_utils

IM_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IM_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

def normalize_segmentation(seg, h, w):
    if isinstance(seg, dict):
        s = copy.deepcopy(seg); c = s.get("counts")
        if isinstance(c, list):
            conv = mask_utils.frPyObjects(s, h, w)
            if isinstance(conv, list): conv = mask_utils.merge(conv)
            cnt = conv["counts"]
            return {"size": list(conv["size"]), "counts": cnt.decode("ascii") if isinstance(cnt, bytes) else cnt}
        if isinstance(c, bytes): c = c.decode("ascii")
        return {"size": list(s["size"]), "counts": c}
    if isinstance(seg, list) and seg:
        polys = [seg] if all(isinstance(v, (int, float, np.integer, np.floating)) for v in seg) else seg
        out = []
        for p in polys:
            if not isinstance(p, (list, tuple, np.ndarray)): continue
            v = np.asarray(p).reshape(-1)
            if len(v) >= 6 and len(v) % 2 == 0 and np.isfinite(v).all():
                out.append(v.astype(float).tolist())
        return out
    return []

def segmentation_to_rle(seg, h, w):
    norm = normalize_segmentation(seg, h, w)
    if isinstance(norm, dict):
        c = norm["counts"]
        return {"size": list(norm["size"]), "counts": c.encode("ascii") if isinstance(c, str) else c}
    if norm:
        r = mask_utils.frPyObjects(norm, h, w)
        return mask_utils.merge(r) if isinstance(r, list) else r
    return None

def build_filename_index(images_dir):
    idx = {}
    for root, _, files in os.walk(images_dir):
        for fn in files:
            if Path(fn).suffix.lower() in {".jpg", ".jpeg", ".png"}:
                p = os.path.join(root, fn)
                idx.setdefault(fn.lower(), p); idx.setdefault(Path(fn).stem.lower(), p)
    return idx

def load_split_records(ann_path, images_dir, seed=42, val_frac=0.20):
    with open(ann_path, "r", encoding="utf-8") as f:
        coco = json.load(f)
    img_idx = build_filename_index(images_dir)
    by_img = defaultdict(list)
    for a in coco["annotations"]:
        by_img[str(a.get("image_id"))].append(a)
    records, missing = [], []
    for new_id, info in enumerate(coco["images"], start=1):
        fn = os.path.basename(str(info["file_name"]))
        path = img_idx.get(fn.lower()) or img_idx.get(Path(fn).stem.lower())
        if path is None: missing.append(fn); continue
        h, w = int(info.get("height", 2048)), int(info.get("width", 2048))
        objs = []
        for a in by_img.get(str(info["id"]), []):
            if int(a.get("iscrowd", 0)): continue
            seg = normalize_segmentation(a.get("segmentation", []), h, w)
            if seg: objs.append({"segmentation": seg})
        records.append({"file_name": path, "image_id": new_id, "source_filename": fn, "height": h, "width": w, "annotations": objs})
    if missing: raise FileNotFoundError(f"Missing {len(missing)} images, e.g. {missing[:5]}")
    unique_files = sorted({r["source_filename"].lower() for r in records})
    rng = np.random.RandomState(seed); shuffled = list(unique_files); rng.shuffle(shuffled)
    val_files = set(shuffled[:max(1, int(round(val_frac * len(shuffled))))])
    train_recs = [r for r in records if r["source_filename"].lower() not in val_files]
    val_recs = [r for r in records if r["source_filename"].lower() in val_files]
    return train_recs, val_recs

def prep_gray(gray, min_size=1024, max_size=1333):
    h0, w0 = gray.shape[:2]
    s = min(min_size / min(h0, w0), max_size / max(h0, w0))
    nh, nw = int(round(h0 * s)), int(round(w0 * s))
    g = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(g).float().div_(255.0)[None].repeat(3, 1, 1)
    return ((x - IM_MEAN) / IM_STD).contiguous(), nh, nw

def rasterize_instance(seg, rec_h, rec_w, nh, nw):
    if isinstance(seg, dict):
        c = seg["counts"]
        m = mask_utils.decode({"size": seg["size"], "counts": c.encode("ascii") if isinstance(c, str) else c})
        return (cv2.resize((m * 255).astype(np.uint8), (nw, nh), interpolation=cv2.INTER_AREA) >= 128).astype(np.uint8)
    sx, sy = nw / rec_w, nh / rec_h
    polys = [(np.asarray(p, dtype=float).reshape(-1, 2) * [sx, sy]).reshape(-1).tolist() for p in seg]
    rle = mask_utils.merge(mask_utils.frPyObjects(polys, nh, nw))
    return mask_utils.decode(rle).astype(np.uint8)

def boxes_from_masks(m):
    n, h, w = m.shape
    ay = torch.arange(h)[None].expand(n, h); ax = torch.arange(w)[None].expand(n, w)
    ys, xs = m.any(2), m.any(1)
    y1 = torch.where(ys, ay, torch.full_like(ay, h)).min(1).values
    y2 = torch.where(ys, ay, torch.full_like(ay, -1)).max(1).values
    x1 = torch.where(xs, ax, torch.full_like(ax, w)).min(1).values
    x2 = torch.where(xs, ax, torch.full_like(ax, -1)).max(1).values
    return torch.stack([x1, y1, x2 + 1, y2 + 1], 1).float()

class TrainData(Dataset):
    def __init__(self, records, min_size=1024, max_size=1333, train=True, hflip=True, vflip=True):
        self.records, self.min_size, self.max_size = records, min_size, max_size
        self.train, self.hflip, self.vflip = train, hflip, vflip
    def __len__(self): return len(self.records)
    def __getitem__(self, i):
        r = self.records[i]
        gray = cv2.imread(r["file_name"], cv2.IMREAD_GRAYSCALE)
        if gray is None: raise FileNotFoundError(r["file_name"])
        x, nh, nw = prep_gray(gray, self.min_size, self.max_size)
        ms = [rasterize_instance(a["segmentation"], r["height"], r["width"], nh, nw) for a in r["annotations"]]
        m = torch.from_numpy(np.stack(ms)) if ms else torch.zeros((0, nh, nw), dtype=torch.uint8)
        if m.shape[0]: m = m[m.flatten(1).any(1)]
        if self.train:
            if self.hflip and random.random() < 0.5: x, m = x.flip(-1), m.flip(-1)
            if self.vflip and random.random() < 0.5: x, m = x.flip(-2), m.flip(-2)
            x = x * (1 + 0.15 * (random.random() * 2 - 1)) + 0.15 * (random.random() * 2 - 1)
            x, m = x.contiguous(), m.contiguous()
        boxes = boxes_from_masks(m > 0) if m.shape[0] else torch.zeros((0, 4))
        return x, {"boxes": boxes, "labels": torch.ones(m.shape[0], dtype=torch.long), "masks": m, "meta": {"image_id": r["image_id"]}}

class InferDataFlip(Dataset):
    def __init__(self, paths, flip=(False, False), min_size=1024, max_size=1333):
        self.paths, self.flip, self.min_size, self.max_size = list(paths), flip, min_size, max_size
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        p = self.paths[i]
        gray = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if gray is None: raise FileNotFoundError(p)
        h0, w0 = gray.shape[:2]; fh, fv = self.flip
        if fh: gray = gray[:, ::-1]
        if fv: gray = gray[::-1, :]
        x, nh, nw = prep_gray(np.ascontiguousarray(gray), self.min_size, self.max_size)
        return x, {"path": p, "orig": (h0, w0), "sx": nw / w0, "sy": nh / h0}

def collate(batch):
    imgs, tgs = zip(*batch)
    hp = int(math.ceil(max(i.shape[1] for i in imgs) / 32) * 32)
    wp = int(math.ceil(max(i.shape[2] for i in imgs) / 32) * 32)
    out = imgs[0].new_zeros(len(imgs), 3, hp, wp)
    sizes = []
    for k, img in enumerate(imgs):
        out[k, :, :img.shape[1], :img.shape[2]] = img; sizes.append((img.shape[1], img.shape[2]))
    return out, sizes, list(tgs)

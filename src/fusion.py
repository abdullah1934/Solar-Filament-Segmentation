import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.models.detection.roi_heads import paste_masks_in_image
from pycocotools import mask as mask_utils
from src.data import InferDataFlip, collate

FLIPS = {"id": (False, False), "h": (True, False), "v": (False, True), "hv": (True, True)}

def decode_rle(rle):
    m = mask_utils.decode(rle)
    return np.ascontiguousarray(m[..., 0] if m.ndim == 3 else m)

def to_instances_flip(res, meta, flip, mask_thr=0.5, min_area=20, mask_nms=0.5, max_det=100, chunk=16):
    h0, w0 = meta["orig"]; b, s, p = res["boxes"], res["scores"], res["probs"]; fh, fv = flip
    if b.shape[0] == 0: return []
    bo = b / torch.tensor([meta["sx"], meta["sy"], meta["sx"], meta["sy"]], device=b.device)
    bo[:, 0::2] = bo[:, 0::2].clamp(0, w0); bo[:, 1::2] = bo[:, 1::2].clamp(0, h0)
    ok = ((bo[:, 2] - bo[:, 0]) >= 1.0) & ((bo[:, 3] - bo[:, 1]) >= 1.0)
    bo, s, p = bo[ok], s[ok], p[ok]
    inst = []
    for c in range(0, bo.shape[0], chunk):
        m = (paste_masks_in_image(p[c:c + chunk], bo[c:c + chunk], (h0, w0))[:, 0] > mask_thr).cpu().numpy()
        for k in range(m.shape[0]):
            mk = m[k]
            if fh: mk = mk[:, ::-1]
            if fv: mk = mk[::-1, :]
            area = int(mk.sum())
            if area < min_area: continue
            inst.append({"rle": mask_utils.encode(np.asfortranarray(mk.astype(np.uint8))), "score": float(s[c + k]), "area": area})
    if len(inst) > 1:
        inst.sort(key=lambda d: -d["score"])
        iou = mask_utils.iou([d["rle"] for d in inst], [d["rle"] for d in inst], [0] * len(inst))
        keep = []
        for i in range(len(inst)):
            if all(iou[i, j] <= mask_nms for j in keep): keep.append(i)
        inst = [inst[i] for i in keep]
    inst.sort(key=lambda d: -d["score"])
    return inst[:max_det]

@torch.no_grad()
def infer_pass(model, paths, flip_name, scale, device, batch_size=2, workers=4, amp=True, score_thr=0.05, box_nms=0.7, max_det=100, mask_thr=0.5, min_area=20, mask_nms=0.5):
    model.eval()
    min_size, max_size = scale, int(round(scale * 1333 / 1024))
    dl = DataLoader(InferDataFlip(paths, FLIPS[flip_name], min_size, max_size), batch_size=batch_size, shuffle=False, num_workers=workers, collate_fn=collate)
    out = {}
    for imgs, sizes, metas in dl:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            res = model.predict(imgs.to(device), sizes, metas, score_thr, box_nms, max_det)
        for r, m in zip(res, metas):
            out[m["path"]] = {"inst": to_instances_flip(r, m, FLIPS[flip_name], mask_thr, min_area, mask_nms, max_det), "size": m["orig"]}
    return out

def fuse_instances(passes, h, w, fuse_iou=0.5, min_area=20, mode="mean_all"):
    k_total = len(passes)
    items = [(pi, d["rle"], d["score"]) for pi, lst in enumerate(passes) for d in lst]
    if not items: return []
    items.sort(key=lambda t: -t[2])
    if k_total == 1:
        return [{"rle": r, "score": s, "area": int(mask_utils.area(r))} for _, r, s in items]
    rles = [t[1] for t in items]
    iou = np.asarray(mask_utils.iou(rles, rles, [0] * len(rles)))
    used = np.zeros(len(items), bool); out = []
    for i in range(len(items)):
        if used[i]: continue
        members, seen = [i], {items[i][0]}; used[i] = True
        for j in np.argsort(-iou[i]):
            if iou[i, j] <= fuse_iou: break
            if used[j] or items[j][0] in seen: continue
            members.append(int(j)); used[j] = True; seen.add(items[j][0])
        sc = [items[j][2] for j in members]
        score = sum(sc) / k_total if mode == "mean_all" else sum(sc) / len(sc)
        if len(members) == 1:
            rle = items[members[0]][1]; area = int(mask_utils.area(rle))
        else:
            bb = np.asarray(mask_utils.toBbox([items[j][1] for j in members]))
            x1, y1 = max(int(bb[:, 0].min()), 0), max(int(bb[:, 1].min()), 0)
            x2, y2 = min(int(np.ceil((bb[:, 0] + bb[:, 2]).max())), w), min(int(np.ceil((bb[:, 1] + bb[:, 3]).max())), h)
            acc = np.zeros((y2 - y1, x2 - x1), np.float32); wsum = 0.0
            for j, wt in zip(members, sc):
                acc += wt * decode_rle(items[j][1])[y1:y2, x1:x2]; wsum += wt
            full = np.zeros((h, w), np.uint8); full[y1:y2, x1:x2] = (acc / max(wsum, 1e-9)) >= 0.5
            area = int(full.sum())
            if area < min_area: continue
            rle = mask_utils.encode(np.asfortranarray(full))
        out.append({"rle": rle, "score": float(score), "area": area})
    out.sort(key=lambda d: -d["score"])
    return out

def resolve_instances(insts, h, w, min_area=20, drop_frac=0.5):
    occ = np.zeros((h, w), bool); out = []
    for d in sorted(insts, key=lambda d: -d["score"]):
        m = decode_rle(d["rle"]); area = int(m.sum()); m[occ] = 0; a2 = int(m.sum())
        if a2 < min_area or a2 < drop_frac * area: continue
        occ |= m > 0
        out.append({"rle": mask_utils.encode(np.asfortranarray(m)), "score": d["score"], "area": a2})
    return out

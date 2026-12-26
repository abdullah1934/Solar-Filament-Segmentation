import argparse, yaml, torch
from torch.utils.data import DataLoader
from src.data import InferDataFlip, collate, load_split_records
from src.fusion import FLIPS, to_instances_flip
from src.metrics import build_pq_cache, pq_sweep
from src.model import HTC

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ann-path", required=True); ap.add_argument("--images-dir", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, val_recs = load_split_records(args.ann_path, args.images_dir, cfg["data"]["seed"], cfg["data"]["val_frac"])
    val_paths = sorted({r["file_name"] for r in val_recs})
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = HTC(cfg["model"]).to(device); model.load_state_dict(ck["model"]); model.eval()
    dl = DataLoader(InferDataFlip(val_paths, FLIPS["id"], cfg["data"]["min_size"], cfg["data"]["max_size"]), batch_size=2, num_workers=2, collate_fn=collate)
    preds = {}
    with torch.no_grad():
        for imgs, sizes, metas in dl:
            res = model.predict(imgs.to(device), sizes, metas)
            for r, m in zip(res, metas): preds[m["path"]] = {"inst": to_instances_flip(r, m, FLIPS["id"]), "size": m["orig"]}
    table = pq_sweep(build_pq_cache(preds, val_recs), [0.05 * i for i in range(1, 20)])
    print(table.round(4).to_string(index=False))

if __name__ == "__main__":
    main()

import argparse, math, os, random, time
import numpy as np, pandas as pd, torch, yaml
from torch.utils.data import DataLoader
from src.data import TrainData, collate, load_split_records
from src.model import HTC

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--ann-path", required=True); ap.add_argument("--images-dir", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    dcfg, mcfg, tcfg = cfg["data"], cfg["model"], cfg["train"]
    seed_all(dcfg["seed"])
    os.makedirs(tcfg["out_dir"], exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_recs, _ = load_split_records(args.ann_path, args.images_dir, dcfg["seed"], dcfg["val_frac"])
    train_recs = [r for r in train_recs if r["annotations"]]
    loader = DataLoader(TrainData(train_recs, dcfg["min_size"], dcfg["max_size"], True, dcfg["hflip"], dcfg["vflip"]),
                        batch_size=tcfg["batch_size"], shuffle=True, num_workers=dcfg["workers"], collate_fn=collate, drop_last=True)
    model = HTC(mcfg).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    total, warm = tcfg["epochs"] * len(loader), tcfg["warmup"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=tcfg["amp"] and device.type == "cuda")
    hist = []
    for ep in range(1, tcfg["epochs"] + 1):
        model.train(); t0 = time.time(); total_loss = 0.0; n = 0
        for imgs, sizes, tgs in loader:
            imgs = imgs.to(device, non_blocking=True)
            tgs = [{k: (v.to(device) if torch.is_tensor(v) else v) for k, v in t.items()} for t in tgs]
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=tcfg["amp"] and device.type == "cuda"):
                loss = sum(model.forward_train(imgs, sizes, tgs).values())
            if not torch.isfinite(loss): opt.zero_grad(set_to_none=True); sched.step(); continue
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, tcfg["clip_grad"]); scaler.step(opt); scaler.update(); sched.step()
            total_loss += float(loss); n += 1
        row = {"epoch": ep, "loss": total_loss / max(n, 1), "sec": round(time.time() - t0, 1)}
        hist.append(row); print(row)
        torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": ep}, os.path.join(tcfg["out_dir"], "last.pt"))
        pd.DataFrame(hist).to_csv(os.path.join(tcfg["out_dir"], "history.csv"), index=False)

if __name__ == "__main__":
    main()

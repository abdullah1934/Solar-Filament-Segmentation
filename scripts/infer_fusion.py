import argparse, os
from pathlib import Path
import yaml, torch
from src.export import write_and_verify_submission
from src.fusion import fuse_instances, infer_pass, resolve_instances
from src.model import HTC

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--model-config", required=True)
    ap.add_argument("--ckpt", required=True); ap.add_argument("--test-dir", required=True)
    ap.add_argument("--out-csv", default="submission.csv")
    args = ap.parse_args()
    fcfg = yaml.safe_load(open(args.config))["infer"]
    mcfg = yaml.safe_load(open(args.model_config))["model"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths = sorted(os.path.join(r, f) for r, _, fs in os.walk(args.test_dir) for f in fs if Path(f).suffix.lower() in {".jpg", ".jpeg", ".png"})
    stems = [Path(p).stem for p in paths]
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = HTC(mcfg).to(device); model.load_state_dict(ck["model"]); model.eval()
    passes = [infer_pass(model, paths, fl, sc, device, batch_size=1 if sc > 1024 else fcfg["batch_size"]) for sc, fl in fcfg["passes"]]
    rows, sizes_by_stem = [], {}
    for p, stem in zip(paths, stems):
        h, w = passes[0][p]["size"]; sizes_by_stem[stem] = (h, w)
        fused = fuse_instances([ps[p]["inst"] for ps in passes], h, w, fcfg["fuse_iou"], fcfg["min_area"])
        fin = resolve_instances([d for d in fused if d["score"] >= fcfg["fuse_min_score"]], h, w, fcfg["min_area"], fcfg["drop_frac"])
        keep = [d for d in fin if d["score"] >= fcfg["selected_thr"]] or fin[:1]
        for k, d in enumerate(keep, start=1):
            c = d["rle"]["counts"]
            rows.append({"filament_id": f"{stem}_{k}", "segmentation_rle": c.decode("ascii") if isinstance(c, bytes) else c})
    write_and_verify_submission(rows, sizes_by_stem, stems, args.out_csv)
    print("Wrote verified:", args.out_csv)

if __name__ == "__main__":
    main()

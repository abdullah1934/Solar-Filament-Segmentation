from collections import defaultdict
import numpy as np
import pandas as pd
from pycocotools import mask as mask_utils

def write_and_verify_submission(rows, sizes_by_stem, expected_stems, out_csv):
    sub = pd.DataFrame(rows, columns=["filament_id", "segmentation_rle"])
    sub.to_csv(out_csv, index=False)
    chk = pd.read_csv(out_csv, dtype=str, keep_default_na=False)
    assert list(chk.columns) == ["filament_id", "segmentation_rle"]
    assert chk.filament_id.is_unique and (chk.segmentation_rle.str.len() > 0).all()
    assert chk.equals(sub.astype(str))
    by_img = defaultdict(list)
    for fid, rle_str in zip(chk.filament_id, chk.segmentation_rle):
        by_img[fid.rsplit("_", 1)[0]].append(rle_str)
    assert set(by_img) == set(expected_stems)
    for stem, rles in by_img.items():
        h, w = sizes_by_stem[stem]; acc = np.zeros((h, w), np.uint8)
        for s in rles:
            m = mask_utils.decode({"size": [h, w], "counts": s.encode("ascii")})
            assert m.shape == (h, w) and m.sum() > 0
            acc += m
        assert int(acc.max()) <= 1
    return chk

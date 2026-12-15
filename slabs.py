"""
Thick-like slabs: each thin-slice CAULE scan (more than 100 slices) is cut into slabs of about four adjacent slices,
and each slab is the pixel mean of its slices; thick-slice scans are copied unchanged. This is a computational
approximation of a thicker reconstruction, not a verified physical thickness. Used by configs/slabs_densenet121.yaml.

    python slabs.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from data import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="base")
    a = ap.parse_args()
    cfg = load_config(a.config)
    L = cfg["caule"]; out = Path(cfg["paths"]["output_dir"])
    man = pd.read_csv(out / "caule_manifest.csv", dtype={"patient_id": str, "patient_group": str, "code": str})
    man["scan"] = man.path.map(lambda p: Path(p).stem.rsplit("_", 1)[0])
    man["k_no"] = man.path.map(lambda p: int(Path(p).stem.rsplit("_", 1)[1]))
    n_scan = man.groupby("scan").path.transform("size")
    thick_len = man[n_scan <= L["thin_protocol_min_slices"]].groupby("scan").size().median()
    dst_dir = out / "caule_slabs"; dst_dir.mkdir(exist_ok=True)
    no = str(L["no_stroke_code"]); rows = []
    for scan, g in man.groupby("scan"):
        g = g.sort_values("k_no")
        k = 1 if len(g) <= L["thin_protocol_min_slices"] else max(1, int(round(len(g) / thick_len)))
        for j, start in enumerate(range(0, len(g), k)):
            c = g.iloc[start:start + k]
            if len(c) < max(1, k / 2):
                continue
            imgs = [np.asarray(Image.open(p).convert("L"), dtype=np.float32) for p in c.path]
            if len({im.shape for im in imgs}) > 1:                 # never seen; keep the middle slice if sizes differ
                imgs = [imgs[len(imgs) // 2]]
            dst = dst_dir / f"{scan}_{j:03d}.jpg"
            if not dst.exists():
                Image.fromarray(np.mean(imgs, 0).round().clip(0, 255).astype(np.uint8)).save(dst, quality=100)
            stroke = [x for x in c.code if x != no]
            r = c.iloc[len(c) // 2].to_dict()
            r.update(path=str(dst), code=pd.Series(stroke).mode().iloc[0] if stroke else no, n_merged=len(c), slice=j)
            rows.append(r)
    S = pd.DataFrame(rows).drop(columns=["scan", "k_no"])
    S["label"] = (S.code != no).astype(int)
    S.to_csv(out / "caule_manifest_slabs.csv", index=False)
    per = S.groupby("patient_group").size()
    print(f"thick scans: median {thick_len:.0f} slices -> thin scans cut in slabs of k = slices / {thick_len:.0f}")
    print(f"slices {len(man)} -> {len(S)}; per patient now median {per.median():.0f} (range {per.min()}-{per.max()}); "
          f"merged slabs {int((S.n_merged > 1).sum())} (k: {S[S.n_merged > 1].n_merged.value_counts().to_dict()})")
    print(f"stroke slices {int(man.code.ne(no).sum())} -> stroke slabs {int(S.label.sum())}")
    print(f"saved {out / 'caule_manifest_slabs.csv'} and {dst_dir}")


if __name__ == "__main__":
    main()

"""
External test set CPAISD (Zenodo 10892316): converts the slices like the CAULE slices and builds the slice labels
from the lesion masks. CPAISD is never used for training, model selection or the choice of threshold.

    python cpaisd_prepare.py --root data/cpaisd/dataset
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from data import dicom_to_uint8, head_fraction, head_mask, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="base")
    ap.add_argument("--root", default="data/cpaisd/dataset")
    ap.add_argument("--limit", type=int, default=None, help="only the first N studies (quick test)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    T, L = cfg["teknofest"], cfg["caule"]
    out = Path(cfg["paths"]["output_dir"]) / "cpaisd"
    img_dir = out / "images"
    root = Path(a.root)

    studies = sorted(p for part in ["train", "val", "test"] for p in (root / part).iterdir() if p.is_dir())
    if a.limit:
        studies = studies[:a.limit]
    summary = pd.read_csv(root / "summary.csv") if (root / "summary.csv").exists() else None
    rows = []
    for i, st in enumerate(studies):
        part = st.parent.name
        meta = json.loads((st / "metadata.json").read_text()) if (st / "metadata.json").exists() else {}
        for sl in sorted(p for p in st.iterdir() if p.is_dir()):
            m = np.load(sl / "mask.npz")["mask"]
            img = dicom_to_uint8(sl / "raw.dcm", T["window_center"], T["window_width"])
            if T.get("remove_head_holder", True):
                img = np.where(head_mask(img), img, 0).astype(np.uint8)
            n_core, n_pen = int((m == 1).sum()), int((m == 2).sum())
            frac = head_fraction(img, L["empty_pixel_level"])
            dst = img_dir / part / f"{st.name}_{sl.name}.jpg"
            if frac >= L["empty_min_fraction"]:
                dst.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(img).save(dst, quality=100)
            loc = json.loads((sl / "metadata.json").read_text()).get("slice_location") if (sl / "metadata.json").exists() else None
            rows.append({"study": st.name, "part": part, "slice": int(sl.name), "slice_location": loc,
                         "n_core": n_core, "n_penumbra": n_pen, "label_core": int(n_core > 0),
                         "label_any": int(n_core + n_pen > 0), "head_fraction": round(frac, 4),
                         "is_empty": int(frac < L["empty_min_fraction"]), "path": str(dst),
                         "time": meta.get("time"), "manufacturer": meta.get("manufacturer")})
        if (i + 1) % 10 == 0 or i + 1 == len(studies):
            print(f"  {i + 1}/{len(studies)} studies", flush=True)

    df = pd.DataFrame(rows)
    df["main"] = ((df.label_core == 1) | (df.label_any == 0)).astype(int)    # core vs no lesion; penumbra-only out
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "cpaisd_manifest.csv", index=False)

    k = df[df.is_empty == 0]
    print("\n===== CPAISD prepared =====")
    print(f"studies {df.study.nunique()} | slices {len(df)} | empty removed {int(df.is_empty.sum())} "
          f"(of which with lesion: {int(df[df.is_empty == 1].label_any.sum())})")
    print(f"kept slices {len(k)}: core {int(k.label_core.sum())}, penumbra only {int(((k.label_any == 1) & (k.label_core == 0)).sum())}, "
          f"no lesion {int((k.label_any == 0).sum())}")
    print(f"MAIN analysis (core vs no lesion): {int(k.main.sum())} slices, {int(k[k.main == 1].label_core.sum())} positive")
    print(f"SECONDARY (any lesion vs none): {len(k)} slices, {int(k.label_any.sum())} positive")
    per = k.groupby("study").agg(slices=("slice", "size"), core=("label_core", "sum"))
    print(f"slices per study: median {int(per.slices.median())} (range {per.slices.min()}-{per.slices.max()}); "
          f"studies with no core slice: {int((per.core == 0).sum())}")
    if summary is not None and "time" in summary:
        print("time from onset (hours):", summary.time.value_counts().head(8).to_dict())

    # visual check: converted slices with core (red) and penumbra (yellow) outlines
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import ndimage
    ex = pd.concat([k[k.label_core == 1].sample(4, random_state=0),
                    k[(k.label_any == 1) & (k.label_core == 0)].sample(2, random_state=0),
                    k[k.label_any == 0].sample(2, random_state=0)])
    fig, ax = plt.subplots(2, 4, figsize=(16, 8.5))
    for axi, r in zip(ax.ravel(), ex.itertuples()):
        im = np.array(Image.open(r.path))
        m = np.load(root / r.part / r.study / f"{r.slice:05d}" / "mask.npz")["mask"]
        axi.imshow(im, cmap="gray")
        for v, c in [(2, "yellow"), (1, "red")]:
            edge = (m == v) & ~ndimage.binary_erosion(m == v)
            ys, xs = np.nonzero(edge)
            axi.scatter(xs, ys, s=0.3, c=c)
        axi.set_title(f"{'core' if r.label_core else ('penumbra only' if r.label_any else 'no lesion')} | {r.study[-6:]}_{r.slice}", fontsize=9)
        axi.axis("off")
    plt.tight_layout()
    (Path(cfg["paths"]["output_dir"]) / "checks").mkdir(exist_ok=True)
    fig.savefig(Path(cfg["paths"]["output_dir"]) / "checks" / "cpaisd_examples.png", dpi=90)
    print("check figure:", Path(cfg["paths"]["output_dir"]) / "checks" / "cpaisd_examples.png")


if __name__ == "__main__":
    main()

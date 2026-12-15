"""
Data preparation: converts TEKNOFEST-2021 and the CAULE release (NCCT Images.zip) into 8-bit images and
manifests, and applies the cleaning rules of the paper (Section 2.1): hemorrhage-only and mixed patients removed,
duplicate patients merged, near-empty slices removed.

    python data.py
"""
import argparse
import warnings
import hashlib
import io
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydicom
import yaml
from PIL import Image
from scipy import ndimage
from sklearn.model_selection import StratifiedGroupKFold

# small strata (e.g. 6 normal thin-slice patients) trigger a harmless sklearn warning
warnings.filterwarnings("ignore", message="The least populated class")


# ----------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------
CONFIG_DIR = Path(__file__).resolve().parent / "configs"


def _merge(base, over):
    """Deep merge: values of `over` replace those of `base`, nested dictionaries are merged key by key."""
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def config_path(name):
    """A config given by name ('split_patient_densenet121') or path; names are looked up in configs/."""
    p = Path(name)
    if p.exists():
        return p
    p = CONFIG_DIR / (name if name.endswith(".yaml") else f"{name}.yaml")
    if not p.exists():
        raise FileNotFoundError(f"config not found: {name}")
    return p


def load_config(name):
    """Read a config; `base_config: <name>` loads that config first and the current file overrides it."""
    p = config_path(name)
    with open(p) as f:
        own = yaml.safe_load(f) or {}
    base = own.pop("base_config", None)
    cfg = _merge(load_config(base), own) if base else own
    cfg["name"] = own.get("name", p.stem)
    return cfg


def head_fraction(gray, level):
    """Share of pixels brighter than `level` (0 = empty image, 1 = full)."""
    return float((gray > level).mean())


def dicom_to_uint8(path, center, width):
    """Read a DICOM slice, convert to Hounsfield Units, apply the window, return uint8."""
    ds = pydicom.dcmread(str(path))
    hu = ds.pixel_array.astype(np.float32)
    hu = hu * float(getattr(ds, "RescaleSlope", 1)) + float(getattr(ds, "RescaleIntercept", 0))
    lo, hi = center - width / 2, center + width / 2
    img = (np.clip(hu, lo, hi) - lo) / (hi - lo)
    return (img * 255).round().astype(np.uint8)


def head_mask(img, level=10):
    """Mask of the head only: largest bright object, holes filled.
    Removes the head holder / table arcs that TEKNOFEST shows and CAULE does not."""
    b = ndimage.binary_opening(img > level, iterations=2)       # cut thin links to the holder
    lab, n = ndimage.label(b)
    if n == 0:
        return np.zeros_like(img, dtype=bool)
    sizes = ndimage.sum(b, lab, range(1, n + 1))
    m = lab == (1 + int(np.argmax(sizes)))
    m = ndimage.binary_fill_holes(ndimage.binary_dilation(m, iterations=2))
    return m


# Standard JPEG luminance table (IJG). Used to estimate the quality of the CAULE files.
_STD_LUMA = np.array([16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
                      14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
                      18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
                      49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99])


def estimate_jpeg_quality(jpg_bytes):
    """Return the IJG quality (1-100) whose luminance table best matches the file."""
    im = Image.open(io.BytesIO(jpg_bytes))
    q_table = np.sort(np.array(im.quantization[0]))          # sorted: order-independent
    best, best_err = None, np.inf
    for q in range(1, 101):
        scale = 5000 / q if q < 50 else 200 - 2 * q
        t = np.clip(np.floor((_STD_LUMA * scale + 50) / 100), 1, 255)
        err = np.abs(np.sort(t) - q_table).sum()
        if err < best_err:
            best, best_err = q, err
    return best


def stratified_group_split(df, label_col, group_col, n_splits, seed):
    """Return an iterator of (train_idx, test_idx) with whole groups on one side."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return sgkf.split(df, df[label_col], df[group_col])


# ----------------------------------------------------------------------------------
# 1. CAULE
# ----------------------------------------------------------------------------------
def prepare_caule(cfg, out):
    manifest = out / "caule_manifest.csv"
    if manifest.exists():
        print(f"[CAULE] {manifest} exists - skipped")
        return pd.read_csv(manifest, dtype={"patient_id": str, "patient_group": str, "code": str})

    L = cfg["caule"]
    img_dir = out / "caule_images"
    img_dir.mkdir(parents=True, exist_ok=True)
    zf = zipfile.ZipFile(cfg["paths"]["caule_zip"])
    names = [n for n in zf.namelist() if not n.endswith("/")]

    xlsx = [n for n in names if n.lower().endswith(".xlsx")][0]
    lab = pd.read_excel(io.BytesIO(zf.read(xlsx)), sheet_name=L["label_sheet"])
    lab.columns = ["file", "CLASS"] + list(lab.columns[2:])
    lab["stem"] = lab["file"].astype(str).str.strip().map(lambda s: Path(s).stem)
    lab["code"] = lab["CLASS"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)

    imgs = pd.DataFrame({"zip_path": [n for n in names if n.lower().endswith((".jpg", ".jpeg"))]})
    imgs["stem"] = imgs.zip_path.map(lambda s: Path(s).stem)
    df = lab[["stem", "code"]].merge(imgs, on="stem", how="inner")
    print(f"[CAULE] {len(lab)} labels, {len(imgs)} images, {len(df)} matched")

    df["patient_id"] = df.stem.str.extract(r"^(\d{6})")[0]
    df["slice"] = df.stem.str.split("_").str[1].astype(int)
    df = df.dropna(subset=["patient_id"])

    # rule 1: drop duplicate copies of whole scans
    n0 = len(df)
    df = df[~df.patient_id.isin(L["drop_ids"])]
    print(f"[CAULE] rule 1 - dropped duplicate IDs {L['drop_ids']}: {n0 - len(df)} slices")

    # rule 2: merge IDs that belong to the same patient group
    df["patient_group"] = df.patient_id.replace(L["merge_ids"])

    # extract images, measure head fraction and MD5
    paths, frac, md5 = [], [], []
    for zp in df.zip_path:
        b = zf.read(zp)
        dst = img_dir / Path(zp).name
        if not dst.exists():
            dst.write_bytes(b)
        g = np.array(Image.open(io.BytesIO(b)).convert("L"))
        paths.append(str(dst)); frac.append(head_fraction(g, L["empty_pixel_level"])); md5.append(hashlib.md5(b).hexdigest())
    df["path"], df["head_fraction"], df["md5"] = paths, frac, md5

    # rule 2b: inside a merged group keep one copy of each identical image
    n0 = len(df)
    df = df.sort_values(["patient_group", "patient_id", "slice"]).drop_duplicates(["patient_group", "md5"])
    print(f"[CAULE] rule 2 - merged {L['merge_ids']}; removed {n0 - len(df)} repeated images inside groups")

    # rule 3: remove almost-empty slices
    n0 = len(df)
    df = df[df.head_fraction >= L["empty_min_fraction"]]
    print(f"[CAULE] rule 3 - removed {n0 - len(df)} almost-empty slices")

    # report (do not silently fix) identical images still shared by different groups
    cross = df[df.duplicated("md5", keep=False)].groupby("md5").patient_group.nunique()
    print(f"[CAULE] check - identical images still shared by different patient groups: {(cross > 1).sum()}")

    # labels and patient-level descriptors
    df["label"] = (df.code != L["no_stroke_code"]).astype(int)
    n_sl = df.groupby("patient_group").slice.transform("count")
    df["protocol"] = np.where(n_sl > L["thin_protocol_min_slices"], "thin", "thick")

    def ptype(codes):
        codes = set(codes)
        if codes == {L["no_stroke_code"]}:
            return "normal"
        return "hemorrhage" if any("4" in c for c in codes) else "ischemic"
    df["patient_type"] = df.patient_group.map(df.groupby("patient_group").code.apply(ptype))
    df["stratum"] = df.patient_type + "_" + df.protocol

    df = df.reset_index(drop=True)
    df.to_csv(manifest, index=False)
    return df


# ----------------------------------------------------------------------------------
# 3. TEKNOFEST
# ----------------------------------------------------------------------------------
def prepare_teknofest(cfg, out, quality):
    manifest = out / "teknofest_manifest.csv"
    if manifest.exists():
        print(f"[TEKNOFEST] {manifest} exists - skipped")
        return pd.read_csv(manifest)

    T = cfg["teknofest"]
    root = Path(cfg["paths"]["teknofest_dir"])
    img_dir = out / "teknofest_jpg"
    rows = []
    for cls, lab in T["classes"].items():
        files = sorted((root / cls).rglob("*.dcm"))
        print(f"[TEKNOFEST] {cls}: {len(files)} DICOM files")
        (img_dir / cls).mkdir(parents=True, exist_ok=True)
        for f in files:
            img = dicom_to_uint8(f, T["window_center"], T["window_width"])
            if T.get("remove_head_holder", False):
                img = np.where(head_mask(img), img, 0).astype(np.uint8)
            dst = img_dir / cls / (f.stem + ".jpg")
            if not dst.exists():
                Image.fromarray(img).save(dst, quality=quality)
            rows.append({"dicom": str(f), "path": str(dst), "class": cls, "label": lab,
                         "md5": hashlib.md5(img.tobytes()).hexdigest()})
    df = pd.DataFrame(rows)

    # duplicate groups: identical images share a group and stay on the same side of the split
    df["group"] = df.groupby("md5").ngroup()
    n_dup = df.duplicated("md5", keep=False).sum()
    print(f"[TEKNOFEST] {len(df)} slices, {n_dup} in exact-duplicate groups")

    n_splits = int(round(1 / T["val_fraction"]))
    _, val_idx = next(stratified_group_split(df, "label", "group", n_splits, T["split_seed"]))
    df["split"] = "train"
    df.loc[val_idx, "split"] = "val"
    df.to_csv(manifest, index=False)
    return df


# ----------------------------------------------------------------------------------
# 4. Folds
# ----------------------------------------------------------------------------------
def make_folds(cfg, out, caule):
    path = out / "caule_folds_fourclass.csv"
    if path.exists():
        print(f"[Folds] {path} exists - skipped")
        return pd.read_csv(path, dtype={"patient_group": str})

    F = cfg["folds"]
    pat = caule.groupby("patient_group").agg(stratum=("stratum", "first")).reset_index()
    folds = pd.DataFrame({"patient_group": pat.patient_group, "fold": -1})
    for k, (_, test_idx) in enumerate(stratified_group_split(pat, "stratum", "patient_group", F["n_folds"], F["seed"])):
        folds.loc[test_idx, "fold"] = k

    # inner validation patients for each outer fold (taken from the development folds only)
    n_inner = int(round(1 / F["inner_val_fraction"]))
    for k in range(F["n_folds"]):
        col = f"inner_val_{k}"
        folds[col] = 0
        dev = pat[folds.fold != k].reset_index()
        _, v = next(stratified_group_split(dev, "stratum", "patient_group", n_inner, F["seed"] + k))
        folds.loc[dev.loc[v, "index"].values, col] = 1
    folds.to_csv(path, index=False)
    return folds


# ----------------------------------------------------------------------------------
# 5. Checks
# ----------------------------------------------------------------------------------
def report(caule, tek, folds, out):
    print("\n================ CAULE after cleaning ================")
    pat = caule.groupby("patient_group").first()
    print(f"slices: {len(caule)} (stroke {caule.label.sum()}, no stroke {(caule.label == 0).sum()})")
    print(f"patient groups: {len(pat)}")
    print(pd.crosstab(pat.patient_type, pat.protocol, margins=True))

    print("\n================ TEKNOFEST pretraining split ================")
    print(pd.crosstab(tek["class"], tek.split, margins=True))

    print("\n================ CAULE folds (patients | slices | stroke slices) ================")
    m = caule.merge(folds[["patient_group", "fold"]], on="patient_group")
    tab = m.groupby("fold").agg(patients=("patient_group", "nunique"), slices=("label", "size"),
                                stroke_slices=("label", "sum"))
    tab["stroke_%"] = (100 * tab.stroke_slices / tab.slices).round(1)
    pf = m.groupby("patient_group").first()
    tab = tab.join(pd.crosstab(pf.fold, pf.patient_type)).join(pd.crosstab(pf.fold, pf.protocol))
    print(tab)
    inner = [int(folds[f"inner_val_{k}"].sum()) for k in range(folds.fold.nunique())]
    print("inner validation patients per outer fold:", inner)
    # leakage guard: no patient group in two folds, no inner-val patient in its own test fold
    assert folds.patient_group.is_unique
    for k in range(folds.fold.nunique()):
        assert not ((folds.fold == k) & (folds[f"inner_val_{k}"] == 1)).any()
    print("leakage checks passed")

    # figure: 4 CAULE vs 4 TEKNOFEST stroke slices + grey-level histograms (black background removed)
    le = caule[caule.label == 1].sample(4, random_state=0)
    te = tek[tek.label > 0].sample(4, random_state=0)
    fig, ax = plt.subplots(3, 4, figsize=(14, 10))
    for a, p in zip(ax[0], le.path):
        a.imshow(Image.open(p).convert("L"), cmap="gray", vmin=0, vmax=255); a.set_title("CAULE"); a.axis("off")
    for a, p in zip(ax[1], te.path):
        a.imshow(Image.open(p).convert("L"), cmap="gray", vmin=0, vmax=255); a.set_title("TEKNOFEST JPG"); a.axis("off")
    for a in ax[2]:
        a.remove()
    h = fig.add_subplot(3, 1, 3)
    for name, ps in [("CAULE", caule.path.sample(min(300, len(caule)), random_state=0)),
                     ("TEKNOFEST JPG", tek.path.sample(min(300, len(tek)), random_state=0))]:
        v = np.concatenate([np.array(Image.open(p).convert("L")).ravel() for p in ps])
        h.hist(v[v > 5], bins=100, density=True, alpha=0.5, label=name)
    h.set_xlabel("grey level"); h.legend()
    plt.tight_layout()
    fp = out / "checks" / "caule_vs_teknofest.png"
    fp.parent.mkdir(exist_ok=True)
    plt.savefig(fp, dpi=70)
    print(f"\nfigure saved: {fp}")


# ----------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="base")
    cfg = load_config(ap.parse_args().config)
    out = Path(cfg["paths"]["output_dir"])
    out.mkdir(parents=True, exist_ok=True)

    caule = prepare_caule(cfg, out)

    q = cfg["teknofest"]["jpeg_quality"]
    if q == "auto":
        qs = [estimate_jpeg_quality(Path(p).read_bytes()) for p in caule.path.sample(50, random_state=0)]
        q = int(np.median(qs))
        print(f"[Quality] CAULE JPEG quality: median {q} (range {min(qs)}-{max(qs)} on 50 files)")

    tek = prepare_teknofest(cfg, out, q)
    folds = make_folds(cfg, out, caule)
    report(caule, tek, folds, out)


if __name__ == "__main__":
    main()

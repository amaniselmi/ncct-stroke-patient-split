"""
Description of the CAULE dataset (Section 2.1): reads the public release as downloaded (Zenodo,
doi 10.5281/zenodo.21162781), applies the cleaning rules of data.py, counts what each rule removes and describes
the final cohort of 79 patients. No training.

    python data_analysis.py
"""
import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import slice_study as S
from data import head_fraction, load_config

OUT_NAME = "data_analysis"
LINES = []


def put(key, value):
    """One number for the paper: printed and kept for summary.txt."""
    LINES.append(f"{key}: {value}")
    print(f"  {key}: {value}")


def head(title):
    LINES.append(f"\n===== {title} =====")
    print(f"\n===== {title} =====")


def q(s):
    """min / Q1 / median / Q3 / max as text."""
    s = pd.Series(s).astype(float)
    return f"min {s.min():.0f}, Q1 {s.quantile(.25):.0f}, median {s.median():.0f}, Q3 {s.quantile(.75):.0f}, max {s.max():.0f}"


def esc(v):
    """LaTeX-safe cell text."""
    return (str(v).replace("\\", "/").replace("%", "\\%").replace("_", "\\_").replace("&", "\\&")
            .replace("<", "$<$").replace(">", "$>$"))


def tex(df, path, caption_comment="", cols=None):
    """Plain booktabs table body (the caption and label are written in the paper)."""
    cols = cols or "".join("r" if pd.api.types.is_numeric_dtype(df[c]) else "l" for c in df.columns)
    body = [f"% {caption_comment}" if caption_comment else "%", f"\\begin{{tabular}}{{{cols}}}", "\\toprule",
            " & ".join(esc(c) for c in df.columns) + " \\\\", "\\midrule"]
    for r in df.itertuples(index=False):
        body.append(" & ".join(esc(v) for v in r) + " \\\\")
    body += ["\\bottomrule", "\\end{tabular}"]
    path.write_text("\n".join(body) + "\n")
    df.to_csv(path.with_suffix(".csv"), index=False)


def runs(flags):
    """Blocks of consecutive True values: list of (start, end) indices."""
    out, start = [], None
    for i, f in enumerate(list(flags) + [False]):
        if f and start is None:
            start = i
        if not f and start is not None:
            out.append((start, i - 1)); start = None
    return out


# ---------------------------------------------------------------------------------------------------------------
def part_a(cfg, zf):
    head("A. RELEASE AS DOWNLOADED (Zenodo 10.5281/zenodo.21162781, NCCT Images.zip)")
    L = cfg["caule"]
    names = [n for n in zf.namelist() if not n.endswith("/")]
    ext = pd.Series([Path(n).suffix.lower() or "(none)" for n in names]).value_counts()
    put("files in the archive", len(names))
    put("files by type", ", ".join(f"{k} {v}" for k, v in ext.items()))
    top = pd.Series([n.split("/")[0] if "/" in n else "(root)" for n in names]).value_counts()
    put("top-level folders", ", ".join(f"{k} ({v} files)" for k, v in top.items()))
    xlsx = [n for n in names if n.lower().endswith(".xlsx")]
    put("label files", ", ".join(xlsx))
    book = pd.ExcelFile(io.BytesIO(zf.read(xlsx[0])))
    put("sheets in the label file", ", ".join(book.sheet_names))
    for sh in book.sheet_names:          # every sheet, every column: a legend for the codes may be there
        d = book.parse(sh, header=None)
        put(f"sheet '{sh}' size (rows x columns, header included)", f"{d.shape[0]} x {d.shape[1]}")
        print(d.head(8).to_string()); LINES.append(d.head(8).to_string())
        if d.shape[0] <= 30:
            print(d.to_string()); LINES.append(d.to_string())
    lab = book.parse(L["label_sheet"])
    put("label sheet columns", ", ".join(map(str, lab.columns)))
    lab.columns = ["file", "CLASS"] + list(lab.columns[2:])
    lab["stem"] = lab["file"].astype(str).str.strip().map(lambda s: Path(s).stem)
    lab["code"] = lab["CLASS"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    imgs = pd.DataFrame({"zip_path": [n for n in names if n.lower().endswith((".jpg", ".jpeg"))]})
    imgs["stem"] = imgs.zip_path.map(lambda s: Path(s).stem)
    put("label rows", len(lab))
    put("image files (jpg)", len(imgs))
    put("duplicated file names among images", int(imgs.stem.duplicated().sum()))
    put("duplicated file names among labels", int(lab.stem.duplicated().sum()))
    df = lab[["stem", "code"]].merge(imgs, on="stem", how="inner")
    put("images with a label (matched)", len(df))
    put("images without a label", int((~imgs.stem.isin(lab.stem)).sum()))
    put("labels without an image", int((~lab.stem.isin(imgs.stem)).sum()))
    put("names of images without a label", ", ".join(sorted(imgs.stem[~imgs.stem.isin(lab.stem)])))
    put("names of labels without an image", ", ".join(repr(x) for x in sorted(lab.stem[~lab.stem.isin(imgs.stem)])))
    put("file name example", ", ".join(df.stem.head(3)))
    df["patient_id"] = df.stem.str.extract(r"^(\d{6})")[0]
    put("matched images without a 6-digit patient ID", int(df.patient_id.isna().sum()))
    df = df.dropna(subset=["patient_id"]).copy()
    df["slice"] = df.stem.str.split("_").str[1].astype(int)
    df["scan"] = df.stem.str.rsplit("_", n=1).str[0]
    per = df.groupby("patient_id").size()
    put("patients (patient IDs)", per.size)
    put("scans (file-name prefixes)", df.scan.nunique())
    put("slices per patient", q(per))
    # codes
    cc = df.code.value_counts()
    put("label codes (slices)", ", ".join(f"{k}: {v}" for k, v in cc.sort_index().items()))
    pc = df.groupby("code").patient_id.nunique()
    put("label codes (patients with at least one slice)", ", ".join(f"{k}: {v}" for k, v in pc.sort_index().items()))
    combo = df.groupby("patient_id").code.apply(lambda s: " + ".join(sorted(set(s)))).value_counts()
    put("code combinations per patient", "; ".join(f"[{k}] {v}" for k, v in combo.items()))
    tex(pd.DataFrame({"Code": cc.sort_index().index, "Slices": cc.sort_index().values,
                      "Patients": pc.reindex(cc.sort_index().index).values}),
        OUT / "tables" / "tab_release_codes.tex", "release as downloaded: slices and patients per label code")
    # images: format, size, mode, MD5 and head fraction (every image opened once)
    print("  opening every image (size, mode, MD5, head fraction) ...")
    W, H, M, B, MD5, HF = [], [], [], [], [], []
    for zp in df.zip_path:
        b = zf.read(zp)
        im = Image.open(io.BytesIO(b))
        W.append(im.size[0]); H.append(im.size[1]); M.append(im.mode); B.append(len(b))
        MD5.append(hashlib.md5(b).hexdigest())
        HF.append(head_fraction(np.array(im.convert("L")), L["empty_pixel_level"]))
    df["width"], df["height"], df["mode"], df["bytes"], df["md5"], df["head_fraction"] = W, H, M, B, MD5, HF
    put("image colour modes", ", ".join(f"{k} {v}" for k, v in df["mode"].value_counts().items()))
    put("image width (px)", q(df.width)); put("image height (px)", q(df.height))
    put("square images", f"{int((df.width == df.height).sum())} of {len(df)}")
    sizes = (df.width.astype(str) + " x " + df.height.astype(str)).value_counts()
    put("distinct image sizes", f"{sizes.size} (most common: " + ", ".join(f"{k} {v}" for k, v in sizes.head(5).items()) + ")")
    psz = df.groupby("patient_id").apply(lambda d: (d.width.astype(str) + "x" + d.height.astype(str)).nunique())
    put("patients whose slices all have the same size", f"{int((psz == 1).sum())} of {psz.size}")
    put("file size (kB)", q(df.bytes / 1024))
    dup = df[df.md5.duplicated(keep=False)]
    put("identical images (same MD5) - images involved", len(dup))
    across = dup.groupby("md5").patient_id.nunique()
    put("identical images shared by different patient IDs (MD5 groups)", int((across > 1).sum()))
    if (across > 1).any():
        pairs = dup[dup.md5.isin(across[across > 1].index)].groupby("md5").patient_id.apply(lambda s: "/".join(sorted(set(s))))
        vc = pairs.value_counts()
        put("patient IDs sharing identical images (15 most frequent groups)", "; ".join(f"{k}: {v}" for k, v in vc.head(15).items()))
    return df


def part_b(cfg, raw):
    head("B. CLEANING (data.py rules, applied in this order)")
    L = cfg["caule"]
    rows = [("Release (matched images)", raw.patient_id.nunique(), len(raw), "")]
    d = raw[~raw.patient_id.isin(L["drop_ids"])].copy()
    rows.append(("Rule 1: duplicate patient IDs dropped", d.patient_id.nunique(), len(d),
                 "IDs " + ", ".join(L["drop_ids"]) + " are copies of other patients"))
    put("rule 1 - duplicate IDs dropped", f"{L['drop_ids']}: {len(raw) - len(d)} slices")
    d["patient_group"] = d.patient_id.replace(L["merge_ids"])
    n0 = len(d)
    d = d.sort_values(["patient_group", "patient_id", "slice"]).drop_duplicates(["patient_group", "md5"])
    rows.append(("Rule 2: same patient merged, repeated images removed", d.patient_group.nunique(), len(d),
                 ", ".join(f"{a} into {b}" for a, b in L["merge_ids"].items())))
    put("rule 2 - merged groups", f"{L['merge_ids']}; repeated images removed: {n0 - len(d)}")
    n0 = len(d)
    d = d[d.head_fraction >= L["empty_min_fraction"]].copy()
    rows.append(("Rule 3: near-empty slices removed", d.patient_group.nunique(), len(d),
                 f"head pixels < {L['empty_min_fraction']:.0%} (grey level > {L['empty_pixel_level']})"))
    put("rule 3 - near-empty slices removed", n0 - len(d))
    put("after cleaning", f"{d.patient_group.nunique()} patients, {len(d)} slices")
    cross = d[d.md5.duplicated(keep=False)].groupby("md5").patient_group.nunique()
    put("after cleaning: identical images still shared by different patients", int((cross > 1).sum()))
    man = pd.read_csv(Path(cfg["paths"]["output_dir"]) / "caule_manifest.csv", dtype={"patient_group": str, "code": str})
    same = sorted(man.path.map(lambda p: Path(p).stem)) == sorted(d.stem)
    put("check: identical to caule_manifest.csv used by every experiment", "YES" if same else
        f"NO (manifest {len(man)} slices / {man.patient_group.nunique()} patients)")
    t = pd.DataFrame(rows, columns=["Step", "Patients", "Slices", "Detail"])
    tex(t, OUT / "tables" / "tab_cleaning.tex", "cleaning steps", cols="p{4.6cm}rrp{4.2cm}")
    return d


def part_c(cfg, d):
    head("C. PATIENT DIAGNOSIS AND PROTOCOL after cleaning")
    L = cfg["caule"]
    n_sl = d.groupby("patient_group").size()
    d["protocol"] = d.patient_group.map(pd.Series(np.where(n_sl > L["thin_protocol_min_slices"], "thin", "thick"),
                                                  index=n_sl.index))
    hem, isch = d.code.str.contains("4"), d.code.str.contains("1|2")
    g = d.assign(h=hem, i=isch).groupby("patient_group")
    ph, pi = g.h.any(), g.i.any()
    ptype = pd.Series(np.where(pi & ph, "ischemic + hemorrhagic", np.where(pi, "ischemic", np.where(ph, "hemorrhagic", "no stroke"))),
                      index=ph.index, name="Patient diagnosis")
    d["ptype"] = d.patient_group.map(ptype)
    t = pd.crosstab(ptype, d.groupby("patient_group").protocol.first().rename("protocol"), margins=True, margins_name="Total")
    t = t.reindex(columns=[c for c in ["thick", "thin", "Total"] if c in t.columns])
    print(t.to_string()); LINES.append(t.to_string())
    for k, v in ptype.value_counts().items():
        put(f"patients: {k}", v)
    put("protocol (patients)", ", ".join(f"{k} {v}" for k, v in d.groupby("patient_group").protocol.first().value_counts().items()))
    for pr in ["thick", "thin"]:
        s = n_sl[d.groupby("patient_group").protocol.first() == pr]
        if len(s):
            put(f"slices per patient, {pr} protocol", q(s))
    isch_code = d[d.code.isin(["1", "2", "1.2"])].groupby("patient_group").code.apply(lambda s: " + ".join(sorted(set(s))))
    put("ischemic patients by code(s) present", "; ".join(f"[{k}] {v}" for k, v in isch_code.value_counts().items()))
    tt = t.reset_index()
    tt.columns = ["Patient diagnosis"] + [str(c).capitalize() for c in tt.columns[1:]]
    tex(tt, OUT / "tables" / "tab_diagnosis.tex", "patients by diagnosis and acquisition protocol after cleaning")
    return d


def part_d(cfg_x, d_clean):
    head("D. STUDY COHORT (ischemic stroke vs no stroke) = the slices of every experiment")
    cv = S.patient_folds(cfg_x)
    sl = S.caule_slices(cfg_x)
    sl = sl[sl.patient_group.isin(cv.patient_group)].drop(columns=["stratum"]).copy()
    sl["stem"] = sl.path.map(lambda p: Path(p).stem)
    sl["scan"] = sl.stem.str.rsplit("_", n=1).str[0]
    sl["k"] = sl.stem.str.rsplit("_", n=1).str[1].astype(int)
    sl = sl.merge(d_clean[["stem", "code", "width", "height", "head_fraction", "ptype", "protocol"]], on="stem",
                  how="left", suffixes=("", "_c"))
    pat = sl.groupby("patient_group").agg(label=("label", "max"), slices=("label", "size"), stroke=("label", "sum"),
                                          protocol=("protocol", "first"))
    # selection flow
    flow = d_clean.groupby("patient_group").ptype.first().value_counts()
    put("flow: after cleaning", f"{d_clean.patient_group.nunique()} patients")
    put("flow: excluded hemorrhagic only", int(flow.get("hemorrhagic", 0)))
    put("flow: excluded ischemic + hemorrhagic (mixed)", int(flow.get("ischemic + hemorrhagic", 0)))
    put("flow: cohort", f"{len(pat)} patients ({int(pat.label.sum())} ischemic, {int((1 - pat.label).sum())} no stroke)")
    put("cohort slices", f"{len(sl)} ({int(sl.label.sum())} ischemic, {int((1 - sl.label).sum())} no stroke)")
    put("cohort share of ischemic slices", f"{sl.label.mean():.3f}")
    # class x protocol table
    rows = []
    for lab, name in [(1, "Ischemic stroke"), (0, "No stroke")]:
        for pr in ["thick", "thin", None]:
            p = pat[(pat.label == lab) & ((pat.protocol == pr) if pr else True)]
            s = sl[sl.patient_group.isin(p.index)]
            rows.append({"Patients": name, "Protocol": pr or "all", "n": len(p), "Slices": len(s),
                         "Ischemic slices": int(s.label.sum()), "No-stroke slices": int((1 - s.label).sum()),
                         "Slices per patient (median)": f"{p.slices.median():.0f}" if len(p) else "-"})
    p, s = pat, sl
    rows.append({"Patients": "Total", "Protocol": "all", "n": len(p), "Slices": len(s), "Ischemic slices": int(s.label.sum()),
                 "No-stroke slices": int((1 - s.label).sum()), "Slices per patient (median)": f"{p.slices.median():.0f}"})
    t = pd.DataFrame(rows); print(t.to_string(index=False)); LINES.append(t.to_string(index=False))
    t = t.rename(columns={"Slices per patient (median)": "Median slices per patient"})
    tex(t, OUT / "tables" / "tab_cohort_x.tex", "cohort by class and protocol")
    # lesion extent in ischemic patients
    ext = []
    for sc, g in sl.sort_values(["scan", "k"]).groupby("scan"):
        if g.label.sum() == 0:
            continue
        lab = g.label.values.astype(bool); n = len(g); pos = np.arange(n) / max(n - 1, 1)
        b = runs(lab)
        ext.append({"scan": sc, "patient_group": g.patient_group.iloc[0], "slices": n, "ischemic slices": int(lab.sum()),
                    "share": lab.mean(), "blocks": len(b), "start": pos[b[0][0]], "end": pos[b[-1][1]],
                    "protocol": g.protocol.iloc[0]})
    E = pd.DataFrame(ext); E.round(3).to_csv(OUT / "tables" / "lesion_extent_per_scan.csv", index=False)
    put("ischemic scans", len(E))
    put("ischemic slices per ischemic scan", q(E["ischemic slices"]))
    put("share of the scan labelled ischemic", f"median {E.share.median():.2f} (Q1 {E.share.quantile(.25):.2f}, Q3 {E.share.quantile(.75):.2f}, min {E.share.min():.2f}, max {E.share.max():.2f})")
    put("scans whose ischemic slices form ONE block of consecutive slices", f"{int((E.blocks == 1).sum())} of {len(E)}")
    for pr in ["thick", "thin"]:
        e = E[E.protocol == pr]
        if len(e):
            put(f"ischemic slices per scan, {pr}", q(e["ischemic slices"]))
    # where labelled slices are (0 = lowest slice, 1 = highest), by code
    sl = sl.sort_values(["scan", "k"])
    sl["position"] = sl.groupby("scan").k.rank(method="first").sub(1).div(sl.groupby("scan").k.transform("size").sub(1).clip(lower=1))
    sl["third"] = pd.cut(sl.position, [-0.01, 1 / 3, 2 / 3, 1.01], labels=["lower third", "middle third", "upper third"])
    cod = sl[sl.code.isin(["1", "2", "1.2"])]
    t3 = pd.crosstab(cod.code, cod.third, normalize="index").mul(100).round(1)
    t3["slices"] = cod.code.value_counts(); t3["patients"] = cod.groupby("code").patient_group.nunique()
    t3["median position"] = cod.groupby("code").position.median().round(2)
    print(t3.to_string()); LINES.append("code by height (% of the code's slices; 0 = lowest slice)\n" + t3.to_string())
    t3.reset_index().to_csv(OUT / "tables" / "codes_by_height.csv", index=False)
    for c in t3.index:
        put(f"code {c}: slices / patients / median position", f"{t3.loc[c, 'slices']} / {t3.loc[c, 'patients']} / {t3.loc[c, 'median position']}")
    # images inside X
    put("cohort image width (px)", q(sl.width)); put("cohort image height (px)", q(sl.height))
    put("cohort head fraction of the frame", f"median {sl.head_fraction.median():.2f}")
    # folds
    fold_rows = []
    for k in sorted(cv.fold.unique()):
        ids = cv[(cv.fold == k) & cv.patient_group.isin(pat.index)].patient_group
        p = pat.loc[pat.index.isin(ids)]; s = sl[sl.patient_group.isin(ids)]
        fold_rows.append({"Fold": int(k) + 1, "Patients": len(p), "Ischemic": int(p.label.sum()), "No stroke": int((1 - p.label).sum()),
                          "Thin protocol": int((p.protocol == "thin").sum()), "Slices": len(s), "Ischemic slices": int(s.label.sum())})
    F = pd.DataFrame(fold_rows); print(F.to_string(index=False)); LINES.append(F.to_string(index=False))
    tex(F, OUT / "tables" / "tab_folds.tex", "patient-level folds of cohort")
    return sl, pat, E


def figures(sl, pat, E, zf_names, zf):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
    F = OUT / "figures"
    blue, orange, grey = "#2B6CB0", "#C2410C", "#7A7A7A"
    # 1. slices per patient, by class and protocol
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    p = pat.sort_values(["label", "slices"], ascending=[False, True])
    ax.bar(range(len(p)), p.slices, color=[orange if l else blue for l in p.label], width=0.85)
    ax.set_xlabel("Patient (sorted)"); ax.set_ylabel("Slices"); ax.set_xticks([])
    ax.axhline(100, color=grey, lw=0.8, ls="--"); ax.text(1, 104, "thin protocol above 100 slices", color=grey, fontsize=7)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=orange), plt.Rectangle((0, 0), 1, 1, color=blue)],
              labels=["Ischemic stroke", "No stroke"], frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(F / "fig_slices_per_patient.pdf"); fig.savefig(F / "fig_slices_per_patient.png", dpi=200); plt.close(fig)
    # 2. lesion extent: labelled block along the head, one line per ischemic scan
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    Es = E.sort_values("start").reset_index(drop=True)
    for i, r in Es.iterrows():
        ax.plot([0, 1], [i, i], color="#DDDDDD", lw=1.2)
        ax.plot([r.start, r.end], [i, i], color=orange, lw=2.4, solid_capstyle="butt")
    ax.set_xlabel("Position in the scan (0 = lowest slice, 1 = highest slice)"); ax.set_ylabel("Ischemic scan")
    ax.set_yticks([]); ax.set_xlim(-0.02, 1.02)
    fig.tight_layout(); fig.savefig(F / "fig_lesion_position.pdf"); fig.savefig(F / "fig_lesion_position.png", dpi=200); plt.close(fig)
    # 3. code 1 vs code 2 by height
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    for c, col in [("1", orange), ("2", blue)]:
        v = sl[sl.code == c].position
        if len(v):
            ax.hist(v, bins=np.linspace(0, 1, 11), alpha=0.6, color=col, label=f"code {c} ({len(v)} slices)", density=True)
    ax.set_xlabel("Position in the scan (0 = lowest, 1 = highest)"); ax.set_ylabel("Density"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(F / "fig_codes_by_height.pdf"); fig.savefig(F / "fig_codes_by_height.png", dpi=200); plt.close(fig)
    # 4. example slices (dataset under CC BY 4.0): one no-stroke patient, one code-1 slice, one code-2 slice
    ex = []
    for title, sub in [("No stroke", sl[(sl.label == 0) & sl.patient_group.isin(pat[pat.label == 0].index)]),
                       ("Ischemic, code 1", sl[sl.code == "1"]), ("Ischemic, code 2", sl[sl.code == "2"])]:
        if len(sub):
            r = sub.iloc[(sub.position - 0.5).abs().argsort().iloc[0]] if title == "No stroke" else sub.iloc[len(sub) // 2]
            ex.append((title, r))
    if ex:
        fig, axs = plt.subplots(1, len(ex), figsize=(2.2 * len(ex), 2.4))
        for a, (title, r) in zip(np.atleast_1d(axs), ex):
            a.imshow(Image.open(r.path).convert("L"), cmap="gray"); a.set_title(title, fontsize=9); a.axis("off")
        fig.tight_layout(); fig.savefig(F / "fig_examples.pdf"); fig.savefig(F / "fig_examples.png", dpi=200); plt.close(fig)
        put("example slices (file names)", ", ".join(f"{t}: {Path(r.path).name}" for t, r in ex))


def main():
    global OUT
    cfg = load_config("base")
    OUT = Path(cfg["paths"]["output_dir"]) / OUT_NAME
    (OUT / "tables").mkdir(parents=True, exist_ok=True); (OUT / "figures").mkdir(parents=True, exist_ok=True)
    zf = zipfile.ZipFile(cfg["paths"]["caule_zip"])
    raw = part_a(cfg, zf)
    clean = part_b(cfg, raw)
    clean = part_c(cfg, clean)
    sl, pat, E = part_d(S.load_cfg("split_patient_densenet121"), clean)
    figures(sl, pat, E, None, zf)
    (OUT / "summary.txt").write_text("\n".join(LINES) + "\n")
    print(f"\nsaved: {OUT / 'summary.txt'}, {OUT / 'tables'}, {OUT / 'figures'}")


if __name__ == "__main__":
    main()

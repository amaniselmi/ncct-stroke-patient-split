"""
Slice model on the 79 CAULE patients: 5-fold cross-validation with a PATIENT-level split (all slices of a patient
in one fold) or an IMAGE-level split (slices shuffled into folds, ignoring the patient). With the same config
family, only the split changes: same slices, model, training settings and seeds.

    python slice_study.py folds --config split_patient_densenet121   # print and check the folds
    python slice_study.py smoke --config split_patient_densenet121   # two short epochs on one fold
    python slice_study.py train --config split_patient_densenet121   # all folds and seeds

Runs: <output_dir>/runs/<config>/fold<k>/<start>/seed<s>/ with best.pt, val_predictions.csv (validation slices),
test_predictions.csv (test slices of the fold and, if x.externals is set, every CPAISD slice) and done.json.
The folds of the paper are in folds/; if a fold file is missing, new folds are drawn with the same rules.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import train as T
from data import load_config

FOLD_DIR = Path(__file__).resolve().parent / "folds"


def load_cfg(name):
    return load_config(name)


def out_root(cfg):
    return Path(cfg["paths"]["output_dir"])


def runs_root(cfg):
    return out_root(cfg) / "runs" / cfg["name"]


def starts(cfg):
    return cfg["x"].get("starts", ["IT"])


# ---------------------------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------------------------
def caule_slices(cfg):
    """CAULE slices of the study: patients with a hemorrhagic code, alone or with ischemic codes, are removed
    entirely; label 1 = ischemic slice, 0 = slice without stroke. Stratum = patient type x acquisition protocol."""
    d = pd.read_csv(out_root(cfg) / cfg["x"].get("caule_manifest", "caule_manifest.csv"),
                    dtype={"patient_group": str, "code": str})
    code = d.code.astype(str)
    hem = code.str.contains("4")
    has_hem = d.patient_group.map(hem.groupby(d.patient_group).any())
    has_isch = d.patient_group.map(code.str.contains("1|2").groupby(d.patient_group).any())
    d = d[~has_hem].copy()
    d["patient_type"] = np.where(has_isch[~has_hem], "ischemic", "normal")
    d["stratum"] = d.patient_type + "_" + d.protocol
    d["label"] = (d.code != cfg["caule"]["no_stroke_code"]).astype(int)
    return pd.DataFrame({"path": d.path, "label": d.label, "patient_group": d.patient_group, "source": "caule",
                         "patient_type": d.patient_type, "protocol": d.protocol, "stratum": d.stratum}).reset_index(drop=True)


def cpaisd_slices(cfg):
    """CPAISD slices (external test, all patients with ischemic stroke): label 1 = slice with a visible lesion."""
    d = pd.read_csv(out_root(cfg) / "cpaisd" / "cpaisd_manifest.csv", dtype={"study": str})
    d = d[(d.is_empty == 0) & (d.main == 1)]
    return pd.DataFrame({"path": d.path, "label": d.label_core.astype(int), "patient_group": "cpaisd_" + d.study,
                         "source": "cpaisd", "patient_type": "ischemic", "protocol": "n/a"}).reset_index(drop=True)


def _fold_file(cfg, kind):
    name = f"{kind}_folds_seed{cfg['x']['split_seed']}.csv"
    return FOLD_DIR / name if (FOLD_DIR / name).exists() else out_root(cfg) / "folds" / name


def patient_folds(cfg):
    """Patient-level folds: patient_group, stratum, fold (test fold), val_<k> (1 = validation patient when fold k
    is the test fold). Stratified by stratum; validation = val_fraction of the other folds, per stratum."""
    X = cfg["x"]; K = X["n_folds"]; f = _fold_file(cfg, "patient")
    if f.exists():
        return pd.read_csv(f, dtype={"patient_group": str})
    pat = caule_slices(cfg).groupby("patient_group").stratum.first().reset_index()
    rng = np.random.default_rng(X["split_seed"])
    pat["fold"] = -1
    for _, g in pat.groupby("stratum"):
        idx = rng.permutation(g.index.values)
        pat.loc[idx, "fold"] = np.arange(len(idx)) % K
    for k in range(K):
        pat[f"val_{k}"] = 0
        r = np.random.default_rng(X["split_seed"] + 1 + k)
        for _, g in pat[pat.fold != k].groupby("stratum"):
            idx = r.permutation(g.index.values)
            pat.loc[idx[:int(round(X["val_fraction"] * len(idx)))], f"val_{k}"] = 1
    f.parent.mkdir(parents=True, exist_ok=True); pat.to_csv(f, index=False)
    return pat


def image_folds(cfg):
    """Image-level folds of the same slices: stratified by slice label, ignoring the patient; validation =
    val_fraction of the slices of the other folds (per label). No slice is in two sets, but almost every test
    patient also has slices in training. Returns the slices with columns fold and val_<k>."""
    X = cfg["x"]; K = X["n_folds"]
    base = caule_slices(cfg)
    base = base[base.patient_group.isin(patient_folds(cfg).patient_group)].reset_index(drop=True)
    key = base.path.map(lambda p: Path(p).name)                          # image file name (unique in CAULE)
    f = _fold_file(cfg, "image")
    if not f.exists():
        rng = np.random.default_rng(X["split_seed"])
        fold = np.full(len(base), -1)
        for _, g in base.groupby("label"):
            idx = rng.permutation(g.index.values)
            fold[idx] = np.arange(len(idx)) % K
        sp = pd.DataFrame({"image": key, "fold": fold})
        for k in range(K):
            r = np.random.default_rng(X["split_seed"] + 1 + k); v = np.zeros(len(base), dtype=int)
            for _, g in base[fold != k].groupby("label"):
                idx = r.permutation(g.index.values)
                v[idx[:int(round(X["val_fraction"] * len(idx)))]] = 1
            sp[f"val_{k}"] = v
        f.parent.mkdir(parents=True, exist_ok=True); sp.to_csv(f, index=False)
    sp = pd.read_csv(f).set_index("image").reindex(key.values)
    assert sp.fold.notna().all() and len(sp) == len(base), "image fold file does not match the slices"
    return pd.concat([base, sp.reset_index(drop=True).astype(int)], axis=1)


def fold_tables(cfg):
    """{fold: CAULE slices of the study with a column split = train / val / test}."""
    K = cfg["x"]["n_folds"]; out = {}
    if cfg["x"]["split_unit"] == "image":
        s = image_folds(cfg)
        for k in range(K):
            out[k] = s.assign(split=np.where(s.fold == k, "test", np.where(s[f"val_{k}"] == 1, "val", "train")))
    else:
        cv = patient_folds(cfg); sl = caule_slices(cfg)
        for k in range(K):
            sp = cv.set_index("patient_group")
            lab = np.where(sp.fold == k, "test", np.where(sp[f"val_{k}"] == 1, "val", "train"))
            m = dict(zip(sp.index, lab))
            d = sl[sl.patient_group.isin(m)].copy(); d["split"] = d.patient_group.map(m)
            for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:        # no patient in two sets
                assert not set(d[d.split == a].patient_group) & set(d[d.split == b].patient_group)
            out[k] = d
    return {k: v.drop(columns=[c for c in v.columns if c == "fold" or c.startswith("val_")]) for k, v in out.items()}


def report(cfg, tables):
    print(f"===== {cfg['name']}: {cfg['x']['split_unit']}-level split =====")
    for k, d in tables.items():
        te, tr = set(d[d.split == "test"].patient_group), set(d[d.split == "train"].patient_group)
        n = d.split.value_counts()
        print(f"fold {k}: train {n.get('train', 0)} / val {n.get('val', 0)} / test {n.get('test', 0)} slices; "
              f"test patients {len(te)}, of which also in training {len(te & tr)}")


# ---------------------------------------------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------------------------------------------
def teknofest_checkpoint(cfg):
    return out_root(cfg) / cfg["paths"]["runs_name"] / "pretrain_imagenet" / "best.pt"


def load_trained(cfg, base, run_dir, device):
    model = T.build_model(cfg, base, 2)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu")["model"])
    return model.to(device)


def run_one(cfg, df, start, seed, k, device, smoke=None):
    out = (out_root(cfg) / "smoke" / cfg["name"] if smoke else runs_root(cfg)) / f"fold{k}" / start / f"seed{seed}"
    if (out / "done.json").exists():
        print(f"[fold {k} {start} seed {seed}] done - skipped"); return
    out.mkdir(parents=True, exist_ok=True); T.set_seed(seed)
    tr = df[df.split == "train"].reset_index(drop=True); va = df[df.split == "val"].reset_index(drop=True)
    print(f"[fold {k} {start} seed {seed}] train {tr.patient_group.nunique()} patients / {len(tr)} slices, "
          f"val {va.patient_group.nunique()} / {len(va)}")
    base = T.BASE[start]
    ck = teknofest_checkpoint(cfg) if start == "IT" else None
    if ck is not None and not ck.exists():
        raise FileNotFoundError(f"{ck}: run `python train.py pretrain --init imagenet` with this backbone first")
    sampler = T.PatientBalancedSampler(tr.label, tr.patient_group, len(tr), seed)
    train_dl = T.loader(T.SliceDataset(tr.path, tr.label, cfg, base, True), cfg, sampler)
    val_dl = T.loader(T.SliceDataset(va.path, va.label, cfg, base, False), cfg)
    model = T.build_model(cfg, base, 2, ck).to(device)
    best = T.fit(model, train_dl, val_dl, va.label.values, cfg, out, 2 if smoke else cfg["training"]["finetune_max_epochs"],
                 cfg["training"]["patience"], device, smoke, T.lr_for(cfg, base))
    st = torch.load(out / "best.pt", map_location="cpu")
    model.load_state_dict(st["model"])
    cols = ["source", "patient_group", "patient_type", "path", "label", "prob_stroke"]

    def pred(d):
        return d.assign(prob_stroke=T.predict(model, T.loader(T.SliceDataset(d.path, d.label, cfg, base, False), cfg),
                                              device)[:, 1])
    pred(va)[cols].to_csv(out / "val_predictions.csv", index=False)
    tests = [("caule_test", df[df.split == "test"])] + \
            [(f"external_{e}", cpaisd_slices(cfg)) for e in cfg["x"].get("externals", [])]
    preds = []
    for name, te in tests:
        te = te.sample(min(len(te), 64), random_state=0) if smoke else te
        preds.append(pred(te).assign(test_set=name)[["test_set"] + cols])
    pd.concat(preds).to_csv(out / "test_predictions.csv", index=False)
    json.dump({"config": cfg["name"], "start": start, "seed": seed, "fold": k, "best_val_macro_f1": best,
               "best_epoch": int(st["epoch"])}, open(out / "done.json", "w"), indent=1)


def run_dirs(cfg):
    """{(start, seed): [(fold, run folder), ...]} of the finished runs of a config."""
    out = {}
    for f in sorted(runs_root(cfg).glob("fold*/*/seed*/done.json")):
        d = f.parent
        out.setdefault((d.parts[-2], int(d.name[4:])), []).append((int(d.parts[-3][4:]), d))
    return out


def main():
    ap = argparse.ArgumentParser(description="slice model with a patient-level or an image-level split")
    ap.add_argument("command", choices=["folds", "smoke", "train"])
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    tables = fold_tables(cfg)
    report(cfg, tables)
    if a.command == "folds":
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.command == "smoke":
        import shutil
        shutil.rmtree(out_root(cfg) / "smoke" / cfg["name"], ignore_errors=True)
        run_one(cfg, tables[0], starts(cfg)[0], 0, 0, device, smoke=5)
        print("\nSMOKE TEST PASSED"); return
    for seed in cfg["x"]["seeds"]:                    # complete seeds first
        for k, df in tables.items():
            for start in starts(cfg):
                run_one(cfg, df, start, seed, k, device)


if __name__ == "__main__":
    main()

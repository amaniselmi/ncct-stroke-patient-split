"""
Four-class results (no stroke, anterior ischemic, posterior ischemic, hemorrhagic): replication of the
image-level protocol of the dataset authors, and the same task with patient-level cross-validation.

    python replication.py --config fourclass_image_replication   # image-level replication
    python replication.py --config fourclass_patient             # patient-level cross-validation
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from data import load_config
from evaluate import bootstrap_weights

K = 4
NAMES = ["no stroke", "anterior ischemic", "posterior ischemic", "hemorrhagic"]
COMPARISONS = [("C1", "RT", "R"), ("C2", "IT", "I"), ("C3", "R", "I")]


def conf_per_patient(df, patients):
    """(n_patients, K, K) confusion matrices: [true, predicted]."""
    g = pd.Categorical(df.patient_group, categories=patients).codes
    out = np.zeros((len(patients), K, K))
    np.add.at(out, (g, df.label.values.astype(int), df.pred.values.astype(int)), 1)
    return out


def metrics(c):
    """c: (..., K, K) -> dict of arrays (accuracy, macro F1, F1 per class, binary macro F1)."""
    tp = np.diagonal(c, axis1=-2, axis2=-1)
    fp, fn = c.sum(-2) - tp, c.sum(-1) - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
        r = {"accuracy": tp.sum(-1) / c.sum((-2, -1)), "macro_f1": f1.mean(-1)}
        for k in range(K):
            r[f"F1 {NAMES[k]}"] = f1[..., k]
        # binary view: no stroke (0) vs any stroke (1-3)
        tn = c[..., 0, 0]; fp_b = c[..., 0, 1:].sum(-1); fn_b = c[..., 1:, 0].sum(-1); tp_b = c[..., 1:, 1:].sum((-2, -1))
        f_pos = 2 * tp_b / (2 * tp_b + fp_b + fn_b); f_neg = 2 * tn / (2 * tn + fn_b + fp_b)
        r["binary macro_f1"] = (f_pos + f_neg) / 2
    return r


def seed_mean(conf, W=None):
    """conf: (S, P, K, K). Pooled over patients (optionally bootstrap-weighted), metrics averaged over seeds."""
    tot = conf.sum(1) if W is None else np.einsum("bp,spij->bsij", W, conf)
    return {k: v.mean(-1) for k, v in metrics(tot).items()}


def load(folder, n_folds, single=False):
    out = {}
    for sd in sorted({p.name for p in folder.glob("fold*/seed*")}):
        files = [folder / "fold0" / sd / "test_predictions.csv"] if single else \
                [folder / f"fold{k}" / sd / "test_predictions.csv" for k in range(n_folds)]
        if all(f.exists() for f in files):
            x = pd.concat([pd.read_csv(f, dtype={"patient_group": str, "code": str}) for f in files], ignore_index=True)
            assert "pred" in x, f"{folder}: not a four-class run"
            assert np.isfinite(x[[f"prob_{k}" for k in range(K)]].values).all(), "NaN predictions"
            out[sd] = x
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    root = Path(cfg["paths"]["output_dir"]) / cfg["paths"]["runs_name"]
    res = Path(cfg["paths"]["output_dir"]) / cfg["paths"]["results_name"]
    res.mkdir(parents=True, exist_ok=True)
    n = cfg["folds"]["n_folds"]
    pd.set_option("display.width", 200)

    # ---------- patient-level CV ----------
    runs = {s: load(root / "finetune" / s, n) for s in cfg["training"]["starts"]}
    runs = {s: r for s, r in runs.items() if r}
    if runs:
        common = sorted(set.intersection(*[set(r) for r in runs.values()]))
        print(f"===== FOUR CLASSES, PATIENT-LEVEL 5-FOLD CV (seeds with all folds for every start: {common}) =====")
        first = runs[next(iter(runs))][common[0]]
        patients = sorted(first.patient_group.unique())
        print(f"{len(first)} slices, {len(patients)} patients; class counts: "
              + ", ".join(f"{NAMES[k]} {int((first.label == k).sum())}" for k in range(K)))
        conf = {s: np.stack([conf_per_patient(r[sd], patients) for sd in common]) for s, r in runs.items()}
        table = pd.DataFrame({s: seed_mean(c) for s, c in conf.items()}).T
        print(table.round(3).to_string()); table.round(4).to_csv(res / "four_class_patient_cv.csv")
        W = bootstrap_weights(len(patients))
        rows = []
        for name, a, b in COMPARISONS:
            if a in conf and b in conf:
                ma, mb = seed_mean(conf[a], W), seed_mean(conf[b], W)
                for m in ["macro_f1", "accuracy"]:
                    d = ma[m] - mb[m]; lo, hi = np.percentile(d, [2.5, 97.5])
                    rows.append({"comparison": f"{name} {a} vs {b}", "metric": m,
                                 "difference": seed_mean(conf[a])[m] - seed_mean(conf[b])[m], "ci_low": lo, "ci_high": hi,
                                 "verdict": "clear improvement" if lo > 0 else ("clearly worse" if hi < 0 else "no clear difference")})
        if rows:
            print("\nPaired comparisons (95% CI, patient-clustered bootstrap):")
            c = pd.DataFrame(rows); print(c.round(3).to_string(index=False)); c.round(4).to_csv(res / "four_class_comparisons.csv", index=False)
        # confusion matrix of the best start (row-normalised, mean over seeds)
        best = table.macro_f1.idxmax()
        cm = conf[best].sum(1).mean(0); cm = cm / cm.sum(1, keepdims=True)
        print(f"\nConfusion matrix of {best} (rows = true class, share of its slices):")
        print(pd.DataFrame(cm, index=NAMES, columns=NAMES).round(2).to_string())

    # ---------- image-level replication ----------
    ag = {s: load(root / "image_split" / s, n, single=True) for s in cfg["training"]["starts"]}
    ag = {s: r for s, r in ag.items() if r}
    for s, r in ag.items():
        rows = []
        for sd, x in r.items():
            c = np.zeros((K, K)); np.add.at(c, (x.label.values.astype(int), x.pred.values.astype(int)), 1)
            rows.append({"seed": sd, **{k: float(v) for k, v in metrics(c).items()}})
        t = pd.DataFrame(rows).set_index("seed")
        print(f"\n===== FOUR CLASSES, PUBLISHED IMAGE-LEVEL PROTOCOL ({s}, {len(r)} seeds, test {len(x)} slices) =====")
        print(t.round(3).to_string())
        print("mean :", t.mean().round(3).to_dict())
        t.round(4).to_csv(res / f"four_class_image_split_{s}.csv")


if __name__ == "__main__":
    main()

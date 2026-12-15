"""
External test on CPAISD (112 patients with ischemic stroke, another hospital, never used for training or model
selection). Every fold and seed model (25 per model) predicts the complete scans (external_full.py), threshold 0.5.
  slice level (slices with an ischemic core versus slices without any lesion; penumbra-only slices left out):
      macro F1, AUC and specificity on the lesion-free slices, mean over the 25 models;
  patient level, on the complete scans (no slice removed on the basis of the annotation):
      share of the stroke patients detected (slice models: adjacency rule). For each patient, the share of the 25
      models that detect it; mean over patients = sensitivity, 95% CI by resampling the patients;
      location: share of the detections in which a positive pair of adjacent slices touches a slice with core
      (and a slice with any annotated lesion, core or penumbra);
      ensemble: the 25 models' probabilities are averaged per slice (MIL: per patient), the same rule is applied
      at 0.5, and the sensitivity of this ensemble is given with a 95% Wilson confidence interval.

    python external_full.py      # first, once
    python external_test.py
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import mil_study as M
import slice_study as S
from evaluate import metrics_from_counts

SLICE_MODELS = [("DenseNet121", "split_patient_densenet121"), ("ResNet50", "split_patient_resnet50"),
                ("ResNet18", "split_patient_resnet18"), ("EfficientNet-B0", "split_patient_efficientnet_b0")]


def full_runs(cfg, run_dirs):
    out = []
    for d in run_dirs:
        f = S.out_root(cfg) / "external_full" / d.relative_to(S.out_root(cfg)) / "predictions.csv"
        if not f.exists():
            raise SystemExit(f"{f} is missing: run `python external_full.py` first")
        out.append(pd.read_csv(f, dtype={"patient_group": str}))
    return out


def wilson(k, n, z=1.959964):
    p = k / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / (1 + z * z / n), (c + h) / (1 + z * z / n)


def slice_scores(g):
    m = g[g.main == 1]
    p, y = (m.prob_stroke >= 0.5).astype(int), m.core.astype(int)
    c = np.array([((p == 1) & (y == 1)).sum(), ((p == 1) & (y == 0)).sum(),
                  ((p == 0) & (y == 1)).sum(), ((p == 0) & (y == 0)).sum()], float)
    return float(metrics_from_counts(c)["macro_f1"]), roc_auc_score(y, m.prob_stroke), c[3] / (c[1] + c[3])


def adjacency_with_location(g):
    """Adjacency rule on the complete scan: detected = two neighboring slices both >= 0.5; on_core = at least one
    such positive pair contains a slice with an ischemic core; on_lesion = with core or penumbra (main == 0)."""
    g = g.assign(scan=g.path.map(M.scan_id), slice_no=g.path.map(M.slice_number)).sort_values(
        ["patient_group", "scan", "slice_no"])
    pos = (g.prob_stroke >= 0.5).values; core = g.core.values.astype(bool)
    lesion = core | (g.main.values == 0) if "main" in g else core
    same = np.r_[False, g.scan.values[1:] == g.scan.values[:-1]]
    pair = np.r_[False, pos[1:] & pos[:-1]] & same
    touch = pair & np.r_[False, core[1:] | core[:-1]]
    touch_l = pair & np.r_[False, lesion[1:] | lesion[:-1]]
    t = g.assign(pair=pair, touch=touch, touch_l=touch_l).groupby("patient_group")[["pair", "touch", "touch_l"]].any()
    return t.pair.astype(int), (t.touch.astype(int), t.touch_l.astype(int))


def summary(name, detections, rng, ens, slice_rows=None, touches=None):
    mat = pd.concat(detections, axis=1).fillna(0).values             # patients x models
    rate = mat.mean(axis=1)
    boots = [rate[rng.integers(0, len(rate), len(rate))].mean() for _ in range(2000)]
    k, n = int(ens.sum()), len(ens); lo, hi = wilson(k, n)
    row = {"model": name, "models": mat.shape[1], "patients": len(rate)}
    if slice_rows:
        f1, auc, spec = np.array(slice_rows).mean(0)
        row.update({"slice macro F1": f"{f1:.3f}", "slice AUC": f"{auc:.3f}", "slice specificity": f"{spec:.3f}"})
    row.update({"detected (mean)": f"{rate.sum():.1f}", "sensitivity": f"{rate.mean():.3f}",
                "95% CI": f"[{np.percentile(boots, 2.5):.3f}, {np.percentile(boots, 97.5):.3f}]",
                "ensemble detected": f"{k} / {n}", "ensemble sensitivity [Wilson 95% CI]": f"{k / n:.3f} [{lo:.3f}, {hi:.3f}]"})
    if touches:
        det = mat.sum()
        for j, nm in [(0, "core"), (1, "any lesion")]:
            tch = pd.concat([t[j] for t in touches], axis=1).fillna(0).values.sum()
            row[f"detections touching {nm}"] = f"{100 * tch / det:.1f}%"
    return row


def main():
    rng = np.random.default_rng(0); rows = []
    for bb, cfg_name in SLICE_MODELS:
        cfg = S.load_cfg(cfg_name)
        dirs = [d for (st, _), lst in sorted(S.run_dirs(cfg).items()) if st == "IT" for _, d in lst]
        if not dirs:
            rows.append({"model": f"{bb}, slice model (not found)"}); continue
        runs = full_runs(cfg, dirs)
        loc = [adjacency_with_location(g) for g in runs]
        ens_p = pd.concat(runs).groupby(["patient_group", "path"], as_index=False).agg(
            prob_stroke=("prob_stroke", "mean"), core=("core", "first"), main=("main", "first"))
        ens = adjacency_with_location(ens_p)[0]
        rows.append(summary(f"{bb}, slice model", [d for d, _ in loc], rng, ens,
                            [slice_scores(g) for g in runs], [t for _, t in loc]))
    mcfg = M.load_cfg()
    dirs = [d for ds in M.runs_of(mcfg, "attention").values() for d in ds]
    if dirs:
        runs = [g.set_index("patient_group").prob_stroke for g in full_runs(mcfg, dirs)]
        ens = pd.concat(runs, axis=1).mean(axis=1).ge(0.5).astype(int)
        rows.append(summary("DenseNet121, MIL attention", [r.ge(0.5).astype(int) for r in runs], rng, ens))
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 20)
    print("===== CPAISD: 112 stroke patients, complete scans, every fold and seed model, threshold 0.5 =====")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()

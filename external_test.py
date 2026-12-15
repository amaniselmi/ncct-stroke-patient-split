"""
External test on CPAISD (112 patients with ischemic stroke, another hospital, never used for training or
model selection). Every fold and seed model (25 per model) predicts all CPAISD patients without any change,
threshold 0.5.
  slice level: macro F1 of slices with and without a visible lesion (mean over the 25 models);
  patient level: share of the stroke patients detected (slice models: adjacency rule). For each patient, the share
  of the 25 models that detect it; mean over patients = sensitivity, 95% CI by resampling the patients;
  ensemble: the 25 models' probabilities are averaged per slice (MIL: per patient), the same rule is applied at 0.5,
  and the sensitivity of this ensemble is given with a 95% Wilson confidence interval.

    python external_test.py
"""
import numpy as np
import pandas as pd

import analysis_utils as A
import mil_study as M
from evaluate import metrics_from_counts

SLICE_MODELS = [("DenseNet121", "split_patient_densenet121"), ("ResNet50", "split_patient_resnet50"),
                ("ResNet18", "split_patient_resnet18"), ("EfficientNet-B0", "split_patient_efficientnet_b0")]


def slice_macro_f1(g):
    p, y = (g.prob_stroke >= 0.5).astype(int), g.label.astype(int)
    c = np.array([((p == 1) & (y == 1)).sum(), ((p == 1) & (y == 0)).sum(),
                  ((p == 0) & (y == 1)).sum(), ((p == 0) & (y == 0)).sum()], float)
    return float(metrics_from_counts(c)["macro_f1"])


def wilson(k, n, z=1.959964):
    p = k / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / (1 + z * z / n), (c + h) / (1 + z * z / n)


def ensemble_slices(runs):
    """Mean slice probability over the fold and seed models -> adjacency decision per patient."""
    d = pd.concat(runs).groupby(["patient_group", "path"], as_index=False).prob_stroke.mean()
    return A.adjacency_decision(d).set_index("patient_group").pred


def summary(name, detections, f1s, rng, ens=None):
    mat = pd.concat(detections, axis=1).fillna(0).values            # patients x models
    rate = mat.mean(axis=1)
    boots = [rate[rng.integers(0, len(rate), len(rate))].mean() for _ in range(2000)]
    return {"model": name, "models": mat.shape[1], "patients": len(rate),
            "slice macro F1": f"{np.mean(f1s):.3f}" if f1s else "--",
            "patients detected (mean)": f"{rate.sum():.1f}", "sensitivity": f"{rate.mean():.3f}",
            "95% CI": f"[{np.percentile(boots, 2.5):.3f}, {np.percentile(boots, 97.5):.3f}]",
            **ensemble_cols(ens)}


def ensemble_cols(ens):
    if ens is None:
        return {}
    k, n = int(ens.sum()), len(ens); lo, hi = wilson(k, n)
    return {"ensemble detected": f"{k} / {n}", "ensemble sensitivity [Wilson 95% CI]": f"{k / n:.3f} [{lo:.3f}, {hi:.3f}]"}


def main():
    rng = np.random.default_rng(0); rows = []
    for bb, cfg_name in SLICE_MODELS:
        runs = A.external_runs(cfg_name)
        if not runs:
            rows.append({"model": f"{bb}, slice model (not found)"}); continue
        dets = [A.adjacency_decision(g).set_index("patient_group").pred for g in runs]
        rows.append(summary(f"{bb}, slice model", dets, [slice_macro_f1(g) for g in runs], rng, ensemble_slices(runs)))
    cfg = M.load_cfg()
    dets, probs = [], []
    for dirs in M.runs_of(cfg, "attention").values():
        for r in dirs:
            d = pd.read_csv(r / "external_predictions.csv", dtype={"patient_group": str})
            d = d[d.source == "cpaisd"]
            dets.append(d.set_index("patient_group").prob_stroke.ge(0.5).astype(int))
            probs.append(d.set_index("patient_group").prob_stroke)
    ens = pd.concat(probs, axis=1).mean(axis=1).ge(0.5).astype(int) if probs else None
    rows.append(summary("DenseNet121, MIL attention", dets, [], rng, ens) if dets else {"model": "MIL attention (not found)"})
    pd.set_option("display.width", 220)
    print("===== CPAISD: 112 stroke patients, every fold and seed model, threshold 0.5 =====")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()

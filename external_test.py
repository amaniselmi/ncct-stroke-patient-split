"""
External test on CPAISD (112 patients with ischemic stroke, another hospital, never used for training or
model selection). Every fold and seed model (25 per model) predicts all CPAISD patients without any change,
threshold 0.5.
  slice level: macro F1 of slices with and without a visible lesion (mean over the 25 models);
  patient level: share of the stroke patients detected (slice models: adjacency rule). For each patient, the share
  of the 25 models that detect it; mean over patients = sensitivity, 95% CI by resampling the patients.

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


def summary(name, detections, f1s, rng):
    mat = pd.concat(detections, axis=1).fillna(0).values            # patients x models
    rate = mat.mean(1)
    boots = [rate[rng.integers(0, len(rate), len(rate))].mean() for _ in range(2000)]
    return {"model": name, "models": mat.shape[1], "patients": len(rate),
            "slice macro F1": f"{np.mean(f1s):.3f}" if f1s else "--",
            "patients detected (mean)": f"{rate.sum():.1f}", "sensitivity": f"{rate.mean():.3f}",
            "95% CI": f"[{np.percentile(boots, 2.5):.3f}, {np.percentile(boots, 97.5):.3f}]"}


def main():
    rng = np.random.default_rng(0); rows = []
    for bb, cfg_name in SLICE_MODELS:
        runs = A.external_runs(cfg_name)
        if not runs:
            rows.append({"model": f"{bb}, slice model (not found)"}); continue
        dets = [A.adjacency_decision(g).set_index("patient_group").pred for g in runs]
        rows.append(summary(f"{bb}, slice model", dets, [slice_macro_f1(g) for g in runs], rng))
    cfg = M.load_cfg()
    dets = []
    for dirs in M.runs_of(cfg, "attention").values():
        for r in dirs:
            d = pd.read_csv(r / "external_predictions.csv", dtype={"patient_group": str})
            d = d[d.source == "cpaisd"]
            dets.append(d.set_index("patient_group").prob_stroke.ge(0.5).astype(int))
    rows.append(summary("DenseNet121, MIL attention", dets, [], rng) if dets else {"model": "MIL attention (not found)"})
    pd.set_option("display.width", 220)
    print("===== CPAISD: 112 stroke patients, every fold and seed model, threshold 0.5 =====")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()

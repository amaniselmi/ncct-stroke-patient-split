"""
Starting weights of the slice model: ImageNet, RadImageNet, and ImageNet followed by TEKNOFEST pre-training (same
patients, folds and seeds; patient-level split). Macro F1 per slice and per patient (adjacency rule), and the
paired differences with their 95% CIs (patient bootstrap). DenseNet121 and ResNet50. No training.

    python pretraining.py
"""
import pandas as pd

import analysis_utils as A
from evaluate import bootstrap_weights, metrics_from_counts

STARTS = {b: {"ImageNet": (f"start_{b}", "I"), "RadImageNet": (f"start_{b}", "R"),
              "ImageNet -> TEKNOFEST": (f"split_patient_{b}", "IT")} for b in ["densenet121", "resnet50"]}
PAIRS = [("ImageNet -> TEKNOFEST", "ImageNet"), ("ImageNet -> TEKNOFEST", "RadImageNet"), ("RadImageNet", "ImageNet")]


def main():
    rows, diffs = [], []
    for bb, starts in STARTS.items():
        per = {k: A.per_seed(f, st) for k, (f, st) in starts.items()}
        per = {k: p for k, p in per.items() if p}
        if len(per) < 2:
            rows.append({"backbone": bb, "start": "not finished"}); continue
        ref = next(iter(per.values())); s0 = next(iter(ref))
        pats = sorted(ref[s0].patient_group.unique()); W = bootstrap_weights(len(pats))
        C = {(lvl, k): f(per[k], pats) for k in per for lvl, f in [("slice", A.slice_counts), ("patient", A.patient_counts)]}
        for (lvl, k), c in C.items():
            v = metrics_from_counts(c.sum(1))["macro_f1"]
            rows.append({"backbone": bb, "scored per": lvl, "start": k, "seeds": len(c),
                         "macro F1": f"{v.mean():.3f} ± {v.std(ddof=1):.3f}"})
        for lvl in ["slice", "patient"]:
            for b, a in PAIRS:
                if (lvl, b) in C and (lvl, a) in C:
                    d, lo, hi, _ = A.paired(C[(lvl, b)], C[(lvl, a)], W, "macro_f1")
                    diffs.append({"backbone": bb, "scored per": lvl, "comparison": f"{b} - {a}", "difference": d,
                                  "ci_low": lo, "ci_high": hi, "verdict": A.verdict(lo, hi)})
    pd.set_option("display.width", 200)
    print("===== STARTING WEIGHTS: macro F1 (mean ± SD over seeds, threshold 0.5) =====")
    print(pd.DataFrame(rows).sort_values(["backbone", "scored per"]).to_string(index=False))
    print("\n===== paired macro F1 difference (95% CI, patient bootstrap) =====")
    print(pd.DataFrame(diffs).round(3).to_string(index=False))


if __name__ == "__main__":
    main()

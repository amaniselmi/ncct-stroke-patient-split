"""
Patient-level versus image-level split, at slice and patient level (threshold 0.5, adjacency rule): macro F1 for
the four backbones (main partition, 5 seeds) and for two more fold partitions (DenseNet121 and ResNet50, 3 seeds),
with the paired difference image - patient split and its 95% CI (patient bootstrap, 2,000 resamples). No training.

    python split_comparison.py
"""
import pandas as pd

import analysis_utils as A
from evaluate import bootstrap_weights, metrics_from_counts

BACKBONES = ["densenet121", "resnet50", "resnet18", "efficientnet_b0"]
PAIRS = [(b, "main", f"split_patient_{b}", f"split_image_{b}") for b in BACKBONES]
PAIRS += [(b, f"split_seed {s}", f"partition{s}_patient_{b}", f"partition{s}_image_{b}")
          for s in [100, 200] for b in ["densenet121", "resnet50"]]


def mean_sd(C):
    v = metrics_from_counts(C.sum(1))["macro_f1"]
    return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" if len(v) > 1 else f"{v.mean():.3f}"


def main():
    rows, diffs = [], []
    for bb, part, f_pat, f_img in PAIRS:
        pp, pi = A.per_seed(f_pat), A.per_seed(f_img)
        if not pp or not pi:
            rows.append({"backbone": bb, "partition": part, "status": f"not finished: {len(pp)} / {len(pi)} seeds"})
            continue
        s0 = sorted(set(pp) & set(pi))[0]
        assert sorted(pp[s0].path) == sorted(pi[s0].path), "the two splits test different slices"
        pats = sorted(pp[s0].patient_group.unique()); W = bootstrap_weights(len(pats))
        for lvl, f in [("slice", A.slice_counts), ("patient", A.patient_counts)]:
            Cp, Ci = f(pp, pats), f(pi, pats)
            rows.append({"backbone": bb, "partition": part, "scored per": lvl, "seeds": f"{len(Cp)} / {len(Ci)}",
                         "patient-level split": mean_sd(Cp), "image-level split": mean_sd(Ci)})
            d, lo, hi, _ = A.paired(Ci, Cp, W, "macro_f1")
            diffs.append({"backbone": bb, "partition": part, "scored per": lvl, "image - patient": d,
                          "ci_low": lo, "ci_high": hi, "verdict": A.verdict(lo, hi)})
    pd.set_option("display.width", 200)
    print("===== MACRO F1, patient-level versus image-level split (mean ± SD over seeds, threshold 0.5) =====")
    print(pd.DataFrame(rows).to_string(index=False))
    if diffs:
        print("\n===== image - patient split (paired macro F1 difference, 95% CI, patient bootstrap) =====")
        print(pd.DataFrame(diffs).round(3).to_string(index=False))


if __name__ == "__main__":
    main()

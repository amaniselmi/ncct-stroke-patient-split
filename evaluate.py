"""
Shared metrics: confusion counts per patient, macro F1, F1 stroke, balanced accuracy, and the patient bootstrap
(2,000 resamples; all slices of a patient are resampled together).
"""
import numpy as np
import pandas as pd

N_BOOT, BOOT_SEED, THR = 2000, 12345, 0.5


def counts_per_patient(df, patients):
    """Array (n_patients, 4) with TP, FP, FN, TN of each patient group."""
    y, p = df.label.values.astype(int), (df.prob_stroke.values >= THR).astype(int)
    g = pd.Categorical(df.patient_group, categories=patients).codes
    out = np.zeros((len(patients), 4))
    for j, m in enumerate([(p == 1) & (y == 1), (p == 1) & (y == 0), (p == 0) & (y == 1), (p == 0) & (y == 0)]):
        out[:, j] = np.bincount(g[m], minlength=len(patients))
    return out


def metrics_from_counts(c):
    """c: (..., 4) = TP, FP, FN, TN -> dict of arrays."""
    tp, fp, fn, tn = c[..., 0], c[..., 1], c[..., 2], c[..., 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        f1_pos = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
        f1_neg = np.where(2 * tn + fn + fp > 0, 2 * tn / (2 * tn + fn + fp), 0.0)
        return {"accuracy": (tp + tn) / (tp + fp + fn + tn), "macro_f1": (f1_pos + f1_neg) / 2,
                "f1_stroke": f1_pos, "recall": np.where(tp + fn > 0, tp / (tp + fn), 0.0),
                "precision": np.where(tp + fp > 0, tp / (tp + fp), 0.0),
                # balanced accuracy = mean of recall (stroke) and specificity (no stroke)
                "balanced_accuracy": (np.where(tp + fn > 0, tp / (tp + fn), 0.0) + np.where(tn + fp > 0, tn / (tn + fp), 0.0)) / 2}


def bootstrap_weights(n_patients):
    """(N_BOOT, n_patients): how many times each patient is drawn in each resample."""
    rng = np.random.default_rng(BOOT_SEED)
    return rng.multinomial(n_patients, np.full(n_patients, 1 / n_patients), size=N_BOOT)


def seed_averaged(counts, W=None):
    """counts: (n_seeds, n_patients, 4). Returns {metric: value} or {metric: (N_BOOT,) array}."""
    totals = counts.sum(1) if W is None else np.einsum("bp,spk->bsk", W, counts)   # (seeds,4) or (B,seeds,4)
    return {k: v.mean(-1) for k, v in metrics_from_counts(totals).items()}


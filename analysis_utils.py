"""
Shared analysis helpers: saved out-of-fold predictions, the adjacency rule, patient-level counts and paired
bootstrap differences. No training.
"""
import numpy as np
import pandas as pd

import mil_study as M
import slice_study as S
from evaluate import seed_averaged


def is_caule_test(t):
    return ~t.test_set.str.startswith("external_")


def per_seed(cfg_name, start="IT"):
    """{seed: slice predictions on the CAULE test slices, pooled over the 5 folds} for seeds with every fold done."""
    cfg = S.load_cfg(cfg_name); K = cfg["x"]["n_folds"]; out = {}
    for (st, seed), lst in sorted(S.run_dirs(cfg).items()):
        if st != start or len(lst) < K:
            continue
        d = pd.concat([pd.read_csv(r / "test_predictions.csv", dtype={"patient_group": str}) for _, r in lst])
        out[seed] = d[is_caule_test(d)].reset_index(drop=True)
    return out


def external_runs(cfg_name, start="IT"):
    """[CPAISD slice predictions of one fold model] for every finished fold and seed."""
    cfg = S.load_cfg(cfg_name); out = []
    for (st, _), lst in sorted(S.run_dirs(cfg).items()):
        if st != start:
            continue
        for _, d in lst:
            t = pd.read_csv(d / "test_predictions.csv", dtype={"patient_group": str})
            if (t.test_set == "external_cpaisd").any():
                out.append(t[t.test_set == "external_cpaisd"])
    return out


def adjacency_score(d):
    """Highest value reached by two ADJACENT slices together: max over neighboring pairs of min(p_j, p_j+1).
    A patient is called stroke if the score is at least 0.5, i.e. at least two adjacent slices are both at 0.5 or
    more. Adjacent = same scan and consecutive slice numbers (a removed slice breaks the pair)."""
    x = pd.DataFrame({"g": d.patient_group.values, "scan": d.path.map(M.scan_id).values,
                      "sl": d.path.map(M.slice_number).values, "p": d.prob_stroke.values})
    x = x.sort_values(["g", "scan", "sl"])
    nxt = x.groupby(["g", "scan"]).shift(-1)
    pair = np.where(nxt.sl.values == x.sl.values + 1, np.minimum(x.p.values, nxt.p.values), 0.0)
    return pd.Series(pair, index=x.index).groupby(x.g.values).max()


def adjacency_decision(d):
    """Slice predictions of one run -> one row per patient: pred = 1 if two neighboring slices of the same scan
    (in slice order) both have p >= 0.5."""
    d = d.assign(scan=d.path.map(M.scan_id), slice_no=d.path.map(M.slice_number))
    d = d.sort_values(["patient_group", "scan", "slice_no"])
    pos = (d.prob_stroke >= 0.5).values
    same = d.scan.values[1:] == d.scan.values[:-1]
    pair = np.r_[False, pos[1:] & pos[:-1] & same]
    return d.assign(pair=pair).groupby("patient_group").pair.any().astype(int).rename("pred").reset_index()


def counts(per, pats):
    """{seed: patient table with label and pred} -> (seeds, patients, 4) = TP FP FN TN per patient."""
    C = []
    for _, d in sorted(per.items()):
        d = d.set_index("patient_group").reindex(pats)
        assert d.pred.notna().all(), "a patient has no prediction"
        y, p = d.label.values, d.pred.values
        C.append(np.stack([(p == 1) & (y == 1), (p == 1) & (y == 0), (p == 0) & (y == 1), (p == 0) & (y == 0)], 1)
                 .astype(float))
    return np.stack(C)


def slice_counts(per, pats):
    """(seeds, patients, 4): slice-level TP FP FN TN summed within each patient (the bootstrap draws patients)."""
    C = []
    for _, d in sorted(per.items()):
        p, y = (d.prob_stroke >= 0.5).astype(int), d.label.astype(int)
        c = pd.DataFrame({"g": d.patient_group, "tp": (p == 1) & (y == 1), "fp": (p == 1) & (y == 0),
                          "fn": (p == 0) & (y == 1), "tn": (p == 0) & (y == 0)}).groupby("g").sum()
        C.append(c.reindex(pats).fillna(0).values.astype(float))
    return np.stack(C)


def patient_counts(per, pats):
    """Patient-level counts of the slice model with the adjacency rule."""
    lab = {s: d.groupby("patient_group").label.max() for s, d in per.items()}
    dec = {s: adjacency_decision(d).assign(label=lambda t: t.patient_group.map(lab[s])) for s, d in per.items()}
    return counts(dec, pats)


def paired(cb, ca, W, metric):
    """Difference b - a of a seed-averaged metric, with its 95% CI from the patient bootstrap weights W."""
    n = min(len(cb), len(ca))
    diff = seed_averaged(cb[:n])[metric] - seed_averaged(ca[:n])[metric]
    bt = seed_averaged(cb[:n], W)[metric] - seed_averaged(ca[:n], W)[metric]
    lo, hi = np.percentile(bt, [2.5, 97.5])
    return diff, lo, hi, n


def verdict(lo, hi):
    return "clearly higher" if lo > 0 else "clearly lower" if hi < 0 else "no clear difference"


def mil_per_seed(pooling, cfg=None):
    """{seed: patient table (patient_group, prob_stroke, label, pred)} of the MIL runs, threshold 0.5."""
    cfg = cfg or M.load_cfg()
    out = {}
    for s, dirs in M.runs_of(cfg, pooling).items():
        d = pd.concat([pd.read_csv(r / "test_predictions.csv", dtype={"patient_group": str}) for r in dirs])
        out[s] = d.assign(pred=(d.prob_stroke >= 0.5).astype(int))
    return out

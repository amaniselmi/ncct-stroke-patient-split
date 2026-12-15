"""
Do the CAULE and CPAISD images differ even where there is no lesion? Up to 2,000 random lesion-free slices per
dataset; a logistic regression predicts the dataset of each slice from (a) the frozen DenseNet121 features or
(b) a 32-bin gray-level histogram of the head. Five-fold cross-validation grouped by patient; balanced accuracy
(0.5 = chance). Control: the same test five times with the dataset labels shuffled between patients.

    python hospital_test.py       # after features.py
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import features as FT
import mil_study as M


def cv_predict(Xf, y, groups, seed=0):
    pred = np.empty(len(y), dtype=object)
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(Xf, y, groups):
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.1))
        m.fit(Xf[tr], y[tr]); pred[te] = m.predict(Xf[te])
    return pred


def gray_histogram(U8, rows):
    out = []
    for r in rows:
        head = U8[r][U8[r] > 0]
        h = np.histogram(head, bins=32, range=(0, 256))[0] / max(len(head), 1)
        out.append(np.r_[h, len(np.unique(head)) / 256.0])
    return np.array(out)


def main(per_source=2000):
    cfg = M.load_cfg()
    d, Z = FT.load_features(cfg)
    d = d.assign(row=np.r_[np.arange((d.source == "caule").sum()), np.arange((d.source == "cpaisd").sum())])
    rng = np.random.default_rng(0)
    s = d[d.label == 0]
    s = pd.concat([g.iloc[rng.permutation(len(g))[:per_source]] for _, g in s.groupby("source")])
    print("lesion-free slices (patients):", {k: f"{len(g)} ({g.patient_group.nunique()})" for k, g in s.groupby("source")})
    U8 = {n: M.load_cache(cfg, n)[1] for n in ["caule", "cpaisd"]}
    hist = np.concatenate([gray_histogram(U8[n], s.row[s.source == n].values) for n in ["caule", "cpaisd"]])
    s = s.sort_values("source", kind="stable")                    # same order as `hist`
    y, groups = s.source.values, s.patient_group.values
    pats = s.drop_duplicates("patient_group")
    print("\n===== CAULE vs CPAISD from lesion-free slices: balanced accuracy (chance 0.50) =====")
    for name, Xf in [("network features (frozen DenseNet121)", Z[s.index.values]), ("gray-level histogram", hist)]:
        real = balanced_accuracy_score(y, cv_predict(Xf, y, groups))
        ctrl = []
        for r in range(5):                                       # labels shuffled between patients
            shuf = dict(zip(pats.patient_group, np.random.default_rng(1 + r).permutation(pats.source.values)))
            ys = s.patient_group.map(shuf).values
            ctrl.append(balanced_accuracy_score(ys, cv_predict(Xf, ys, groups)))
        print(f"{name:40s} real labels {real:.3f} | shuffled labels mean {np.mean(ctrl):.3f} "
              f"(range {min(ctrl):.3f} to {max(ctrl):.3f})")


if __name__ == "__main__":
    main()

"""
Patient-level results of DenseNet121 on the 79 CAULE patients (no training):
  - patient-level AUC with a 95% CI (bootstrap over patients, 2,000 resamples, scores averaged over the 5 seeds),
    and sensitivity, specificity, balanced accuracy and macro F1 at the fixed threshold of 0.5 (mean over seeds);
  - slice model with the patient-level split, the image-level split and on thick-like slabs; the number of slices
    alone (logistic regression, same folds); the four MIL poolings;
  - paired AUC differences (patient bootstrap) with the DeLong test, and the paired specificity and sensitivity
    differences at 0.5 between MIL with mean pooling and the slice model;
  - ROC curves of the seed-averaged patient scores (outputs/figures/fig_roc.tif / .pdf / .png);
  - the patient rules applied to the slice probabilities (adjacency, maximum, top-3 mean, mean of all slices);
  - results by acquisition protocol (thick- and thin-slice scans);
  - nearest-neighbor analysis: with frozen features (features.py), how often the most similar training slice of a
    test slice comes from the same patient, and the slice-level macro F1 of this nearest-neighbor classifier.

    python patient_stats.py > patient_stats.txt
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

import analysis_utils as A
import slice_study as S
from evaluate import bootstrap_weights, metrics_from_counts

N_BOOT, SEED, THR = 2000, 0, 0.5
MIL = {"MIL, mean pooling": "mean", "MIL, max pooling": "max", "MIL, top-3 pooling": "top3",
       "MIL, attention pooling": "attention"}


# ------------------------------------------------------------------ statistics
def delong(y, s1, s2):
    """Two-sided DeLong test for two correlated AUCs (same patients). Returns (auc1, auc2, p)."""
    y = np.asarray(y).astype(int); pos, neg = y == 1, y == 0

    def comps(s):
        sp, sn = s[pos][:, None], s[neg][None, :]
        psi = (sp > sn) + 0.5 * (sp == sn)
        return psi.mean(1), psi.mean(0), psi.mean()
    v1p, v1n, a1 = comps(np.asarray(s1, float)); v2p, v2n, a2 = comps(np.asarray(s2, float))
    sp = np.cov(np.vstack([v1p, v2p])); sn = np.cov(np.vstack([v1n, v2n]))
    var = (sp[0, 0] + sp[1, 1] - 2 * sp[0, 1]) / pos.sum() + (sn[0, 0] + sn[1, 1] - 2 * sn[0, 1]) / neg.sum()
    z = (a1 - a2) / np.sqrt(var) if var > 0 else 0.0
    return a1, a2, 2 * stats.norm.sf(abs(z))


def boot_idx(n):
    rng = np.random.default_rng(SEED)
    return [rng.integers(0, n, n) for _ in range(N_BOOT)]


def auc_ci(y, s, B):
    v = [roc_auc_score(y[b], s[b]) for b in B if y[b].min() != y[b].max()]
    return roc_auc_score(y, s), np.percentile(v, 2.5), np.percentile(v, 97.5)


def thr_metrics(y, pred):
    y, p = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    tp, fp = ((p == 1) & (y == 1)).sum(), ((p == 1) & (y == 0)).sum()
    fn, tn = ((p == 0) & (y == 1)).sum(), ((p == 0) & (y == 0)).sum()
    se = tp / max(tp + fn, 1); sp = tn / max(tn + fp, 1)
    f1p = 2 * tp / max(2 * tp + fp + fn, 1); f1n = 2 * tn / max(2 * tn + fn + fp, 1)
    return {"sensitivity": se, "specificity": sp, "balanced accuracy": (se + sp) / 2, "macro F1": (f1p + f1n) / 2}


def ms(v):
    v = np.asarray(v, float)
    return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" if len(v) > 1 else f"{v.mean():.3f}"


# ------------------------------------------------------------------ loading
def slice_model_runs(cfg_name):
    """{seed: {'test': patient table (patient_group, label, score), 'slices': CAULE test slices}}.
    Patient score = adjacency score of the slices of the patient (one fold model with the patient-level split;
    with the image-level split the slices of one patient come from several fold models)."""
    out = {}
    for s, d in A.per_seed(cfg_name).items():
        sc = A.adjacency_score(d)
        lab = d.groupby("patient_group").label.max().reindex(sc.index).values.astype(int)
        out[s] = {"test": pd.DataFrame({"patient_group": sc.index, "label": lab, "score": sc.values}), "slices": d}
    return out


def mil_model_runs(pooling):
    return {s: {"test": d.rename(columns={"prob_stroke": "score"})[["patient_group", "label", "score"]]}
            for s, d in A.mil_per_seed(pooling).items()}


# ------------------------------------------------------------------ summaries
def summarise(name, runs, pats, B):
    tabs = [r["test"].set_index("patient_group").reindex(pats) for r in runs.values()]
    y = tabs[0].label.values.astype(int)
    s_mean = np.vstack([t.score.values for t in tabs]).mean(0)
    auc, lo, hi = auc_ci(y, s_mean, B)
    per = [thr_metrics(t.label, t.score >= THR) for t in tabs]
    row = {"model": name, "seeds": len(tabs), "patient AUC [95% CI]": f"{auc:.3f} [{lo:.3f}, {hi:.3f}]"}
    row.update({k: ms([p[k] for p in per]) for k in ["sensitivity", "specificity", "balanced accuracy", "macro F1"]})
    if "slices" in next(iter(runs.values())):
        row["slice AUC"] = ms([roc_auc_score(r["slices"].label.astype(int), r["slices"].prob_stroke) for r in runs.values()])
        row["slice macro F1"] = ms([thr_metrics(r["slices"].label, r["slices"].prob_stroke >= THR)["macro F1"]
                                    for r in runs.values()])
    return row, y, s_mean, tabs


def compare(n1, s1, n2, s2, y, B):
    d = [roc_auc_score(y[b], s1[b]) - roc_auc_score(y[b], s2[b]) for b in B if y[b].min() != y[b].max()]
    a1, a2, p = delong(y, s1, s2)
    return {"comparison": f"{n1} - {n2}", "AUC difference": f"{a1 - a2:+.3f}",
            "95% CI": f"[{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]", "DeLong p": f"{p:.4f}"}


def threshold_diff(n1, t1, n2, t2, B):
    """Paired difference of sensitivity and specificity at 0.5 (mean over seeds), 95% CI by resampling patients."""
    y = t1[0].label.values.astype(int)
    P1 = np.vstack([(t.score.values >= THR) for t in t1]).astype(int)
    P2 = np.vstack([(t.score.values >= THR) for t in t2]).astype(int)

    def se_sp(P, idx):
        yy, pp = y[idx], P[:, idx]
        return (pp[:, yy == 1].mean(1).mean(), (1 - pp[:, yy == 0]).mean(1).mean())
    full = np.subtract(se_sp(P1, np.arange(len(y))), se_sp(P2, np.arange(len(y))))
    bt = np.array([np.subtract(se_sp(P1, b), se_sp(P2, b)) for b in B if y[b].min() != y[b].max()])
    out = []
    for j, m in enumerate(["sensitivity", "specificity"]):
        lo, hi = np.percentile(bt[:, j], [2.5, 97.5])
        out.append({"comparison": f"{n1} - {n2}", "metric": m, "difference": f"{full[j]:+.3f}",
                    "95% CI": f"[{lo:+.3f}, {hi:+.3f}]"})
    return out


def roc_figure(curves, y, path="outputs/figures/fig_roc"):
    """ROC curves of seed-averaged patient scores; legend gives AUC [95% CI]. 84 mm wide, 300 dpi."""
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(84 / 25.4, 95 / 25.4))
    styles = [("-", "#0072B2"), ("--", "#D55E00"), ("-.", "#009E73"), (":", "#555555")]
    for (label, s, ci), (ls, col) in zip(curves, styles):
        fpr, tpr, _ = roc_curve(y, s)
        a, lo, hi = [float(v) for v in ci.replace("[", "").replace("]", "").replace(",", "").split()]
        ax.plot(fpr, tpr, ls, color=col, lw=1.2, label=f"{label}: AUC {a:.2f} ({lo:.2f}\u2013{hi:.2f})")
    ax.plot([0, 1], [0, 1], color="0.75", lw=0.6)
    ax.set_xlabel("1 \u2212 specificity"); ax.set_ylabel("Sensitivity")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.set_aspect("equal")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.17), frameon=False, fontsize=6, ncol=1)
    fig.tight_layout()
    fig.savefig(path + ".tif", dpi=300, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(path + ".pdf"); fig.savefig(path + ".png", dpi=300)
    print(f"ROC figure saved: {path}.tif / .pdf / .png")


def protocol_rows(name, tabs, protocol):
    out = []
    for prot in ["thick", "thin"]:
        k = protocol == prot
        per = [thr_metrics(t.label[k], (t.score >= THR)[k]) for t in tabs]
        y = tabs[0].label[k]
        out.append({"model": name, "protocol": prot, "stroke / no stroke": f"{int(y.sum())} / {int((1 - y).sum())}",
                    "sensitivity": ms([p["sensitivity"] for p in per]), "specificity": ms([p["specificity"] for p in per])})
    return out


def slice_count_baseline(cfg, pats, B):
    """Logistic regression on log(number of slices), trained on the training patients of each fold."""
    from sklearn.linear_model import LogisticRegression
    sl = S.caule_slices(cfg)
    n = sl.groupby("patient_group").size().reindex(pats)
    y = sl.groupby("patient_group").label.max().reindex(pats).values.astype(int)
    cv = S.patient_folds(cfg).set_index("patient_group").reindex(pats)
    x = np.log(n.values.astype(float))[:, None]; score = np.zeros(len(pats))
    for k in range(cfg["x"]["n_folds"]):
        te = (cv.fold == k).values; tr = (~te) & (cv[f"val_{k}"] == 0).values
        score[te] = LogisticRegression().fit(x[tr], y[tr]).predict_proba(x[te])[:, 1]
    auc, lo, hi = auc_ci(y, score, B)
    return {"model": "Number of slices only", "seeds": 1, "patient AUC [95% CI]": f"{auc:.3f} [{lo:.3f}, {hi:.3f}]"}, score


def rules(per, pats):
    """Patient rules applied to the slice probabilities of the slice model, threshold 0.5: macro F1 and the paired
    difference adjacency - rule (95% CI, patient bootstrap)."""
    W = bootstrap_weights(len(pats)); C = {}
    for rule in ["adjacency", "maximum", "top-3 mean", "mean of all slices"]:
        dec = {}
        for s, d in per.items():
            g = d.groupby("patient_group"); lab = g.label.max().astype(int)
            if rule == "adjacency":
                pred = A.adjacency_decision(d).set_index("patient_group").pred
            else:
                sc = {"maximum": g.prob_stroke.max(), "top-3 mean": g.prob_stroke.apply(lambda p: p.nlargest(3).mean()),
                      "mean of all slices": g.prob_stroke.mean()}[rule]
                pred = (sc >= THR).astype(int)
            dec[s] = pd.DataFrame({"patient_group": lab.index, "label": lab.values, "pred": pred.reindex(lab.index).values})
        C[rule] = A.counts(dec, pats)
    rows = []
    for rule, c in C.items():
        r = {"rule": rule, "macro F1": ms(metrics_from_counts(c.sum(1))["macro_f1"])}
        if rule != "adjacency":
            d, lo, hi, _ = A.paired(C["adjacency"], c, W, "macro_f1")
            r.update({"adjacency - rule": f"{d:+.3f}", "95% CI": f"[{lo:+.3f}, {hi:+.3f}]", "verdict": A.verdict(lo, hi)})
        rows.append(r)
    return pd.DataFrame(rows)


def nearest_neighbor(cfg_pat, cfg_img):
    import features as FT
    d, Z = FT.load_features()
    caule = (d.source == "caule").values
    c = d[caule].reset_index(drop=True); Fl = Z[caule]
    Fl = Fl / np.linalg.norm(Fl, axis=1, keepdims=True)
    key = lambda p: str(p).rsplit("/", 1)[-1]                         # image file name
    c["fold_pat"] = c.patient_group.map(S.patient_folds(cfg_pat).set_index("patient_group").fold)
    im = S.image_folds(cfg_img)
    c["fold_img"] = c.path.map(key).map(dict(zip(im.path.map(key), im.fold)))
    assert c.fold_pat.notna().all() and c.fold_img.notna().all(), "feature rows do not match the folds"
    cv = S.patient_folds(cfg_pat).set_index("patient_group")
    thin = c.patient_group.map(cv.stratum).str.contains("thin").values
    rows = []
    for col, nm in [("fold_img", "image-level folds"), ("fold_pat", "patient-level folds")]:
        same, pred, sim = np.zeros(len(c), bool), np.zeros(len(c), int), np.zeros(len(c))
        f = c[col].values.astype(int); g = c.patient_group.values; y = c.label.values.astype(int)
        for k in np.unique(f):
            te, tr = np.flatnonzero(f == k), np.flatnonzero(f != k)
            S_ = Fl[te] @ Fl[tr].T
            j = np.argmax(S_, axis=1); nn = tr[j]
            same[te] = g[nn] == g[te]; pred[te] = y[nn]; sim[te] = S_[np.arange(len(te)), j]
        for part, m in [("all", np.ones(len(c), bool)), ("thick", ~thin), ("thin", thin)]:
            rows.append({"folds": nm, "protocol": part, "slices": int(m.sum()),
                         "nearest training slice from the same patient": f"{100 * same[m].mean():.1f}%",
                         "median cosine similarity [IQR]": f"{np.median(sim[m]):.3f} [{np.percentile(sim[m], 25):.3f}, {np.percentile(sim[m], 75):.3f}]",
                         "nearest-neighbor slice macro F1": f"{thr_metrics(y[m], pred[m])['macro F1']:.3f}"})
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
    cfg_pat, cfg_img = S.load_cfg("split_patient_densenet121"), S.load_cfg("split_image_densenet121")
    pat_runs, img_runs = slice_model_runs("split_patient_densenet121"), slice_model_runs("split_image_densenet121")
    if not pat_runs or not img_runs:
        raise SystemExit("slice model runs not finished")
    pats = sorted(next(iter(pat_runs.values()))["test"].patient_group)
    B = boot_idx(len(pats))
    protocol = np.where(S.patient_folds(cfg_pat).set_index("patient_group").stratum.reindex(pats).str.contains("thin"),
                        "thin", "thick")

    rows, prot, comp = [], [], []
    thr_comp, curves_mil = None, None
    r, y, s_pat, t_pat = summarise("Slice model, patient-level split", pat_runs, pats, B); rows.append(r)
    prot += protocol_rows("Slice model, patient-level split", t_pat, protocol)
    r, _, s_img, t_img = summarise("Slice model, image-level split", img_runs, pats, B); rows.append(r)
    prot += protocol_rows("Slice model, image-level split", t_img, protocol)
    comp.append(compare("image-level split", s_img, "patient-level split", s_pat, y, B))
    slab_runs = slice_model_runs("slabs_densenet121")
    if slab_runs:
        r, _, s_slab, t_slab = summarise("Slice model, thick-like slabs", slab_runs, pats, B); rows.append(r)
        prot += protocol_rows("Slice model, thick-like slabs", t_slab, protocol)
        comp.append(compare("thick-like slabs", s_slab, "original slices", s_pat, y, B))
    r, s_cnt = slice_count_baseline(cfg_pat, pats, B); rows.append(r)
    comp.append(compare("slice model", s_pat, "number of slices", s_cnt, y, B))
    for name, pooling in MIL.items():
        runs = mil_model_runs(pooling)
        if not runs:
            rows.append({"model": f"{name} (not finished)"}); continue
        r, _, s, t = summarise(name, runs, pats, B); rows.append(r)
        comp.append(compare(name, s, "slice model", s_pat, y, B))
        if pooling == "mean":
            prot += protocol_rows(name, t, protocol)
            thr_comp = threshold_diff(name, t, "slice model", t_pat, B)
            curves_mil = ("MIL, mean pooling", s, r["patient AUC [95% CI]"])

    print("===== 79 CAULE patients, DenseNet121, threshold 0.5 =====")
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n===== paired AUC differences (patient bootstrap) and DeLong test =====")
    print(pd.DataFrame(comp).to_string(index=False))
    if thr_comp:
        print("\n===== paired differences at the threshold 0.5 (mean over seeds, patient bootstrap) =====")
        print(pd.DataFrame(thr_comp).to_string(index=False))
    ci = {r["model"]: r["patient AUC [95% CI]"] for r in rows if "patient AUC [95% CI]" in r}
    curves = [("Slice model, patient-level split", s_pat, ci["Slice model, patient-level split"]),
              ("Slice model, image-level split", s_img, ci["Slice model, image-level split"])]
    if curves_mil:
        curves.append(curves_mil)
    curves.append(("Number of slices only", s_cnt, ci["Number of slices only"]))
    roc_figure(curves, y)
    print("\n===== patient rules on the slice probabilities (patient-level split) =====")
    print(rules({s: r["slices"] for s, r in pat_runs.items()}, pats).to_string(index=False))
    print("\n===== by acquisition protocol =====")
    print(pd.DataFrame(prot).to_string(index=False))
    print("\n===== nearest-neighbor analysis (frozen DenseNet121 features, cosine similarity) =====")
    print(nearest_neighbor(cfg_pat, cfg_img).to_string(index=False))


if __name__ == "__main__":
    main()

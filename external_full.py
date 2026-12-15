"""
CPAISD on the complete scans. Every trained fold and seed model predicts EVERY CPAISD slice that is not near-empty
(the near-empty rule uses the image only, never the annotation). Penumbra-only slices are therefore kept for the
patient-level decision; they are left out only of the slice-level scores (external_test.py).
No training: the saved best.pt of each run is used.

    python mil_study.py images      # once (CAULE and CPAISD caches)
    python external_full.py         # writes outputs/external_full/<run folder>/predictions.csv

Each file holds one row per CPAISD slice (slice models) or per patient (MIL), with the annotation columns needed by
external_test.py: core (slice with an ischemic core) and main (core, or no lesion at all).
"""
import numpy as np
import pandas as pd
import torch

import mil_study as M
import slice_study as S

SLICE_CONFIGS = ["split_patient_densenet121", "split_patient_resnet50", "split_patient_resnet18",
                 "split_patient_efficientnet_b0"]
MIL_POOLING = "attention"


def cpaisd_scans(cfg):
    """All CPAISD slices that are not near-empty, in scan order: core = ischemic core on the slice,
    main = core or no lesion (penumbra-only slices have main = 0)."""
    d = pd.read_csv(S.out_root(cfg) / "cpaisd" / "cpaisd_manifest.csv", dtype={"study": str})
    d = d[d.is_empty == 0]
    t = pd.DataFrame({"path": d.path, "label": d.label_core.astype(int), "patient_group": "cpaisd_" + d.study,
                      "core": d.label_core.astype(int), "main": d.main.astype(int)})
    return M.in_scan_order(t)


def out_file(cfg, run_dir):
    rel = run_dir.relative_to(S.out_root(cfg))
    f = S.out_root(cfg) / "external_full" / rel / "predictions.csv"
    f.parent.mkdir(parents=True, exist_ok=True)
    return f


@torch.no_grad()
def slice_probs(model, U8, mean, std, batch=64):
    model.eval(); out = []
    for i in range(0, len(U8), batch):                      # full precision, as in training (train.predict)
        out.append(torch.softmax(model(M.to_input(U8[i:i + batch], mean, std)).float(), 1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def check_against_saved(name, new, saved):
    """The kept main slices were already predicted during training: both predictions must agree."""
    m = new.merge(saved, on="path", suffixes=("", "_saved"))
    diff = float(np.abs(m.prob_stroke - m.prob_stroke_saved).max()) if len(m) else float("nan")
    print(f"  {name}: {len(new)} slices, {len(m)} also in the saved predictions, max difference {diff:.4f}")
    if len(m) and diff > 0.02:
        raise SystemExit("new predictions differ from the saved ones: check the image cache and the checkpoint")


def main():
    import train as T
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mcfg = M.load_cfg()
    scans = cpaisd_scans(mcfg)
    M.write_cache(mcfg, "cpaisd_full", scans)
    idx, U8 = M.load_cache(mcfg, "cpaisd_full")
    assert (idx.path.values == scans.path.values).all(), "cache order changed: delete outputs/mil/cpaisd_full_*"
    print(f"CPAISD complete scans: {len(idx)} slices of {idx.patient_group.nunique()} patients "
          f"({int(idx.core.sum())} with core, {int((idx.main == 0).sum())} penumbra only)")
    mean, std = M.imagenet_scaling(mcfg, dev)

    for name in SLICE_CONFIGS:
        cfg = S.load_cfg(name)
        for (start, seed), lst in sorted(S.run_dirs(cfg).items()):
            if start != "IT":
                continue
            for k, d in lst:
                f = out_file(cfg, d)
                if f.exists():
                    continue
                model = S.load_trained(cfg, T.BASE[start], d, dev)
                p = idx[["patient_group", "path", "core", "main"]].assign(prob_stroke=slice_probs(model, U8, mean, std))
                saved = pd.read_csv(d / "test_predictions.csv")
                check_against_saved(f"{name} fold {k} seed {seed}", p,
                                    saved[saved.test_set == "external_cpaisd"][["path", "prob_stroke"]])
                p.to_csv(f, index=False)

    get_bag, pats = M.bag_reader(idx, U8, mean, std)
    H = mcfg["mil"]
    for s, dirs in sorted(M.runs_of(mcfg, MIL_POOLING).items()):
        for d in dirs:
            f = out_file(mcfg, d)
            if f.exists():
                continue
            model = M.EndToEndMIL(M.teknofest_backbone(mcfg), MIL_POOLING, H["chunk"], 1024, H["hidden"], H["dropout"])
            model.load_state_dict(torch.load(d / "best.pt", map_location="cpu"))
            pr = M.predict(model.to(dev), get_bag, pats, dev)
            pd.DataFrame({"patient_group": list(pr), "prob_stroke": list(pr.values())}).to_csv(f, index=False)
            print(f"  MIL {MIL_POOLING} {d.parent.name} seed {s}: {len(pr)} patients")
    print("done")


if __name__ == "__main__":
    main()

"""
Frozen DenseNet121 features (ImageNet -> TEKNOFEST, never trained on CAULE) of every CAULE and CPAISD slice, from
the image caches of mil_study.py. Used by the nearest-neighbor analysis (patient_stats.py) and the hospital test
(hospital_test.py).

    python features.py          # after `python mil_study.py images`; a few minutes on a GPU
"""
import numpy as np
import pandas as pd
import torch

import mil_study as M


@torch.no_grad()
def extract(backbone, U8, cfg, dev, batch=128):
    mean, std = M.imagenet_scaling(cfg, dev)
    backbone.eval().to(dev); out = []
    for i in range(0, len(U8), batch):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            out.append(M.densenet_vectors(backbone, M.to_input(U8[i:i + batch], mean, std)).float().cpu().numpy())
    return np.concatenate(out)


def load_features(cfg=None, dev=None):
    """(slices, features): one row per CAULE slice then per CPAISD slice, in the order of the image caches."""
    cfg = cfg or M.load_cfg()
    f = M.mil_dir(cfg) / "frozen_features.npz"
    parts = {n: M.load_cache(cfg, n) for n in ["caule", "cpaisd"]}
    cols = ["path", "patient_group", "source", "label"]
    d = pd.concat([parts[n][0][cols] for n in parts], ignore_index=True)
    if f.exists():
        Z = np.load(f)["features"]
        assert len(Z) == len(d), "feature cache does not match the image caches: delete it and run features.py"
        return d, Z
    dev = dev or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = M.teknofest_backbone(cfg)
    Z = np.concatenate([extract(net, parts[n][1], cfg, dev) for n in parts]).astype(np.float32)
    np.savez(f, features=Z)
    print(f"saved {Z.shape} -> {f}")
    return d, Z


def main():
    d, Z = load_features()
    print(f"{len(d)} slices ({d.source.value_counts().to_dict()}), {Z.shape[1]} features per slice")


if __name__ == "__main__":
    main()

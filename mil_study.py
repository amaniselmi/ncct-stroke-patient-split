"""
Multiple-instance learning (MIL): one decision per patient from all slices of the scan. A DenseNet121 backbone
(ImageNet -> TEKNOFEST) is trained end to end with one of four poolings over the slices of a patient: mean, max,
mean of the three highest slices (top-3), or gated attention. Same 79 patients, folds and seeds as the slice model.

    python mil_study.py selftest                  # checks of the implementation on fake data (no data, no GPU)
    python mil_study.py images                    # straightened 224 px slices of CAULE and CPAISD, saved once
    python mil_study.py train --models mean,max,top3,attention

Runs: <output_dir>/mil/runs/<pooling>/fold<k>/seed<s>/ with test_predictions.csv (test patients),
val_predictions.csv (validation patients), external_predictions.csv (CPAISD patients), best.pt and done.json.
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import slice_study as S

POOLINGS = ["mean", "max", "top3", "attention"]


# ================================================================================================================
# 1. THE MODEL
# ================================================================================================================
class GatedAttention(nn.Module):
    """Ilse et al. 2018, gated attention: one score per slice, softmax over the slices of the patient."""

    def __init__(self, dim=1024, hidden=256):
        super().__init__()
        self.V = nn.Linear(dim, hidden)          # tanh branch
        self.U = nn.Linear(dim, hidden)          # sigmoid branch (the gate)
        self.w = nn.Linear(hidden, 1)            # one score per slice

    def forward(self, h):                        # h: (N slices, dim)
        s = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h)))
        return torch.softmax(s.squeeze(1), dim=0)                       # (N,) weights, sum = 1


class MILHead(nn.Module):
    """Pooling over the slice vectors of ONE patient, then Dropout + Linear -> 2 classes.
    mean / attention: weighted average of the slice vectors, then the head. max / top3: the same linear head scores
    every slice, and the patient takes the highest slice (max) or the mean of the three highest (top3). With a
    linear head, mean pooling of the vectors equals the mean of the slice scores, so the four poolings differ only
    in how the slices are combined."""

    def __init__(self, pooling="attention", dim=1024, hidden=256, dropout=0.3):
        super().__init__()
        self.pooling = pooling
        self.att = GatedAttention(dim, hidden) if pooling == "attention" else None
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, 2))

    def forward(self, h):
        if self.pooling in ("max", "top3"):
            lg = self.head(h)                                            # (N, 2) one score per slice
            k = 1 if self.pooling == "max" else min(3, h.shape[0])
            top = torch.topk(lg[:, 1] - lg[:, 0], k).indices
            a = torch.zeros(h.shape[0], device=h.device); a[top] = 1.0 / k
            return lg[top].mean(0), a
        a = self.att(h) if self.att is not None else torch.full((h.shape[0],), 1.0 / h.shape[0], device=h.device)
        return self.head((a.unsqueeze(1) * h).sum(0)), a                 # logits (2,), slice weights (N,)


def densenet_vectors(backbone, x):
    """DenseNet121 feature maps -> ReLU -> global average pooling: (n, 3, 224, 224) -> (n, 1024)."""
    return F.adaptive_avg_pool2d(F.relu(backbone(x)), 1).flatten(1)


class EndToEndMIL(nn.Module):
    """DenseNet121 (trainable) + MIL head. Input: the images of ONE patient (N, 3, 224, 224). The slices go through
    the backbone in chunks; while training, each chunk uses gradient checkpointing to save memory. The batch
    normalization statistics stay as after TEKNOFEST pre-training."""

    def __init__(self, backbone, pooling="attention", chunk=32, dim=1024, hidden=256, dropout=0.3):
        super().__init__()
        self.backbone, self.mil, self.chunk = backbone, MILHead(pooling, dim, hidden, dropout), chunk

    def train(self, mode=True):
        super().train(mode)
        for m in self.backbone.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        return self

    def forward(self, x):
        from torch.utils.checkpoint import checkpoint
        hs = []
        for i in range(0, len(x), self.chunk):
            c = x[i:i + self.chunk]
            if self.training and torch.is_grad_enabled():
                hs.append(checkpoint(densenet_vectors, self.backbone, c, use_reentrant=False))
            else:
                hs.append(densenet_vectors(self.backbone, c))
        return self.mil(torch.cat(hs).float())


# ================================================================================================================
# 2. DATA: slices in scan order, patient labels, image caches
# ================================================================================================================
def slice_number(path):
    return int(str(path).rsplit("/", 1)[-1].rsplit(".", 1)[0].rsplit("_", 1)[1])


def scan_id(path):
    """Scan of a slice, from its file name '<scan>_<k>.jpg' (one patient group can hold two scans)."""
    return str(path).rsplit("/", 1)[-1].rsplit(".", 1)[0].rsplit("_", 1)[0]


def load_cfg(name="mil"):
    return S.load_cfg(name)


def mil_dir(cfg):
    d = S.out_root(cfg) / "mil"; d.mkdir(parents=True, exist_ok=True)
    return d


def in_scan_order(d):
    d = d.assign(scan=d.path.map(scan_id), slice_no=d.path.map(slice_number))
    return d.sort_values(["patient_group", "scan", "slice_no"]).reset_index(drop=True)


def caule_index(cfg):
    """CAULE slices of the 79 patients, in scan order (the row order of the image cache)."""
    cv = S.patient_folds(cfg)
    sl = S.caule_slices(cfg)
    return in_scan_order(sl[sl.patient_group.isin(cv.patient_group)])


def patient_table(idx):
    """One row per patient: patient label (1 = at least one ischemic slice) and number of slices."""
    return idx.groupby("patient_group").agg(label=("label", "max"), n_slices=("path", "size")).reset_index()


def imagenet_scaling(cfg, dev):
    n = cfg["normalization"]["imagenet"]
    return (torch.tensor(n["mean"], device=dev).view(1, 3, 1, 1), torch.tensor(n["std"], device=dev).view(1, 3, 1, 1))


def to_input(u8, mean, std):
    """Straightened gray slices (n, 224, 224) uint8 -> network input (n, 3, 224, 224), as SliceDataset
    'straightened' without augmentation: /255, the same gray copied in 3 channels, ImageNet scaling."""
    x = torch.as_tensor(np.array(u8), device=mean.device).float() / 255.0
    return (x.unsqueeze(1).repeat(1, 3, 1, 1) - mean) / std


def teknofest_backbone(cfg):
    """DenseNet121 features after ImageNet -> TEKNOFEST pre-training."""
    import train as T
    ck = S.teknofest_checkpoint(cfg)
    net = T.ARCH["densenet121"][0](None)
    net.load_state_dict(torch.load(ck, map_location="cpu")["features"])     # strict
    print(f"TEKNOFEST checkpoint: {ck}")
    return net


def cache_paths(cfg, name):
    return mil_dir(cfg) / f"{name}_index.csv", mil_dir(cfg) / f"{name}_images_u8.npy"


def write_cache(cfg, name, idx):
    """Straightened 224 px gray image of every slice of `idx`, in its row order (uint8 memory map)."""
    import train as T
    from PIL import Image
    f_idx, f_img = cache_paths(cfg, name)
    done = f_img.with_suffix(".done")
    if done.exists():
        print(f"{f_img} exists - skipped"); return
    size = cfg["image"]["size"]
    idx.to_csv(f_idx, index=False)
    mm = np.lib.format.open_memmap(f_img, mode="w+", dtype=np.uint8, shape=(len(idx), size, size))
    for i, p in enumerate(idx.path):
        mm[i] = np.asarray(T.straighten_image(T.crop_pad_resize(Image.open(p).convert("L"), size), size), dtype=np.uint8)
        if i % 2000 == 0:
            print(f"  {name}: {i}/{len(idx)} images", flush=True)
    mm.flush(); done.write_text("ok")
    print(f"saved {mm.shape} -> {f_img}")


def load_cache(cfg, name):
    f_idx, f_img = cache_paths(cfg, name)
    return pd.read_csv(f_idx, dtype={"patient_group": str}), np.load(f_img, mmap_mode="r")


def cmd_images(a):
    cfg = load_cfg(a.config)
    write_cache(cfg, "caule", caule_index(cfg))
    write_cache(cfg, "cpaisd", in_scan_order(S.cpaisd_slices(cfg)))


# ================================================================================================================
# 3. TRAINING ONE RUN (one pooling, one fold, one seed)
# ================================================================================================================
def macro_f1(y, yp):
    from sklearn.metrics import f1_score
    return f1_score(y, yp, average="macro", zero_division=0)


def split_patients(cv, k):
    test = cv[cv.fold == k].patient_group.tolist()
    val = cv[(cv.fold != k) & (cv[f"val_{k}"] == 1)].patient_group.tolist()
    train = cv[(cv.fold != k) & (cv[f"val_{k}"] == 0)].patient_group.tolist()
    assert not (set(test) & set(val) or set(test) & set(train) or set(val) & set(train)), "patient in two sets"
    return train, val, test


def fit(model, params, get_bag, train, val, lab, seed, dev, H):
    """One patient per step, class weights from the training patients, early stopping on validation macro F1."""
    rng = np.random.default_rng(seed)
    ytr = np.array([lab[p] for p in train])
    w = [len(ytr) / (2 * (ytr == 0).sum()), len(ytr) / (2 * (ytr == 1).sum())]
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=dev))
    opt = torch.optim.AdamW(params, weight_decay=H["weight_decay"])
    amp = dev.type == "cuda"
    best, bad, log, best_state = -1.0, 0, [], None
    for ep in range(1, H["max_epochs"] + 1):
        model.train(); tot = 0.0
        for p in rng.permutation(train):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                logits, _ = model(get_bag(p))
            loss = loss_fn(logits.float().unsqueeze(0), torch.tensor([int(lab[p])], device=dev))
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        pv = predict(model, get_bag, val, dev)
        f1 = macro_f1([lab[p] for p in pv], (np.array(list(pv.values())) >= 0.5).astype(int))
        log.append({"epoch": ep, "train_loss": tot / len(train), "val_macro_f1": f1})
        if f1 > best:
            best, bad = f1, 0
            best_state = {kk: v.detach().clone() for kk, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= H["patience"]:
                break
    model.load_state_dict(best_state)
    return best, log, w


@torch.no_grad()
def predict(model, get_bag, patients, dev):
    model.eval(); probs = {}
    for p in patients:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            logits, _ = model(get_bag(p))
        probs[p] = torch.softmax(logits.float(), 0)[1].item()
    return probs


def bag_reader(idx, U8, mean, std):
    rows = idx.groupby("patient_group").indices                        # rows of a patient are consecutive
    return lambda p: to_input(U8[rows[p].min():rows[p].max() + 1], mean, std), list(rows)


def run_one(pooling, k, seed, cv, pat, cfg, dev):
    out = mil_dir(cfg) / "runs" / pooling / f"fold{k}" / f"seed{seed}"
    if (out / "done.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed); np.random.seed(seed)
    H = cfg["mil"]
    train, val, test = split_patients(cv, k)
    lab = pat.set_index("patient_group").label.to_dict()
    mean, std = imagenet_scaling(cfg, dev)
    idx, U8 = load_cache(cfg, "caule")
    get_bag, _ = bag_reader(idx, U8, mean, std)
    model = EndToEndMIL(teknofest_backbone(cfg), pooling, H["chunk"], 1024, H["hidden"], H["dropout"]).to(dev)
    params = [{"params": model.backbone.parameters(), "lr": H["lr_backbone"]},
              {"params": [p for n, p in model.named_parameters() if not n.startswith("backbone.")], "lr": H["lr"]}]
    best, log, w = fit(model, params, get_bag, train, val, lab, seed, dev, H)

    def table(probs):
        return pd.DataFrame({"patient_group": list(probs), "prob_stroke": list(probs.values())})
    table(predict(model, get_bag, test, dev)).merge(pat, on="patient_group").to_csv(out / "test_predictions.csv", index=False)
    table(predict(model, get_bag, val, dev)).merge(pat, on="patient_group").to_csv(out / "val_predictions.csv", index=False)
    eidx, EU8 = load_cache(cfg, "cpaisd")
    get_ext, ext_pats = bag_reader(eidx, EU8, mean, std)
    table(predict(model, get_ext, ext_pats, dev)).assign(source="cpaisd", label=1).to_csv(
        out / "external_predictions.csv", index=False)
    torch.save(model.state_dict(), out / "best.pt")
    pd.DataFrame(log).to_csv(out / "log.csv", index=False)
    json.dump({"pooling": pooling, "fold": k, "seed": seed, "best_val_macro_f1": best, "epochs": len(log),
               "class_weights": w, "train_patients": len(train), "val_patients": len(val), "test_patients": len(test),
               **H}, open(out / "done.json", "w"), indent=1)
    print(f"[{pooling} fold {k} seed {seed}] train {len(train)} / val {len(val)} / test {len(test)} patients, "
          f"{len(log)} epochs, best validation macro F1 {best:.3f}", flush=True)


def cmd_train(a):
    cfg = load_cfg(a.config)
    cv = S.patient_folds(cfg)
    idx, _ = load_cache(cfg, "caule")
    pat = patient_table(idx)
    assert set(pat.patient_group) == set(cv.patient_group), "image cache and folds do not match: run `images` again"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for s in cfg["x"]["seeds"]:                                 # complete seeds first
        for m in a.models.split(","):
            assert m in POOLINGS, m
            for k in range(cfg["x"]["n_folds"]):
                run_one(m, k, s, cv, pat, cfg, dev)


def runs_of(cfg, pooling):
    """{seed: [run folders of the 5 folds]} for seeds with every fold finished."""
    root = mil_dir(cfg) / "runs" / pooling; out = {}
    for s in cfg["x"]["seeds"]:
        dirs = sorted(root.glob(f"fold*/seed{s}"))
        if len(dirs) == cfg["x"]["n_folds"] and all((d / "done.json").exists() for d in dirs):
            out[s] = dirs
    return out


# ================================================================================================================
# 4. SELF-TEST on fake data (no data, no GPU)
# ================================================================================================================
def cmd_selftest(a):
    torch.manual_seed(0)
    sizes = [30, 45, 60, 28, 1]                                  # different numbers of slices, even a 1-slice bag
    for pooling in POOLINGS:
        m = MILHead(pooling)
        for n in sizes:
            logits, att = m(torch.randn(n, 1024))
            assert logits.shape == (2,), "one prediction (2 logits) per patient"
            assert att.shape == (n,) and abs(att.sum().item() - 1) < 1e-5, "slice weights sum to 1"
        logits, _ = m(torch.randn(40, 1024))
        nn.CrossEntropyLoss()(logits.unsqueeze(0), torch.tensor([1])).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()), "gradients flow"
    # a bag with one 'lesion' slice: attention MIL must learn to find it
    torch.manual_seed(1)
    m = MILHead("attention", dim=16, hidden=8, dropout=0.0)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)

    def bag(pos):
        h = torch.randn(int(torch.randint(10, 30, (1,))), 16)
        if pos:
            h[int(torch.randint(0, len(h), (1,))), 0] += 6.0     # one slice carries the signal
        return h
    for _ in range(400):
        y = int(torch.randint(0, 2, (1,)))
        lg, _ = m(bag(y)); loss = nn.CrossEntropyLoss()(lg.unsqueeze(0), torch.tensor([y]))
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    acc = np.mean([int(m(bag(y))[0].argmax()) == y for y in [0, 1] * 100])
    assert acc > 0.9, f"toy MIL accuracy {acc}"
    # end-to-end model: a tiny CNN instead of DenseNet121; checkpointing on, BatchNorm frozen, gradients reach it
    tiny = nn.Sequential(nn.Conv2d(3, 1024, 3, stride=8), nn.BatchNorm2d(1024))
    e = EndToEndMIL(tiny, chunk=4).train()
    assert not tiny[1].training, "BatchNorm stays in eval mode"
    rm = tiny[1].running_mean.clone()
    lg, att = e(torch.randn(10, 3, 32, 32))
    nn.CrossEntropyLoss()(lg.unsqueeze(0), torch.tensor([1])).backward()
    assert tiny[0].weight.grad is not None and tiny[0].weight.grad.abs().sum() > 0, "gradients reach the backbone"
    assert torch.equal(rm, tiny[1].running_mean) and abs(att.sum().item() - 1) < 1e-5
    # folds: three disjoint sets that cover every patient
    cv = pd.DataFrame({"patient_group": [f"p{i}" for i in range(50)], "fold": np.arange(50) % 5})
    for k in range(5):
        cv[f"val_{k}"] = ((np.arange(50) % 7 == 0) & (cv.fold != k)).astype(int)
    for k in range(5):
        tr, va, te = split_patients(cv, k)
        assert len(set(tr) | set(va) | set(te)) == 50
    # input preparation: uint8 -> 3 identical channels before scaling
    x = to_input(np.arange(16, dtype=np.uint8).reshape(1, 4, 4), torch.zeros(1, 3, 1, 1), torch.ones(1, 3, 1, 1))
    assert x.shape == (1, 3, 4, 4) and torch.equal(x[0, 0], x[0, 2])
    # scan order from file names
    assert slice_number("a/000075_12.jpg") == 12 and scan_id("a/000075_12.jpg") == "000075"
    print(f"selftest OK: bag sizes {sizes}, one prediction per patient, slice weights sum to 1, gradients flow, "
          f"toy MIL finds the single 'lesion' slice (accuracy {acc:.2f}), end-to-end model (checkpointing, frozen "
          f"BatchNorm, gradients reach the backbone), folds disjoint, input preparation")


def main():
    ap = argparse.ArgumentParser(description="patient-level multiple-instance learning")
    ap.add_argument("command", choices=["selftest", "images", "train"])
    ap.add_argument("--config", default="mil")
    ap.add_argument("--models", default=",".join(POOLINGS))
    a = ap.parse_args()
    {"selftest": cmd_selftest, "images": cmd_images, "train": cmd_train}[a.command](a)


if __name__ == "__main__":
    main()

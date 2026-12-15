"""
Slice model: TEKNOFEST pre-training, learning-rate check, and the four-class experiments (patient-level
cross-validation and the replication of the published image-level protocol). The CAULE split experiments use the
same model through slice_study.py.

    python train.py smoke                                   # quick test of every part
    python train.py lrcheck  [--config base_resnet18]       # learning rate, TEKNOFEST validation only
    python train.py pretrain --init imagenet [--config base_resnet50]
    python train.py fourclass   --config fourclass_patient
    python train.py replication --config fourclass_image_replication
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset, Sampler, WeightedRandomSampler
from torchvision import models, transforms

from data import load_config

BASE = {"I": "imagenet", "R": "radimagenet", "IT": "imagenet", "RT": "radimagenet"}   # input scaling

# task: 'binary' (main study: no stroke vs stroke) or 'four_class' = the label
# space of the dataset authors (AGTS-Net, Bioengineering 2026): no stroke / anterior ischemic / posterior ischemic /
# hemorrhagic. Codes 3 / 1 / 2 / 4. Slices with combined codes (1.2, 1.4, 2.4) belong to two classes at once and
# are left out in the 4-class task (listed in removed_4class_slices.csv).
FOUR = {"3": 0, "1": 1, "2": 2, "4": 3}
FOUR_NAMES = ["no stroke", "anterior ischemic", "posterior ischemic", "hemorrhagic"]


def task_of(cfg):
    return cfg.get("task", "binary")


def n_out(cfg):
    return 4 if task_of(cfg) == "four_class" else 2


def apply_task(cfg, df):
    """Binary: unchanged. Four-class: keep the single-code slices and relabel them 0-3."""
    if task_of(cfg) != "four_class":
        return df
    code = df.code.astype(str).str.replace(r"\.0$", "", regex=True)
    d = df[code.isin(FOUR)].copy()
    d["label"] = code[code.isin(FOUR)].map(FOUR).astype(int)
    return d


# ------------------------------------------------------------------------------------------------
# reproducibility
# ------------------------------------------------------------------------------------------------
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ------------------------------------------------------------------------------------------------
# 1. image preparation + 2. augmentation
# ------------------------------------------------------------------------------------------------
def crop_pad_resize(img, size, level=10):
    """Crop to the head (pixels > level), pad to a square with black, resize."""
    a = np.asarray(img)
    ys, xs = np.nonzero(a > level)
    if len(ys):
        a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = a.shape
    s = max(h, w)
    sq = np.zeros((s, s), np.uint8)
    sq[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = a
    return Image.fromarray(sq).resize((size, size), Image.BILINEAR)


def head_mask(a, level=10):
    """Binary head mask (head vs black background). Its outline does not depend on lesions inside the brain."""
    return (np.asarray(a) > level).astype(np.float32)


def center_shift(m):
    """Horizontal shift (pixels) that puts the centre of the mask on the image centre."""
    col = m.sum(0)
    if col.sum() <= 0:
        return 0.0
    return (m.shape[1] - 1) / 2 - (col * np.arange(m.shape[1])).sum() / col.sum()


def shift_x(a, dx):
    """Shift an array horizontally by dx pixels (rounded), filling with 0 (no wrap-around)."""
    dx = int(round(dx)); out = np.zeros_like(a)
    if dx > 0:
        out[:, dx:] = a[:, :-dx]
    elif dx < 0:
        out[:, :dx] = a[:, -dx:]
    else:
        out = a.copy()
    return out


def midline_angle(img, max_deg=20, step=1, small=96):
    """Head tilt (degrees) that makes the HEAD OUTLINE most left-right symmetric (grid search on a small copy).
    Only the binary head mask is used, so a lesion or mass effect inside the brain cannot bias the angle. For each
    angle: rotate, centre the mask, compare with its left-right flip."""
    m0 = Image.fromarray((head_mask(img) * 255).astype(np.uint8)).resize((small, small), Image.BILINEAR)
    best, best_err = 0.0, np.inf
    for ang in np.arange(-max_deg, max_deg + step, step):
        m = np.asarray(m0.rotate(float(ang), resample=Image.BILINEAR), np.float32) / 255
        if m.sum() <= 0:
            continue
        m = shift_x(m, center_shift(m))
        err = np.abs(m - m[:, ::-1]).sum() / m.sum()
        if err < best_err - 1e-9 or (abs(err - best_err) <= 1e-9 and abs(ang) < abs(best)):
            best, best_err = float(ang), err
    return best


def straighten_image(img, size):
    """Straighten the head: rotate by the estimated tilt, then centre the head mask horizontally."""
    ang = midline_angle(img)
    a = np.asarray(img.rotate(ang, resample=Image.BILINEAR) if ang != 0 else img)
    return Image.fromarray(shift_x(a, center_shift(head_mask(a))).astype(np.uint8))


class SliceDataset(Dataset):
    """image.input = 'single'      : the gray slice copied in the 3 channels (TEKNOFEST pre-training, four classes)
                     'straightened': the same after straightening the head (CAULE split experiments, MIL)."""

    def __init__(self, paths, labels, cfg, base, train):
        self.paths, self.labels = list(paths), [int(v) for v in labels]
        self.size = cfg["image"]["size"]
        self.mode = cfg["image"].get("input", "single")
        assert self.mode in ("single", "straightened"), self.mode
        A, norm = cfg["augmentation"], cfg["normalization"][base]
        geo = [transforms.RandomAffine(degrees=A["rotation_deg"], translate=(A["translate"], A["translate"]),
                                       scale=tuple(A["scale"]))] if train else []
        color = [transforms.ColorJitter(brightness=A["brightness"], contrast=A["contrast"])] if train else []
        if self.mode == "single":
            self.tf = transforms.Compose(geo + color + [transforms.Grayscale(num_output_channels=3), transforms.ToTensor(),
                                                        transforms.Normalize(norm["mean"], norm["std"])])
        else:
            # brightness / contrast on the gray slice, geometric changes on the 3-channel tensor
            self.color = transforms.Compose(color)
            self.geo = transforms.Compose(geo)
            self.norm = transforms.Normalize(list(norm["mean"]), list(norm["std"]))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = crop_pad_resize(Image.open(self.paths[i]).convert("L"), self.size)
        if self.mode == "single":
            return self.tf(img), self.labels[i]
        x = transforms.functional.to_tensor(self.color(straighten_image(img, self.size)))   # (1, H, W) in [0, 1]
        return self.norm(self.geo(torch.cat([x, x, x], 0))), self.labels[i]


# ------------------------------------------------------------------------------------------------
# 3. samplers
# ------------------------------------------------------------------------------------------------
class PatientBalancedSampler(Sampler):
    """Each draw: a class (equal chance) -> a patient who has slices of that class -> one of those slices.
    Patients with many slices therefore do not dominate training."""

    def __init__(self, labels, patients, n, seed):
        self.n, self.rng = n, np.random.default_rng(seed)
        df = pd.DataFrame({"y": list(labels), "p": list(patients)})
        self.pools = {c: [g.index.values for _, g in df[df.y == c].groupby("p")] for c in sorted(df.y.unique())}
        self.classes = list(self.pools)

    def __len__(self):
        return self.n

    def __iter__(self):
        for _ in range(self.n):
            pats = self.pools[self.classes[self.rng.integers(len(self.classes))]]
            idx = pats[self.rng.integers(len(pats))]
            yield int(idx[self.rng.integers(len(idx))])


def class_balanced_sampler(labels, seed):
    labels = np.asarray(labels)
    w = 1.0 / np.bincount(labels)[labels]
    return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=len(labels),
                                 replacement=True, generator=torch.Generator().manual_seed(seed))


# ------------------------------------------------------------------------------------------------
# 4. model
# ------------------------------------------------------------------------------------------------
ARCH = {   # backbone builder, feature size, ImageNet weights, config key of the RadImageNet weights
    "densenet121": (lambda w: models.densenet121(weights=w).features, 1024,
                    models.DenseNet121_Weights.IMAGENET1K_V1, "radimagenet_densenet121"),
    "resnet50":    (lambda w: nn.Sequential(*list(models.resnet50(weights=w).children())[:8]), 2048,
                    models.ResNet50_Weights.IMAGENET1K_V1, "radimagenet_resnet50"),
    # ImageNet start only (no RadImageNet weights for these two)
    "resnet18":    (lambda w: nn.Sequential(*list(models.resnet18(weights=w).children())[:8]), 512,
                    models.ResNet18_Weights.IMAGENET1K_V1, None),
    "efficientnet_b0": (lambda w: models.efficientnet_b0(weights=w).features, 1280,   # ends with conv + BN + SiLU
                        models.EfficientNet_B0_Weights.IMAGENET1K_V1, None),
}


def arch_name(cfg):
    return cfg.get("model", "densenet121")


class Net(nn.Module):
    """Backbone + one linear head. DenseNet121: same forward pass as torchvision (ReLU after the features).
    ResNets: conv1 ... layer4 (already ends with ReLU), then average pooling."""

    def __init__(self, n_classes, arch="densenet121"):
        super().__init__()
        build, dim, _, _ = ARCH[arch]
        self.arch = arch
        self.features = build(None)
        self.head = nn.Linear(dim, n_classes)

    def forward(self, x):
        f = self.features(x)
        f = F.relu(f) if self.arch == "densenet121" else f
        return self.head(F.adaptive_avg_pool2d(f, 1).flatten(1))


def build_model(cfg, init, n_classes, pretrained_ckpt=None):
    """init: 'imagenet' | 'radimagenet'. pretrained_ckpt: a TEKNOFEST checkpoint (backbone only is reused).
    load_state_dict is STRICT: any mismatch stops the run instead of silently keeping random weights."""
    arch = arch_name(cfg)
    build, _, imagenet_w, rad_key = ARCH[arch]
    m = Net(n_classes, arch)
    if pretrained_ckpt is not None:
        m.features.load_state_dict(torch.load(pretrained_ckpt, map_location="cpu")["features"])
    elif init == "imagenet":
        m.features.load_state_dict(build(imagenet_w).state_dict())
    elif rad_key is None:
        raise SystemExit(f"no RadImageNet weights for {arch}")
    else:
        m.features.load_state_dict(torch.load(cfg["weights"][rad_key], map_location="cpu"))
    return m


# ------------------------------------------------------------------------------------------------
# 5. training loop
# ------------------------------------------------------------------------------------------------
@torch.no_grad()
def predict(model, loader, device, amp=None, max_batches=None):
    """Always in full precision (float32): 16-bit numbers overflow for RadImageNet-based models (their weights
    are about 16 times larger). `amp` is ignored."""
    model.eval()
    out = []
    for b, (x, _) in enumerate(loader):
        if max_batches and b >= max_batches:
            break
        out.append(torch.softmax(model(x.to(device, non_blocking=True)).float(), 1).cpu())
    p = torch.cat(out).numpy()
    if not np.isfinite(p).all():
        raise FloatingPointError(f"{int((~np.isfinite(p)).any(1).sum())} predictions are NaN/inf - stopping")
    return p


def lr_from_check(cfg, base):
    """lr: lrcheck in a config = the rule of the paper, applied automatically: the learning rate with the best TEKNOFEST validation macro F1 in lrcheck/summary.csv. If the best is at the edge
    of the grid, stop: the grid must be extended first (as was done for RadImageNet), never guessed."""
    f = runs_dir(cfg, False) / "lrcheck" / "summary.csv"
    if not f.exists():
        raise SystemExit(f"lr 'lrcheck' but {f} does not exist: run `train.py lrcheck --config ...` first.")
    d = pd.read_csv(f); d = d[d.init == base]
    best = d.sort_values(["best_val_macro_f1", "lr"], ascending=[False, True]).iloc[0]
    if best.lr in (d.lr.min(), d.lr.max()):
        raise SystemExit(f"best lr {best.lr:g} is at the EDGE of the grid {sorted(d.lr)}: extend lr_check first.")
    return float(best.lr)


def lr_for(cfg, base):
    """Learning rate of a starting point: one number for all, or {imagenet: .., radimagenet: ..}."""
    lr = cfg["training"]["lr"]
    lr = lr[base] if isinstance(lr, dict) else lr
    if lr == "lrcheck":
        return lr_from_check(cfg, base)
    if lr is None:
        raise SystemExit(f"No learning rate set for '{base}' in the config: run `train.py lrcheck` and decide it first.")
    return float(lr)


def fit(model, train_dl, val_dl, val_y, cfg, out, max_epochs, patience, device, smoke=None, lr=None):
    T = cfg["training"]
    # mixed precision with bfloat16: same speed as float16 but the same number range as float32,
    # so no overflow and no gradient scaler needed
    amp = bool(T["amp"]) and device.type == "cuda" and torch.cuda.is_bf16_supported()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(T["weight_decay"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    loss_fn = nn.CrossEntropyLoss()
    best, bad, log = -1.0, 0, []
    for ep in range(1, max_epochs + 1):
        model.train(); t0, tot, n, skipped = time.time(), 0.0, 0, 0
        for b, (x, y) in enumerate(train_dl):
            if smoke and b >= smoke:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                loss = loss_fn(model(x).float(), y)
            if not torch.isfinite(loss):            # never expected with bfloat16; counted and reported
                skipped += 1; continue
            loss.backward(); opt.step()
            tot += loss.item() * len(y); n += len(y)
        sched.step()
        p = predict(model, val_dl, device, amp, max_batches=smoke)
        yv, yp = np.asarray(val_y)[:len(p)], p.argmax(1)
        f1, acc = f1_score(yv, yp, average="macro", zero_division=0), accuracy_score(yv, yp)
        improved = f1 > best
        if improved:
            best, bad = f1, 0
            torch.save({"features": model.features.state_dict(), "head": model.head.state_dict(),
                        "model": model.state_dict(), "epoch": ep, "val_macro_f1": f1}, out / "best.pt")
        else:
            bad += 1
        log.append({"epoch": ep, "train_loss": tot / max(n, 1), "val_macro_f1": f1, "val_accuracy": acc,
                    "lr": opt.param_groups[0]["lr"], "skipped_batches": skipped, "seconds": round(time.time() - t0)})
        print(f"  epoch {ep:2d}  loss {tot / max(n, 1):.4f}  val macro F1 {f1:.4f}  acc {acc:.4f}"
              f"{'  *best*' if improved else ''}{f'  SKIPPED {skipped} batches' if skipped else ''}"
              f"  ({log[-1]['seconds']} s)", flush=True)
        pd.DataFrame(log).to_csv(out / "log.csv", index=False)
        if patience and bad >= patience:
            print(f"  early stop: no improvement for {patience} epochs"); break
    return best


def loader(ds, cfg, sampler=None, shuffle=False):
    return DataLoader(ds, batch_size=cfg["training"]["batch_size"], sampler=sampler, shuffle=shuffle,
                      num_workers=cfg["training"]["num_workers"], pin_memory=True)


# ------------------------------------------------------------------------------------------------
# commands
# ------------------------------------------------------------------------------------------------
def runs_dir(cfg, smoke):
    """TEKNOFEST pre-training folder of the backbone (config: paths.runs_name)."""
    name = cfg["paths"].get("runs_name", "runs")
    return Path(cfg["paths"]["output_dir"]) / (f"smoke_{arch_name(cfg)}" if smoke else name)


def pretrain(cfg, init, device, smoke=None):
    out = runs_dir(cfg, smoke) / f"pretrain_{init}"
    if (out / "done.json").exists():
        print(f"[pretrain {init}] done - skipped"); return out / "best.pt"
    out.mkdir(parents=True, exist_ok=True)
    seed = cfg["training"]["pretrain_seed"]; set_seed(seed)
    tek = pd.read_csv(Path(cfg["paths"]["output_dir"]) / "teknofest_manifest.csv")
    tr, va = tek[tek.split == "train"], tek[tek.split == "val"]
    print(f"[pretrain {init}] TEKNOFEST train {len(tr)} / val {len(va)} slices, 3 classes")
    train_dl = loader(SliceDataset(tr.path, tr.label, cfg, init, True), cfg, class_balanced_sampler(tr.label, seed))
    val_dl = loader(SliceDataset(va.path, va.label, cfg, init, False), cfg)
    model = build_model(cfg, init, 3).to(device)
    epochs = 2 if smoke else cfg["training"]["pretrain_epochs"]
    lr = lr_for(cfg, init)
    print(f"  learning rate {lr:g}")
    best = fit(model, train_dl, val_dl, va.label.values, cfg, out, epochs, None, device, smoke, lr)
    json.dump({"init": init, "seed": seed, "lr": lr, "best_val_macro_f1": best}, open(out / "done.json", "w"), indent=1)
    return out / "best.pt"


def lr_check(cfg, device):
    """Short TEKNOFEST runs with several learning rates, for both starting weights (TEKNOFEST only)."""
    C, seed = cfg["lr_check"], cfg["training"]["pretrain_seed"]
    tek = pd.read_csv(Path(cfg["paths"]["output_dir"]) / "teknofest_manifest.csv")
    tr, va = tek[tek.split == "train"], tek[tek.split == "val"]
    rows = []
    for init in C.get("inits", ["imagenet", "radimagenet"]):
        for lr in list(C["lrs"]) + list(C.get("extend", {}).get(init, [])):
            lr = float(lr)
            out = runs_dir(cfg, False) / "lrcheck" / f"{init}_lr{lr:g}"
            if (out / "done.json").exists():
                rows.append(json.load(open(out / "done.json"))); print(f"[lrcheck {init} lr {lr:g}] done - skipped"); continue
            out.mkdir(parents=True, exist_ok=True); set_seed(seed)
            print(f"[lrcheck {init} lr {lr:g}] {C['epochs']} epochs")
            train_dl = loader(SliceDataset(tr.path, tr.label, cfg, init, True), cfg, class_balanced_sampler(tr.label, seed))
            val_dl = loader(SliceDataset(va.path, va.label, cfg, init, False), cfg)
            model = build_model(cfg, init, 3).to(device)
            best = fit(model, train_dl, val_dl, va.label.values, cfg, out, C["epochs"], None, device, None, float(lr))
            log = pd.read_csv(out / "log.csv")
            r = {"init": init, "lr": float(lr), "best_val_macro_f1": round(best, 4),
                 "final_train_loss": round(float(log.train_loss.iloc[-1]), 4)}
            json.dump(r, open(out / "done.json", "w")); rows.append(r)
            (out / "best.pt").unlink(missing_ok=True)          # checkpoints of this check are not needed
    res = pd.DataFrame(rows)
    print("\n===== LEARNING-RATE CHECK (TEKNOFEST validation) =====")
    print(res.to_string(index=False))
    res.to_csv(runs_dir(cfg, False) / "lrcheck" / "summary.csv", index=False)


def caule_split(cfg, fold):
    o = Path(cfg["paths"]["output_dir"])
    caule = pd.read_csv(o / "caule_manifest.csv", dtype={"patient_group": str, "code": str})
    folds = pd.read_csv(o / "caule_folds_fourclass.csv", dtype={"patient_group": str})
    caule = caule.merge(folds, on="patient_group", how="left")
    assert caule.fold.notna().all(), "some CAULE slices have no fold"
    test = caule[caule.fold == fold]
    val = caule[(caule.fold != fold) & (caule[f"inner_val_{fold}"] == 1)]
    train = caule[(caule.fold != fold) & (caule[f"inner_val_{fold}"] == 0)]
    # leakage guard: the three sets share no patient
    a, b, c = set(train.patient_group), set(val.patient_group), set(test.patient_group)
    assert not (a & b or a & c or b & c), "patient overlap between train/val/test"
    caule, train, val, test = (apply_task(cfg, x) for x in (caule, train, val, test))
    return caule, train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)

def replication_split(cfg, fold=0):
    """Published protocol of the dataset authors: IMAGE-level stratified split, 80% training / validation and 20%
    test, then 20% of training / validation for validation (about 64 / 16 / 20). One split (seed 42); only the
    training seed changes between runs."""
    from sklearn.model_selection import train_test_split
    o = Path(cfg["paths"]["output_dir"])
    caule = apply_task(cfg, pd.read_csv(o / "caule_manifest.csv", dtype={"patient_group": str, "code": str})).reset_index(drop=True)
    s = cfg["folds"]["seed"]
    dev, test = train_test_split(caule, test_size=0.20, stratify=caule.label, random_state=s)
    train, val = train_test_split(dev, test_size=0.20, stratify=dev.label, random_state=s)
    shared = len(set(test.patient_group) & set(train.patient_group))
    print(f"  image-level split: {len(train)}/{len(val)}/{len(test)} slices; {shared} of "
          f"{test.patient_group.nunique()} test patients also have slices in training")
    return caule, train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def pretrained_path(cfg, start, smoke):
    """TEKNOFEST checkpoint. paths.pretrain_runs (optional) = folder whose checkpoints are reused, so the same
    TEKNOFEST pre-training is not repeated."""
    if start not in ("IT", "RT"):
        return None
    src = cfg["paths"].get("pretrain_runs")
    root = Path(cfg["paths"]["output_dir"]) / src if (src and not smoke) else runs_dir(cfg, smoke)
    return root / f"pretrain_{BASE[start]}" / "best.pt"


def finetune(cfg, start, fold, seed, device, smoke=None, split="patient"):
    folder = {"patient": "finetune", "replication": "image_split"}[split]
    out = runs_dir(cfg, smoke) / folder / start / f"fold{fold}" / f"seed{seed}"
    if (out / "done.json").exists():
        print(f"[finetune {start} fold {fold} seed {seed}] done - skipped"); return
    ck = pretrained_path(cfg, start, smoke)
    if ck is not None and not ck.exists():
        raise FileNotFoundError(f"{start} needs the TEKNOFEST checkpoint {ck}: run `pretrain` first")
    out.mkdir(parents=True, exist_ok=True); set_seed(seed)
    _, tr, va, te = {"patient": caule_split, "replication": replication_split}[split](cfg, fold)
    print(f"[finetune{'' if split == 'patient' else ' image-level'} {start} fold {fold} seed {seed}] train {tr.patient_group.nunique()} patients/{len(tr)} slices, "
          f"val {va.patient_group.nunique()}/{len(va)}, test {te.patient_group.nunique()}/{len(te)}")
    base = BASE[start]
    sampler = PatientBalancedSampler(tr.label, tr.patient_group, len(tr), seed)
    train_dl = loader(SliceDataset(tr.path, tr.label, cfg, base, True), cfg, sampler)
    val_dl = loader(SliceDataset(va.path, va.label, cfg, base, False), cfg)
    model = build_model(cfg, base, n_out(cfg), ck).to(device)
    epochs = 2 if smoke else cfg["training"]["finetune_max_epochs"]
    best = fit(model, train_dl, val_dl, va.label.values, cfg, out, epochs, cfg["training"]["patience"], device, smoke,
               lr_for(cfg, base))

    # predictions on the untouched test fold, with the best checkpoint
    model.load_state_dict({**{f"features.{k}": v for k, v in torch.load(out / "best.pt", map_location="cpu")["features"].items()},
                           **{f"head.{k}": v for k, v in torch.load(out / "best.pt", map_location="cpu")["head"].items()}})
    amp = bool(cfg["training"]["amp"]) and device.type == "cuda"
    p = predict(model, loader(SliceDataset(te.path, te.label, cfg, base, False), cfg), device, amp, max_batches=smoke)
    te = te.iloc[:len(p)].copy()
    cols = ["stem", "patient_group", "code", "label", "protocol", "patient_type", "prob_stroke"]
    if n_out(cfg) == 2:
        te["prob_stroke"] = p[:, 1]
    else:                                   # four classes: all probabilities + predicted class
        te["prob_stroke"] = 1 - p[:, 0]
        for k in range(p.shape[1]):
            te[f"prob_{k}"] = p[:, k]
        te["pred"] = p.argmax(1)
        cols += [f"prob_{k}" for k in range(p.shape[1])] + ["pred"]
    te[cols].to_csv(out / "test_predictions.csv", index=False)
    json.dump({"start": start, "fold": fold, "seed": seed, "best_val_macro_f1": best,
               "best_epoch": int(torch.load(out / "best.pt", map_location="cpu")["epoch"])},
              open(out / "done.json", "w"), indent=1)



def fourclass(cfg, device, smoke=None):
    """Four-class task with patient-level cross-validation: every start x fold x seed of the config."""
    T = cfg["training"]
    for s in [s for s in ["IT", "RT"] if s in T["starts"]]:
        if not pretrained_path(cfg, s, smoke).exists():
            raise FileNotFoundError(f"{pretrained_path(cfg, s, smoke)}: run `python train.py pretrain` first")
    starts, folds, seeds = (T["starts"][:1], [0], [0]) if smoke else (T["starts"], range(cfg["folds"]["n_folds"]), T["seeds"])
    for seed in seeds:                      # complete seeds first
        for start in starts:
            for fold in folds:
                finetune(cfg, start, fold, seed, device, smoke)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["smoke", "pretrain", "lrcheck", "fourclass", "replication"])
    ap.add_argument("--config", default="base")
    ap.add_argument("--init", choices=["imagenet", "radimagenet"], default="imagenet")
    a = ap.parse_args()
    cfg = load_config(a.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "")
          + f" | model: {arch_name(cfg)} | runs: {runs_dir(cfg, False)}")
    if a.command == "smoke":
        import shutil
        shutil.rmtree(runs_dir(cfg, True), ignore_errors=True)   # always a fresh test
        pretrain(cfg, a.init, device, smoke=5)                    # 5 batches per epoch, 2 epochs
        print("\nSMOKE TEST PASSED. Outputs in", runs_dir(cfg, True))
    elif a.command == "pretrain":
        pretrain(cfg, a.init, device)
    elif a.command == "lrcheck":
        lr_check(cfg, device)
    elif a.command == "fourclass":
        fourclass(cfg, device)
    elif a.command == "replication":
        for seed in cfg["training"]["seeds"]:
            for start in cfg["training"]["starts"]:
                finetune(cfg, start, 0, seed, device, split="replication")


if __name__ == "__main__":
    main()

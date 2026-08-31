#!/usr/bin/env python
"""Cross-validated finetuning for Task 3 (brain age).

Every run reports THREE numbers, because optimising the first alone is how this
task gets lost:

  * random K-fold CV over all 494 -- comparable across our own experiments, but
    in-domain and badly optimistic (frozen probe scores 5.99 here and 11.04 under
    shift);
  * cohort transfer A->B / B->A -- the two blocks differ by 24 years of mean age,
    and A->B reproduced the published FOMO25 leaderboard almost exactly
    (11.04 MAE / r 0.73 against a winning 10.96 / 0.651). This is the number that
    predicts the test set;
  * predicted sd vs. label sd -- the shrinkage diagnostic. A model hedging toward
    the training mean shows up here long before it shows up in MAE.

Usage:
    python -m fomo26.task3_brainage.train --protocol cv --folds 5 --epochs 30
    python -m fomo26.task3_brainage.train --protocol ab --epochs 30
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from fomo26.common.backbone import load_backbone
from fomo26.task3_brainage.data import LR_AXIS, SHAPE, load_all
from fomo26.task3_brainage.model import BrainAgeNet

CONFIG = "/home/lukas/projects/3Ddinov3/work_dir/fomo300k/config.yaml"
CKPT = "/home/lukas/projects/3Ddinov3/work_dir/fomo300k/teacher_213799.pth"


class AgeSet(Dataset):
    """Fixed-size volumes straight out of the fp16 memmap.

    Augmentation is deliberately minimal, and the omissions are the point:

      * **No spatial scaling / zoom.** Apparent brain volume and CSF fraction
        ARE the age signal (brain volume correlates with age at r = -0.28 and the
        ventricle proxy at +0.62 in this set). Rescaling the volume would train
        the model to ignore exactly what it should be reading.
      * **No translation jitter.** The brain is already bbox-centred, which is
        the point of `center_in_box`, and the largest brains leave only ~1 voxel
        of margin on the L/R axis -- a shift would clip them.
      * **Left-right flip only.** Anatomically valid (age has no lateralised
        target, unlike the segmentation harness where flips corrupted laterality).
      * Mild intensity gamma/gain and light noise, since the per-volume intensity
        scale is arbitrary anyway.

    The FOMO25 paper independently reports that heavy augmentation hurt the
    classification and regression tasks, which matches this reasoning.
    """

    def __init__(self, vols, ages, idx, train=True, noise=0.02, gamma=0.15):
        self.vols, self.ages, self.idx = vols, ages, idx
        self.train, self.noise, self.gamma = train, noise, gamma

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        v = np.asarray(self.vols[j], dtype=np.float32)
        if self.train:
            if np.random.rand() < 0.5:
                v = np.flip(v, axis=LR_AXIS)
            v = np.ascontiguousarray(v)
            fg = v > -1.0
            if self.gamma > 0:                      # gamma on the [0,1] mapping of foreground
                g = float(np.exp(np.random.uniform(-self.gamma, self.gamma)))
                u = np.clip((v[fg] + 1.0) / 2.0, 0, 1) ** g
                v[fg] = u * 2.0 - 1.0
            if self.noise > 0:
                v[fg] += np.random.randn(int(fg.sum())).astype(np.float32) * self.noise
            np.clip(v, -1.0, 1.0, out=v)
        return torch.from_numpy(np.ascontiguousarray(v))[None], np.float32(self.ages[j])


def balanced_weights(ages, bin_width=5.0):
    """Inverse-frequency sample weights over age bins.

    Measured worth ~1.5 MAE under cohort shift (11.04 -> 9.57): without it the
    model spends its capacity on the two modes of a bimodal training set and
    hedges everywhere else.
    """
    edges = np.arange(np.floor(ages.min()), np.ceil(ages.max()) + bin_width, bin_width)
    h, _ = np.histogram(ages, bins=edges)
    b = np.clip(np.digitize(ages, edges) - 1, 0, len(h) - 1)
    w = 1.0 / np.maximum(h[b], 1)
    return w / w.mean()


@torch.no_grad()
def predict(net, vols, ages, idx, device, bs=4, tta=True):
    """-> predicted ages for `idx`, optionally averaged over the L/R flip."""
    net.eval()
    out = []
    for i in range(0, len(idx), bs):
        chunk = idx[i:i + bs]
        v = torch.from_numpy(np.asarray(vols[chunk], dtype=np.float32))[:, None].to(device)
        _, age = net(v)
        if tta:
            _, age2 = net(torch.flip(v, dims=[2 + LR_AXIS]))
            age = 0.5 * (age + age2)
        out.append(age.float().cpu().numpy())
    return np.concatenate(out)


def metrics(pred, y):
    return {"mae": float(np.abs(pred - y).mean()),
            "r": float(pearsonr(pred, y)[0]) if len(y) > 2 else float("nan"),
            "pred_sd": float(pred.std()), "true_sd": float(y.std())}


def deshrink(pred, pred_ref, y_ref):
    """Invert regression-to-the-mean using TRAIN-side statistics only.

    Fits the scalar sd(y_ref)/sd(pred_ref) on data whose labels we are allowed to
    see, then applies it. Worth ~1.5 MAE under shift and, unlike matching to the
    published test moments, assumes nothing about the test distribution -- that
    variant made A->B *worse* (11.04 -> 14.64) and is deliberately not used here.
    Note it is affine, so it cannot change the correlation metric.
    """
    s = y_ref.std() / max(pred_ref.std(), 1e-6)
    return (pred - pred_ref.mean()) * s + pred_ref.mean()


def fit_fold(vols, ages, tr, te, args, device, backbone):
    nu = len(backbone.blocks) if args.unfreeze < 0 else args.unfreeze
    net = BrainAgeNet(backbone, pool=args.pool, n_unfrozen=nu,
                      dropout=args.dropout, sigma=args.sigma,
                      stride=args.stride, grad_ckpt=bool(args.grad_ckpt)).to(device)

    ds = AgeSet(vols, ages, tr, train=True, noise=args.noise, gamma=args.gamma)
    sampler = (WeightedRandomSampler(balanced_weights(ages[tr]), len(tr), replacement=True)
               if args.balanced else None)
    dl = DataLoader(ds, batch_size=args.bs, sampler=sampler, shuffle=sampler is None,
                    num_workers=args.workers, pin_memory=True, drop_last=True,
                    persistent_workers=args.workers > 0)

    head_params = [p for n, p in net.named_parameters()
                   if p.requires_grad and not n.startswith("backbone.")]
    bb_params = [p for n, p in net.named_parameters()
                 if p.requires_grad and n.startswith("backbone.")]
    groups = [{"params": head_params, "lr": args.lr}]
    if bb_params:
        groups.append({"params": bb_params, "lr": args.lr * args.bb_lr_mult})
    opt = torch.optim.AdamW(groups, weight_decay=args.wd)
    steps = max(1, args.epochs * len(dl))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[g["lr"] for g in groups], total_steps=steps, pct_start=0.2)

    step = 0
    for ep in range(args.epochs):
        net.train()
        tot = n = 0.0
        for v, y in dl:
            v, y = v.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits, age = net(v)
            loss, _ = net.loss(logits, age, y, l1_weight=args.l1_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.trainable_parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            tot += float(loss.detach()) * len(y)
            n += len(y)
        if (ep + 1) % args.log_every == 0 or ep == args.epochs - 1:
            p = predict(net, vols, ages, te, device, args.eval_bs, tta=False)
            m = metrics(p, ages[te])
            print(f"    ep {ep+1:3d}/{args.epochs}  loss {tot/max(n,1):.3f}  "
                  f"val MAE {m['mae']:.2f}  r {m['r']:.3f}  sd {m['pred_sd']:.1f}"
                  f"/{m['true_sd']:.1f}", flush=True)
    return net


def main():
    ap = argparse.ArgumentParser(description="FOMO26 Task 3 -- brain age finetuning")
    ap.add_argument("--protocol", default="cv", choices=("cv", "ab", "ba"))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--bb_lr_mult", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--unfreeze", type=int, default=4,
                    help="trainable trailing blocks; -1 = full unfreeze")
    ap.add_argument("--stride", type=int, default=None,
                    help="patch-embed stride; 16 = native, 8 = 2x token resolution")
    ap.add_argument("--grad_ckpt", type=int, default=0)
    ap.add_argument("--pool", default="octant", choices=("octant", "attn"))
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--sigma", type=float, default=2.0)
    ap.add_argument("--l1_weight", type=float, default=1.0)
    ap.add_argument("--noise", type=float, default=0.02)
    ap.add_argument("--gamma", type=float, default=0.15)
    ap.add_argument("--balanced", type=int, default=1)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--eval_bs", type=int, default=4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--log_every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="work_dir/fomo26_task3")
    ap.add_argument("--tag", default="run")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = Path(args.out) / args.tag
    out.mkdir(parents=True, exist_ok=True)

    recs, vols, ages, cohort = load_all()
    vols = np.asarray(vols)               # 5.3 GB fp16 -- pull into RAM, epochs stay disk-free
    print(f"{len(recs)} cases, shape {SHAPE}, age {ages.mean():.1f}+-{ages.std():.1f}")

    device = torch.device(args.device)
    backbone, _ = load_backbone(CONFIG, CKPT, str(device))

    if args.protocol == "cv":
        from sklearn.model_selection import KFold
        splits = list(KFold(args.folds, shuffle=True, random_state=args.seed).split(np.arange(len(ages))))
    else:
        a, b = (0, 1) if args.protocol == "ab" else (1, 0)
        splits = [(np.where(cohort == a)[0], np.where(cohort == b)[0])]

    oof = np.full(len(ages), np.nan, dtype=np.float32)
    t0 = time.time()
    for k, (tr, te) in enumerate(splits):
        print(f"  fold {k}: train {len(tr)} (mean age {ages[tr].mean():.1f}) "
              f"-> test {len(te)} (mean {ages[te].mean():.1f})", flush=True)
        net = fit_fold(vols, ages, tr, te, args, device, backbone)
        p = predict(net, vols, ages, te, device, args.eval_bs, tta=True)
        oof[te] = p
        m = metrics(p, ages[te])
        # train-side reference for the de-shrink, fitted on the fold's OWN training split
        ptr = predict(net, vols, ages, tr, device, args.eval_bs, tta=True)
        md = metrics(deshrink(p, ptr, ages[tr]), ages[te])
        print(f"    fold {k}: MAE {m['mae']:.2f} r {m['r']:.3f} sd {m['pred_sd']:.1f}"
              f"/{m['true_sd']:.1f} | de-shrunk MAE {md['mae']:.2f}", flush=True)
        torch.save({"state_dict": {k2: v.cpu() for k2, v in net.state_dict().items()
                                   if not k2.startswith("backbone.") or v.requires_grad},
                    "args": vars(args), "fold": k},
                   out / f"fold{k}_{args.protocol}.pth")

    ok = ~np.isnan(oof)
    m = metrics(oof[ok], ages[ok])
    print(f"\n[{args.protocol}] overall MAE {m['mae']:.3f}  r {m['r']:.3f}  "
          f"pred sd {m['pred_sd']:.1f} vs true {m['true_sd']:.1f}  "
          f"({time.time()-t0:.0f}s)")
    np.save(out / f"oof_{args.protocol}.npy", oof)
    (out / f"metrics_{args.protocol}.json").write_text(json.dumps(
        {"metrics": m, "args": vars(args)}, indent=2))


if __name__ == "__main__":
    main()

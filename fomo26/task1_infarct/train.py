"""Cross-validated fine-tuning of the dense lesion head for Task 1.

Protocol notes, because the sample size makes the usual defaults misleading:

* Folds are stratified on the image label and the SUBJECT is the split unit, so
  no session of a subject straddles the boundary.
* Out-of-fold predictions are pooled across folds into ONE AUROC over all 21
  cases. Per-fold AUROC on 4 cases is meaningless and is not reported.
* The primary selection metric is held-out per-lesion detection sensitivity and
  Dice, not AUROC. With 13 positives the bootstrap CI on 21-case AUROC spans
  ~0.24, so it cannot separate a good model from a mediocre one; lesion-level
  metrics have an order of magnitude more independent units.
* Crops are foreground-oversampled. Lesions occupy a median 635 mm^3 inside a
  ~3,000,000 mm^3 brain, so uniformly random 96^3 crops would contain a lesion
  in well under 1% of draws and the head would only ever learn "predict empty".

Usage:
    PYTHONPATH=. ./env/bin/python -m fomo26.task1_infarct.train \\
        --ckpt work_dir/fomo300k/teacher_213799.pth \\
        --config work_dir/fomo300k/config.yaml \\
        --out work_dir/fomo26_task1/methods_v1
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from monai.inferers import sliding_window_inference
from monai.losses import DiceLoss
from scipy import ndimage
from sklearn.model_selection import StratifiedKFold

from fomo26.common.backbone import load_backbone
from fomo26.common.metrics import auroc_ci, dice, lesion_detection
from fomo26.task1_infarct.data import MODALITIES, load_all, labels_of
from fomo26.task1_infarct.model import (MultiModalDenseLesionNet, SegOnlyWrapper,
                                        pool_score, slim_state_dict)


# --------------------------------------------------------------------------- #
# sampling + augmentation
# --------------------------------------------------------------------------- #
def _rand_center(shape, roi, rng):
    return [rng.integers(r // 2, max(r // 2 + 1, s - r // 2)) for s, r in zip(shape, roi)]


def _crop(arr, center, roi):
    """Center-crop with edge padding; `arr` is (C, X, Y, Z) or (X, Y, Z)."""
    single = arr.ndim == 3
    a = arr[None] if single else arr
    out = np.zeros((a.shape[0], *roi), dtype=a.dtype)
    src, dst = [], []
    for ax in range(3):
        lo = int(center[ax]) - roi[ax] // 2
        hi = lo + roi[ax]
        s0, s1 = max(0, lo), min(a.shape[ax + 1], hi)
        src.append(slice(s0, s1))
        dst.append(slice(s0 - lo, s0 - lo + (s1 - s0)))
    out[(slice(None), *dst)] = a[(slice(None), *src)]
    return out[0] if single else out


def sample_patch(case, roi, rng, fg_prob=0.5, fg_index=None):
    """One (image, label) crop. With prob `fg_prob` centred on a lesion voxel."""
    shape = case.shape
    center = None
    if fg_index is not None and len(fg_index[0]) and rng.random() < fg_prob:
        j = rng.integers(len(fg_index[0]))
        center = [int(fg_index[ax][j]) for ax in range(3)]
        # jitter so the lesion is not always dead-centre
        center = [int(np.clip(c + rng.integers(-r // 4, r // 4 + 1), 0, s - 1))
                  for c, r, s in zip(center, roi, shape)]
    if center is None:
        center = _rand_center(shape, roi, rng)

    img = _crop(case.images, center, roi)
    seg = np.zeros(roi, dtype=np.float32) if case.seg is None else \
        _crop(case.seg.astype(np.float32), center, roi)
    return img, seg


def augment(img, seg, rng):
    """Light geometric + intensity augmentation.

    Flips are safe for this task: infarct PRESENCE is laterality-invariant. (They
    are not safe for tasks with left/right or superior/inferior class labels --
    see the segmentation harness notes.) Axis order is (in-plane, in-plane,
    slice), so only the 0-1 plane gets 90 degree rotations.
    """
    for ax in range(3):
        if rng.random() < 0.5:
            img = np.flip(img, axis=ax + 1)
            seg = np.flip(seg, axis=ax)
    if rng.random() < 0.5:
        k = int(rng.integers(1, 4))
        img = np.rot90(img, k, axes=(1, 2))
        seg = np.rot90(seg, k, axes=(0, 1))

    img = np.ascontiguousarray(img)
    seg = np.ascontiguousarray(seg)

    if rng.random() < 0.3:                      # gaussian noise
        img = img + rng.normal(0, rng.uniform(0.01, 0.05), img.shape).astype(np.float32)
    if rng.random() < 0.3:                      # per-modality gamma on [-1,1] data
        for m in range(img.shape[0]):
            g = float(rng.uniform(0.7, 1.4))
            x = np.clip((img[m] + 1) / 2, 0, 1) ** g
            img[m] = x * 2 - 1
    if rng.random() < 0.2:                      # intensity scale/shift
        img = img * float(rng.uniform(0.9, 1.1)) + float(rng.uniform(-0.1, 0.1))
    return np.clip(img, -1, 1).astype(np.float32), seg.astype(np.float32)


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
def deep_supervision_loss(outs, target, dice_loss, bce, weights=(1.0, 0.5, 0.25)):
    if not isinstance(outs, list):
        outs = [outs]
        weights = (1.0,)
    total = 0.0
    for w, o in zip(weights, outs):
        t = target
        if o.shape[2:] != target.shape[2:]:
            t = F.interpolate(target, size=o.shape[2:], mode="nearest")
        total = total + w * (dice_loss(o, t) + bce(o, t))
    return total / sum(weights[:len(outs)])


def train_fold(backbone, cases, train_idx, args, device, seed=0):
    net = MultiModalDenseLesionNet(
        backbone, n_modalities=len(args.modalities), dec_ch=args.dec_ch,
        stride=args.stride, freeze_backbone=args.freeze, cls_head=args.cls_head,
        n_unfrozen=args.unfreeze_last,
    ).to(device)

    dec, bb = net.trainable_parameters()
    groups = [{"params": dec, "lr": args.lr}]
    if bb:
        groups.append({"params": bb, "lr": args.lr * args.backbone_lr_scale})
    opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[g["lr"] for g in groups], total_steps=args.iters, pct_start=0.1)

    dice_loss = DiceLoss(sigmoid=True, batch=True, smooth_nr=1e-5, smooth_dr=1e-5)
    bce = torch.nn.BCEWithLogitsLoss()
    cls_bce = torch.nn.BCEWithLogitsLoss()

    fg_index = {i: (np.nonzero(cases[i].seg) if cases[i].seg is not None else None)
                for i in train_idx}
    rng = np.random.default_rng(seed)
    roi = tuple(args.roi)

    net.train()
    t0 = time.time()
    for it in range(args.iters):
        imgs, segs, labs = [], [], []
        for _ in range(args.batch_size):
            i = int(rng.choice(train_idx))
            img, seg = sample_patch(cases[i], roi, rng, args.fg_prob, fg_index[i])
            img, seg = augment(img, seg, rng)
            imgs.append(img)
            segs.append(seg)
            labs.append(float(cases[i].label))

        x = torch.from_numpy(np.stack(imgs)).to(device, non_blocking=True)
        y = torch.from_numpy(np.stack(segs)).unsqueeze(1).to(device, non_blocking=True)
        yl = torch.tensor(labs, device=device)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(x)
        loss = deep_supervision_loss(out["seg"], y, dice_loss, bce)
        if args.cls_head and out["logit"] is not None:
            loss = loss + args.cls_weight * cls_bce(out["logit"].float(), yl)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 5.0)
        opt.step()
        sched.step()

        if (it + 1) % args.log_every == 0:
            print(f"    it {it + 1}/{args.iters}  loss {loss.item():.4f}  "
                  f"({(time.time() - t0) / (it + 1):.2f}s/it)", flush=True)
    return net


@torch.no_grad()
def predict_case(net, case, roi, device, overlap=0.25, sw_batch=2):
    net.eval()
    x = torch.from_numpy(case.images)[None].to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = sliding_window_inference(
            x, roi, sw_batch, SegOnlyWrapper(net), overlap=overlap, mode="gaussian")
    prob = torch.sigmoid(logits.float())[0, 0].cpu().numpy()

    logit_cls = None
    if net.cls_head:
        # image-level logit: max over windows, matching how the map is pooled
        vals = []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for c in _window_centers(case.shape, roi, overlap):
                patch = torch.from_numpy(_crop(case.images, c, roi))[None].to(device)
                vals.append(float(net(patch)["logit"].float().item()))
        logit_cls = max(vals)
    return prob, logit_cls


def _window_centers(shape, roi, overlap):
    step = [max(1, int(r * (1 - overlap))) for r in roi]
    axes = []
    for s, r, st in zip(shape, roi, step):
        cs = list(range(r // 2, max(r // 2 + 1, s - r // 2), st))
        if cs[-1] < s - r // 2:
            cs.append(max(r // 2, s - r // 2))
        axes.append(cs)
    return [(a, b, c) for a in axes[0] for b in axes[1] for c in axes[2]]


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default="work_dir/fomo300k/teacher_213799.pth")
    ap.add_argument("--config", default="work_dir/fomo300k/config.yaml")
    ap.add_argument("--out", default="work_dir/fomo26_task1/methods_v1")
    ap.add_argument("--modalities", nargs="+", default=["dwi", "adc", "flair"],
                    choices=list(MODALITIES))
    ap.add_argument("--spacing", type=float, default=1.0)
    ap.add_argument("--roi", type=int, nargs=3, default=[96, 96, 96])
    ap.add_argument("--stride", type=int, default=8, help="patch-embed stride (8 = dense)")
    ap.add_argument("--dec_ch", type=int, default=48)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--backbone_lr_scale", type=float, default=0.1)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--fg_prob", type=float, default=0.5)
    ap.add_argument("--cls_weight", type=float, default=0.5)
    ap.add_argument("--cls_head", action="store_true", default=True)
    ap.add_argument("--no_cls_head", dest="cls_head", action="store_false")
    ap.add_argument("--freeze", action="store_true", default=True)
    ap.add_argument("--finetune", dest="freeze", action="store_false",
                    help="unfreeze the ENTIRE backbone (~330M params against 21 cases)")
    ap.add_argument("--unfreeze_last", type=int, default=0,
                    help="train only the last N ViT blocks (0 = fully frozen). Preferred "
                         "over --finetune at this sample size: it keeps the pretrained "
                         "low/mid features, retains activations for N blocks instead of "
                         "24, and leaves the frozen prefix shareable across the ensemble.")
    ap.add_argument("--overlap", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device

    print(f"loading cases @ {args.spacing} mm ...", flush=True)
    recs, all_cases = load_all(target_spacing=args.spacing)
    y = labels_of(recs)

    # keep only the requested modality streams, in the requested order
    keep = [MODALITIES.index(m) for m in args.modalities]
    for c in all_cases:
        c.images = np.ascontiguousarray(c.images[keep])
        c.modalities = tuple(args.modalities)

    print(f"{len(all_cases)} cases | {int(y.sum())} pos / {int((1 - y).sum())} neg | "
          f"modalities={args.modalities} | roi={args.roi} | stride={args.stride} | "
          f"freeze={args.freeze}\n", flush=True)

    backbone, _ = load_backbone(args.config, args.ckpt, device)

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    oof_seg_score = np.full(len(all_cases), np.nan)
    oof_cls_logit = np.full(len(all_cases), np.nan)
    per_case = []

    for fold, (tr, va) in enumerate(skf.split(np.zeros(len(y)), y)):
        print(f"=== fold {fold + 1}/{args.folds}  train={len(tr)} val={len(va)} ===", flush=True)
        net = train_fold(backbone, all_cases, tr, args, device, seed=args.seed + fold)

        for i in va:
            case = all_cases[i]
            prob, logit = predict_case(net, case, tuple(args.roi), device, args.overlap)
            oof_seg_score[i] = pool_score(prob, case.mask, smooth_sigma=1.0, top_k=50)
            if logit is not None:
                oof_cls_logit[i] = logit

            row = {"subject": case.subject, "label": int(case.label),
                   "seg_score": float(oof_seg_score[i]),
                   "cls_logit": None if logit is None else float(logit)}
            if case.seg is not None:
                pred_bin = (prob > 0.5) & case.mask
                row["dice"] = dice(pred_bin, case.seg)
                row.update({k: v for k, v in lesion_detection(pred_bin, case.seg).items()
                            if k != "lesion_sizes"})
            per_case.append(row)
            print(f"  {case.subject} label={case.label} seg_score={oof_seg_score[i]:.4f}"
                  + (f" dice={row['dice']:.3f} det={row['detected']}/{row['n_lesions']}"
                     if "dice" in row else ""), flush=True)

        # slim: the frozen backbone is identical across folds and shipped once
        torch.save({"state_dict": slim_state_dict(net.state_dict(), args.unfreeze_last),
                    "args": vars(args), "fold": fold, "slim": True},
                   out_dir / f"fold{fold}.pth")
        del net
        torch.cuda.empty_cache()

    # ---- pooled out-of-fold evaluation -------------------------------------- #
    report = {"args": vars(args), "per_case": per_case}
    print("\n=== pooled out-of-fold (all 21 cases) ===")
    for name, s in (("seg pooled score", oof_seg_score), ("cls head logit", oof_cls_logit)):
        if np.isnan(s).all():
            continue
        auc, lo, hi = auroc_ci(y, s)
        report[name] = {"auroc": auc, "ci": [lo, hi]}
        print(f"  {name:18} AUROC {auc:.3f}  [{lo:.3f}, {hi:.3f}]")

    seg_rows = [r for r in per_case if "dice" in r]
    if seg_rows:
        det = sum(r["detected"] for r in seg_rows)
        tot = sum(r["n_lesions"] for r in seg_rows)
        mdice = float(np.mean([r["dice"] for r in seg_rows]))
        report["lesion"] = {"mean_dice": mdice, "detected": det, "n_lesions": tot,
                            "sensitivity": det / tot if tot else None}
        print(f"  {'lesion detection':18} {det}/{tot} = {det / max(tot, 1):.3f}   "
              f"mean Dice {mdice:.3f}")

    with open(out_dir / "report.json", "w") as f:
        json.dump(report, f, indent=2)
    np.save(out_dir / "oof_seg_score.npy", oof_seg_score)
    np.save(out_dir / "oof_cls_logit.npy", oof_cls_logit)
    print(f"\nwrote {out_dir}/report.json")


if __name__ == "__main__":
    main()


# --------------------------------------------------------------------------- #
# nnU-Net-equivalent augmentation (ported 2026-08-21)
# --------------------------------------------------------------------------- #
# The old `augment` above is deliberately light, and that is the wrong trade for a
# 21-subject cohort whose test set spans two countries and more scanners than we
# have. Measured evidence that generalization -- not capacity -- is what binds:
# out-of-fold p_detect is 0.77 locally but ~0.44 on the leaderboard, and a probe
# that never reads the lesion scores 0.877 on our 21 cases (`probe_global.py`),
# so most local AUROC is gross-scan confound rather than lesion signal.
#
# Semantics follow `dinov3/eval/medical/seg/aug_nnunet.py` (nnU-Net v2.8), which is
# already validated on the segmentation harness. Three ports need care here:
#
#   units      nnU-Net expresses noise sigma in FOREGROUND-STD units. Our volumes are
#              percentile-normalised to [-1, 1] per case, so a literal 0.1 would be a
#              different physical magnitude on every case. Sigma is rescaled by the
#              ROI's own std, and brightness pivots on the ROI's own mean, which is
#              the same class of bug the segmentation port had to fix (noise 6-12x too
#              strong in HU).
#   anisotropy native slices are 5.2-7.2 mm against 0.44-0.9 mm in-plane. nnU-Net
#              switches to `do_dummy_2d_data_aug` for exactly this regime and rotates
#              IN-PLANE ONLY; rotating through-plane would interpolate across 6 mm
#              gaps and invent anatomy. So rotation is restricted to axes (0, 1).
#   borders    an affine applied to an already-cropped ROI border-replicates the
#              corners (22% of voxels at +-30 deg, measured in the seg port). We
#              instead ask the caller for an ENLARGED in-plane crop and centre-crop
#              after the affine, so every output voxel is real anatomy.
#
# `rot90` from the old chain is dropped: brain scans arrive in a canonical
# orientation, so a 90 deg rotation trains an invariance that never occurs at test
# time and spends capacity we cannot spare. Continuous +-30 deg replaces it.
AUG_ROT_DEG = 30.0
AUG_SCALE = (0.7, 1.4)
AUG_P_ROT, AUG_P_SCALE = 0.2, 0.2
AUG_P_NOISE, AUG_NOISE_SIGMA = 0.1, (0.0, 0.1)
AUG_P_BLUR, AUG_BLUR_SIGMA = 0.1, (0.5, 1.0)
AUG_P_BRIGHT, AUG_BRIGHT = 0.15, (0.75, 1.25)
AUG_P_CONTRAST, AUG_CONTRAST = 0.15, (0.75, 1.25)
AUG_P_LOWRES, AUG_LOWRES_ZOOM = 0.125, (0.5, 1.0)
AUG_P_GAMMA, AUG_P_GAMMA_INV, AUG_GAMMA = 0.3, 0.1, (0.7, 1.5)


def aug_margin_roi(roi, factor=1.6):
    """In-plane-enlarged ROI to extract so the affine never touches a border."""
    return (int(round(roi[0] * factor)), int(round(roi[1] * factor)), int(roi[2]))


def _bg_contrast(rng, lo, hi):
    """`BGContrast.sample_contrast`: equal mass below and above 1, not uniform."""
    if rng.random() < 0.5 and lo < 1:
        return float(rng.uniform(lo, 1))
    return float(rng.uniform(max(lo, 1.0), hi))


def _center_crop(a, out, axis0=0):
    sl = []
    for i, o in enumerate(out):
        n = a.shape[i + axis0]
        s = max(0, (n - o) // 2)
        sl.append(slice(s, s + o))
    return a[(slice(None),) * axis0 + tuple(sl)]


def augment_nnunet(img, seg, rng, out_roi, n_intensity=None):
    """(M, *big_roi), (*big_roi) -> (M, *out_roi), (*out_roi), nnU-Net semantics.

    `img` is expected to be the ENLARGED crop from `aug_margin_roi`; the return value
    is centre-cropped to `out_roi` after the geometric stage.

    `n_intensity` limits the INTENSITY stage to the first N channels. Geometry still
    applies to all of them: a physics-prior channel must stay in register with the
    anatomy, but gamma or brightness on a z-score map would be meaningless.
    """
    from scipy import ndimage as ndi

    # ---- geometry: in-plane rotation + scaling, then centre-crop ---------------- #
    ang = float(np.deg2rad(rng.uniform(-AUG_ROT_DEG, AUG_ROT_DEG))) \
        if rng.random() < AUG_P_ROT else 0.0
    sc = float(rng.uniform(*AUG_SCALE)) if rng.random() < AUG_P_SCALE else 1.0
    if ang != 0.0 or sc != 1.0:
        c, s = np.cos(ang), np.sin(ang)
        mat = np.array([[c * sc, -s * sc, 0], [s * sc, c * sc, 0], [0, 0, 1.0]])
        ctr = np.array(img.shape[1:], dtype=np.float64) / 2.0
        off = ctr - mat @ ctr
        img = np.stack([ndi.affine_transform(m, mat, offset=off, order=1, mode="nearest")
                        for m in img], 0)
        # label by one-hot argmax, as nnU-Net does (mode_seg='bilinear'), not nearest:
        # it keeps thin lesions from dropping out at small scales
        segf = ndi.affine_transform(seg.astype(np.float32), mat, offset=off,
                                    order=1, mode="constant", cval=0.0)
        seg = (segf >= 0.5).astype(np.float32)
    img = np.ascontiguousarray(_center_crop(img, out_roi, axis0=1))
    seg = np.ascontiguousarray(_center_crop(seg[None], out_roi, axis0=1)[0])

    # ---- mirroring (label-preserving: infarct PRESENCE is laterality-invariant) -- #
    for ax in range(3):
        if rng.random() < 0.5:
            img = np.flip(img, axis=ax + 1)
            seg = np.flip(seg, axis=ax)
    img = np.ascontiguousarray(img).astype(np.float32)
    seg = np.ascontiguousarray(seg).astype(np.float32)

    # ---- intensity: per-modality, in the ROI's own units ----------------------- #
    for m in range(img.shape[0] if n_intensity is None else int(n_intensity)):
        v = img[m]
        mu, sd = float(v.mean()), float(v.std()) + 1e-6
        if rng.random() < AUG_P_NOISE:
            v = v + rng.normal(0, float(rng.uniform(*AUG_NOISE_SIGMA)) * sd, v.shape)
        if rng.random() < AUG_P_BLUR:
            v = ndi.gaussian_filter(v, sigma=[float(rng.uniform(*AUG_BLUR_SIGMA))
                                              for _ in range(3)])
        if rng.random() < AUG_P_BRIGHT:
            v = (v - mu) * _bg_contrast(rng, *AUG_BRIGHT) + mu
        if rng.random() < AUG_P_CONTRAST:
            lo, hi = float(v.min()), float(v.max())
            v = np.clip((v - v.mean()) * _bg_contrast(rng, *AUG_CONTRAST) + v.mean(), lo, hi)
        if rng.random() < AUG_P_LOWRES:
            # THE augmentation with no analogue in the old chain: nearest-downsample by
            # one shared factor, trilinear back up. This is the scanner-resolution
            # nuisance our 3 protocol clusters (0.44-0.49 / 0.72 / 0.9 mm) only sample
            # three points of, and the test set certainly samples more.
            z = float(rng.uniform(*AUG_LOWRES_ZOOM))
            small = [max(1, int(round(n * z))) for n in v.shape]
            v = ndi.zoom(ndi.zoom(v, [s / n for s, n in zip(small, v.shape)], order=0),
                         [n / s for s, n in zip(small, v.shape)], order=1)
            v = _center_crop(v[None], img.shape[1:], axis0=1)[0] if v.shape != img.shape[1:] \
                else v
        for inv, p in ((True, AUG_P_GAMMA_INV), (False, AUG_P_GAMMA)):
            if rng.random() >= p:
                continue
            g = _bg_contrast(rng, *AUG_GAMMA)
            x = -v if inv else v
            mn, rg = float(x.min()), float(x.max()) - float(x.min()) + 1e-8
            keep_mu, keep_sd = float(x.mean()), float(x.std()) + 1e-8
            x = ((x - mn) / rg) ** g * rg + mn
            x = (x - x.mean()) / (x.std() + 1e-8) * keep_sd + keep_mu   # retain_stats
            v = -x if inv else x
        img[m] = v
    return np.clip(img, -1, 1).astype(np.float32), seg

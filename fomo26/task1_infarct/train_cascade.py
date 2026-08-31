"""Cross-validated training of the candidate-ROI cascade (see `cascade.py`).

Differences from `train.py`, all of them consequences of the cascade:

* Samples are proposal windows at 0.5 x 0.5 x 1.0 mm, not random crops at 1 mm, so
  the ViT's patch receptive field is 8 x 8 x 16 mm instead of 16 mm cubed.
* Negatives are HARD -- every one is a location that already looks like restricted
  diffusion to the mismatch detector -- rather than air and normal white matter.
* A case is scored by the MAX over its proposals, so per-proposal false positives
  are reported explicitly; they are the failure mode this design trades into.

Selection metric remains held-out lesion behaviour, not 21-case AUROC. The specific
number that has to move is `max_in_gt` on the five sub-350 mm^3 lesions, which is
0.000 for the 1 mm baseline.

Usage:
    PYTHONPATH=. ./env/bin/python -m fomo26.task1_infarct.train_cascade \\
        --out work_dir/fomo26_task1/cascade_v1
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from monai.losses import DiceLoss
from sklearn.model_selection import StratifiedKFold

from fomo26.common.backbone import load_backbone
from fomo26.common.metrics import auroc_ci, dice, lesion_detection
from fomo26.task1_infarct.cascade import (ROI, SPACING, PROPOSER, build_rois, extract,
                                           propose, proposer_kw)
from fomo26.task1_infarct.data import MODALITIES, load_all, labels_of
from fomo26.task1_infarct.model import MultiModalDenseLesionNet, pool_score, slim_state_dict
from fomo26.task1_infarct.synth import LesionBank, sample_synthetic
from fomo26.task1_infarct.train import (augment, augment_nnunet, aug_margin_roi,
                                        deep_supervision_loss)


def make_roi_index(cases, n_candidates, roi, max_gt_rois, seed=0, propose_kw=None):
    """Proposal + GT-seeded windows for every case. Deterministic given `seed`."""
    rng = np.random.default_rng(seed)
    index = []
    for i, c in enumerate(cases):
        rois = build_rois(c, i, n_candidates=n_candidates, roi=roi, rng=rng,
                          **(propose_kw or {}))
        gt = [r for r in rois if r["source"] == "gt"]
        prop = [r for r in rois if r["source"] == "proposal"]
        # sub-19 alone has 62 GT components; without a cap it would dominate every batch
        if len(gt) > max_gt_rois:
            keep = rng.choice(len(gt), max_gt_rois, replace=False)
            gt = [gt[j] for j in keep]
        index.extend(prop + gt)
    return index


def train_fold(backbone, cases, rois, train_idx, args, device, seed=0):
    net = MultiModalDenseLesionNet(
        backbone, n_modalities=len(args.modalities), dec_ch=args.dec_ch,
        stride=args.stride, freeze_backbone=args.freeze, cls_head=args.cls_head,
        n_unfrozen=args.unfreeze_last, train_patch_embed=args.train_patch_embed,
        n_prior=int(getattr(args, "prior", False)),
    ).to(device)

    dec, bb = net.trainable_parameters()
    groups = [{"params": dec, "lr": args.lr}]
    if bb:
        groups.append({"params": bb, "lr": args.lr * args.backbone_lr_scale})
    opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[g["lr"] for g in groups], total_steps=args.iters, pct_start=0.1)

    # batch_dice: pooling the Dice across the batch lets a large lesion (or a hard
    # negative) dominate the shared numerator/denominator, so a 200 mm^3 lesion paired
    # with anything else contributes almost no gradient. That is exactly our remaining
    # failure mode. Two independent signals say False here: the task-2 session measured
    # batch=True starving sub-600 mm^3 tumours, and nnU-Net's own planner chose
    # batch_dice=False for 3d_fullres on this very dataset (True only for 2d).
    dice_loss = DiceLoss(sigmoid=True, batch=args.batch_dice,
                         smooth_nr=1e-5, smooth_dr=1e-5)
    bce = torch.nn.BCEWithLogitsLoss()
    cls_bce = torch.nn.BCEWithLogitsLoss()

    train_set = set(train_idx)
    pool = [r for r in rois if r["case_idx"] in train_set]
    pos = [r for r in pool if r["positive"]]
    neg = [r for r in pool if not r["positive"]]
    print(f"    ROIs: {len(pos)} positive / {len(neg)} hard-negative", flush=True)
    if not pos:
        raise RuntimeError("no positive ROIs in this fold")

    # templates come from TRAINING cases only -- harvesting from the held-out fold
    # would leak the exact lesion we are about to be evaluated on
    bank = LesionBank(cases, train_idx, args.modalities) if args.synth_prob > 0 else None
    if bank is not None:
        print(f"    lesion bank: {len(bank)} templates (train folds only), "
              f"synth_prob={args.synth_prob}", flush=True)

    rng = np.random.default_rng(seed)
    roi = tuple(args.roi)
    # nnU-Net rotates/scales a LARGER crop and centre-crops after, so no output voxel
    # is a replicated border (the naive order smears 22% of them at +-30 deg)
    use_nnunet_aug = getattr(args, "aug", "light") == "nnunet"
    ex_roi = aug_margin_roi(roi) if use_nnunet_aug else roi
    n_img = len(args.modalities)
    net.train()
    t0 = time.time()
    running = []
    for it in range(args.iters):
        imgs, segs, labs = [], [], []
        for _ in range(args.batch_size):
            want_pos = rng.random() < args.pos_frac
            if want_pos and bank is not None and rng.random() < args.synth_prob:
                # unlimited positives at exactly the 30-400 mm^3 sizes we fail on,
                # drawn from any training case including the negatives
                img, seg = sample_synthetic(cases, list(train_idx), bank, rng,
                                            roi=ex_roi, zoom=args.zoom)
            else:
                src = pos if want_pos else neg
                r = src[rng.integers(len(src))]
                img, seg = extract(cases[r["case_idx"]], r["center"], ex_roi, args.zoom)
            if use_nnunet_aug:
                img, seg = augment_nnunet(img, seg, rng, roi, n_intensity=n_img)
            else:
                img, seg = augment(img, seg, rng)
            imgs.append(img)
            segs.append(seg)
            labs.append(float(seg.sum() > 0))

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

        running.append(float(loss.item()))
        if (it + 1) % args.log_every == 0:
            # running mean, not the instantaneous value: with batch 2 the raw loss mostly
            # reports whether the batch happened to contain a lesion, not convergence
            print(f"    it {it + 1}/{args.iters}  loss(mean-{args.log_every}) "
                  f"{np.mean(running[-args.log_every:]):.4f}  "
                  f"({(time.time() - t0) / (it + 1):.2f}s/it)", flush=True)
    return net


@torch.no_grad()
def predict_case(net, case, args, device):
    """Run every proposal; return (case score, stitched probability map, per-ROI scores)."""
    net.eval()
    roi = tuple(args.roi)
    coords, _ = propose(case, args.n_candidates, **proposer_kw(vars(args)))
    full = np.zeros(case.shape, dtype=np.float32)
    roi_scores = []

    for c in coords:
        img, _ = extract(case, c, roi, args.zoom)
        x = torch.from_numpy(img)[None].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(x)
        seg = out["seg"]
        seg = seg[0] if isinstance(seg, list) else seg
        p = torch.sigmoid(seg.float())[0, 0].cpu().numpy()
        roi_scores.append(pool_score(p, None, smooth_sigma=1.0, top_k=args.top_k))

        # paste back into the full volume (max-combine where windows overlap)
        src, dst = [], []
        for ax in range(3):
            lo = int(c[ax]) - roi[ax] // 2
            s0, s1 = max(0, lo), min(case.shape[ax], lo + roi[ax])
            dst.append(slice(s0, s1))
            src.append(slice(s0 - lo, s0 - lo + (s1 - s0)))
        full[tuple(dst)] = np.maximum(full[tuple(dst)], p[tuple(src)])

    full = np.where(case.mask, full, 0.0)
    return (max(roi_scores) if roi_scores else 0.0), full, roi_scores


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default="work_dir/fomo300k/teacher_213799.pth")
    ap.add_argument("--config", default="work_dir/fomo300k/config.yaml")
    ap.add_argument("--out", default="work_dir/fomo26_task1/cascade_v1")
    ap.add_argument("--modalities", nargs="+", default=["dwi", "adc", "flair"])
    ap.add_argument("--spacing", type=float, nargs=3, default=list(SPACING))
    ap.add_argument("--roi", type=int, nargs=3, default=list(ROI))
    ap.add_argument("--n_candidates", type=int, default=20)
    ap.add_argument("--max_gt_rois", type=int, default=8)
    ap.add_argument("--pos_frac", type=float, default=0.5)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--dec_ch", type=int, default=48)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--backbone_lr_scale", type=float, default=0.1)
    ap.add_argument("--aug", default="light", choices=["light", "nnunet"],
                    help="'nnunet' adds continuous in-plane rotation, SCALING, blur, "
                         "contrast and low-resolution simulation, and drops rot90 "
                         "(see train.augment_nnunet). The old chain has no scale and no "
                         "resolution augmentation at all, which is the nuisance our 3 "
                         "protocol clusters barely sample and the test set will not.")
    ap.add_argument("--prior", action="store_true",
                    help="feed the z(DWI)-z(ADC) mismatch map as an extra INPUT channel "
                         "via the model's n_prior conv stem. The backbone is in_chans=1, "
                         "so every modality is encoded in a SEPARATE forward pass and "
                         "DWI/ADC never interact until the decoder -- yet the joint "
                         "DWI-up/ADC-down relation IS the definition of the lesion, and "
                         "a 0-parameter rule computing it scores 0.846 alone. This hands "
                         "the network that contrast instead of making it relearn it from "
                         "13 positives.")
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--cls_weight", type=float, default=0.5)
    ap.add_argument("--cls_head", action="store_true", default=True)
    ap.add_argument("--no_cls_head", dest="cls_head", action="store_false")
    ap.add_argument("--freeze", action="store_true", default=True)
    ap.add_argument("--finetune", dest="freeze", action="store_false")
    ap.add_argument("--unfreeze_last", type=int, default=0)
    ap.add_argument("--batch_dice", action="store_true", default=True,
                    help="pool Dice across the batch (MONAI batch=True)")
    ap.add_argument("--no_batch_dice", dest="batch_dice", action="store_false",
                    help="per-sample Dice: small lesions keep their own gradient")
    ap.add_argument("--synth_prob", type=float, default=0.0,
                    help="fraction of POSITIVE draws replaced by a synthetic lesion "
                         "pasted into a random training ROI (see synth.py)")
    ap.add_argument("--zoom", type=int, default=1,
                    help="in-plane upsample factor applied to each ROI after cropping; "
                         "halves the patch receptive field in mm per doubling")
    ap.add_argument("--train_patch_embed", action="store_true",
                    help="also train the 16^3 patch-embed conv (only takes effect at "
                         "--unfreeze_last 24). It is the only layer that sees raw voxels, "
                         "so it is the one most affected by the 1mm->0.5mm resolution change.")
    # proposer geometry. Measured in work_dir/fomo26_task1/logs/prop_sweep2.log over
    # the real mismatch_map: w_flair=0.6 takes recall@50 from 12/13 to 13/13 (it is the
    # PROPOSER's recall, not the classifier, that caps the cascade), and at
    # erode=8/smooth=1 the only cost is 1 rank on each of sub-01 and sub-10.
    ap.add_argument("--prop_erode_mm", type=float, default=PROPOSER["erode_mm"])
    ap.add_argument("--prop_smooth_mm", type=float, default=PROPOSER["smooth_mm"])
    ap.add_argument("--prop_w_flair", type=float, default=PROPOSER["w_flair"])
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device

    print(f"loading cases @ {tuple(args.spacing)} mm ...", flush=True)
    recs, cases = load_all(target_spacing=tuple(args.spacing))
    y = labels_of(recs)
    keep = [MODALITIES.index(m) for m in args.modalities]
    for c in cases:
        c.images = np.ascontiguousarray(c.images[keep])
        c.modalities = tuple(args.modalities)
    if args.prior:
        from fomo26.task1_infarct.physics import mismatch_map
        for c in cases:
            sc, mk = mismatch_map(c, **proposer_kw(vars(args)))
            # squashed to [-1, 1] like the image channels so the conv stem sees a
            # comparable scale; the raw map is unbounded and heavy-tailed.
            # NOTE: appended AFTER modality selection -- doing it before means
            # `images[keep]` silently drops it again.
            pr = np.tanh(np.where(mk, np.nan_to_num(sc), 0.0) / 3.0).astype(np.float32)
            c.images = np.concatenate([c.images, pr[None]], 0)
        print(f"prior: z(DWI)-z(ADC) appended as channel "
              f"{cases[0].images.shape[0] - 1}", flush=True)

    eff_sp = (args.spacing[0] / args.zoom, args.spacing[1] / args.zoom, args.spacing[2])
    # read the REAL patch size from the run config -- it is 16 for the fomo300k ViT-L but
    # 8 for the alldata_v2 ViT-B, and hardcoding 16 misreports the receptive field by 2x
    try:
        from omegaconf import OmegaConf
        _patch = int(OmegaConf.load(args.config).student.patch_size)
    except Exception:
        _patch = 16
    roi_mm = tuple(r * s for r, s in zip(args.roi, args.spacing))
    print(f"{len(cases)} cases | {int(y.sum())} pos / {int((1 - y).sum())} neg | "
          f"roi {tuple(args.roi)} vox = {roi_mm} mm | "
          f"patch{_patch} RF {tuple(round(_patch * s, 1) for s in eff_sp)} mm (zoom {args.zoom}x) | "
          f"{args.n_candidates} proposals/case\n", flush=True)

    print("building proposal index ...", flush=True)
    rois = make_roi_index(cases, args.n_candidates, tuple(args.roi), args.max_gt_rois,
                          seed=args.seed, propose_kw=proposer_kw(vars(args)))
    npos = sum(r["positive"] for r in rois)
    print(f"  {len(rois)} ROIs total, {npos} positive\n", flush=True)

    backbone, _ = load_backbone(args.config, args.ckpt, device)
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    oof = np.full(len(cases), np.nan)
    per_case = []

    for fold, (tr, va) in enumerate(skf.split(np.zeros(len(y)), y)):
        print(f"=== fold {fold + 1}/{args.folds}  train={len(tr)} val={len(va)} ===", flush=True)
        net = train_fold(backbone, cases, rois, tr, args, device, seed=args.seed + fold)

        for i in va:
            case = cases[i]
            score, prob, roi_scores = predict_case(net, case, args, device)
            oof[i] = score
            row = {"subject": case.subject, "label": int(case.label), "score": score,
                   "n_proposals": len(roi_scores),
                   "roi_scores_sorted": sorted(roi_scores, reverse=True)[:5]}
            if case.seg is not None and case.seg.sum() > 0:
                gt = case.seg > 0
                row["max_in_gt"] = float(prob[gt].max())      # <-- must move off 0.000
                row["global_max"] = float(prob.max())
                pred = (prob > 0.5) & case.mask
                row["dice"] = dice(pred, gt)
                d = lesion_detection(pred, gt)
                row.update({k: d[k] for k in ("detected", "n_lesions")})
            per_case.append(row)
            extra = (f" max_in_gt={row['max_in_gt']:.3f} dice={row['dice']:.3f} "
                     f"det={row['detected']}/{row['n_lesions']}") if "dice" in row else ""
            print(f"  {case.subject} label={case.label} score={score:.4f}{extra}", flush=True)

        torch.save({"state_dict": slim_state_dict(net.state_dict(), args.unfreeze_last,
                                                  train_patch_embed=args.train_patch_embed),
                    "args": vars(args), "fold": fold, "slim": True},
                   out_dir / f"fold{fold}.pth")
        del net
        torch.cuda.empty_cache()

    report = {"args": vars(args), "per_case": per_case}
    print("\n=== pooled out-of-fold (all 21 cases) ===")
    auc, lo, hi = auroc_ci(y, oof)
    report["auroc"] = {"auroc": auc, "ci": [lo, hi]}
    print(f"  case score (max over proposals)   AUROC {auc:.3f}  [{lo:.3f}, {hi:.3f}]")

    seg_rows = [r for r in per_case if "dice" in r]
    if seg_rows:
        det = sum(r["detected"] for r in seg_rows)
        tot = sum(r["n_lesions"] for r in seg_rows)
        anyd = sum(1 for r in seg_rows if r["detected"] > 0)
        resp = sum(1 for r in seg_rows if r["max_in_gt"] > 0.5)
        report["lesion"] = {
            "mean_dice": float(np.mean([r["dice"] for r in seg_rows])),
            "cases_with_detection": anyd, "n_positive": len(seg_rows),
            "cases_with_response_in_gt": resp,
            "detected": det, "n_lesions": tot,
            "mean_max_in_gt": float(np.mean([r["max_in_gt"] for r in seg_rows])),
        }
        print(f"  cases with a lesion detected      {anyd}/{len(seg_rows)}")
        print(f"  cases with p>0.5 inside the GT    {resp}/{len(seg_rows)}")
        print(f"  mean max_in_gt                    {report['lesion']['mean_max_in_gt']:.3f}"
              f"   (1 mm baseline: 0.000 on all 5 small lesions)")
        print(f"  component detection               {det}/{tot}"
              f"   mean Dice {report['lesion']['mean_dice']:.3f}")

    with open(out_dir / "report.json", "w") as f:
        json.dump(report, f, indent=2)
    np.save(out_dir / "oof_score.npy", oof)
    print(f"\nwrote {out_dir}/report.json")


if __name__ == "__main__":
    main()

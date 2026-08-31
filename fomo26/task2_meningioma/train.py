"""Cross-validated fine-tuning of the dense head for Task 2 (meningioma segmentation).

Protocol notes, because 23 cases makes the usual defaults misleading:

* Folds are stratified on tumour VOLUME tertile, not on a class label -- there is
  no label, every case is positive. Volume is the axis the India -> Denmark
  domain shift actually moves, and with 23 cases an unstratified split can easily
  put every large tumour in one fold.
* Out-of-fold probability maps are written to disk. They are the input to
  `evaluate.py`, which chooses the threshold and post-processing. Nothing about
  the decision rule is fixed here.
* Validation Dice/NSD are computed on the NATIVE grid after `invert_to_native`,
  because that is what the challenge scores. Model-space Dice flatters small
  tumours and would pick the wrong checkpoint.
* Crops are foreground-oversampled. A median tumour is 1,226 mm^3 inside a ~6 M
  mm^3 head crop, so uniform 96^3 crops would contain tumour in well under 1% of
  draws.

Two augmentations exist specifically for the measured domain shift:

* random ZOOM (0.7-1.6). The finetuning cohort is symptomatic and Indian (mean
  age 48); validation and test are Danish and older (65-67), where meningiomas
  are more often small and incidental. 23 cases cannot cover that size range, so
  scale is synthesized.
* MODALITY DROPOUT on the non-FLAIR streams. sub-20's `t2s` covers 9 of 21 slices
  and misses two thirds of the lesion; a model that has come to depend on the
  susceptibility channel would fail silently on such a case. FLAIR is never
  dropped -- it is the sequence the organizers annotated on.

Neither augmentation touches the prior channel's *values*: it is a geometry map
in millimetres, so intensity noise and gamma would corrupt its meaning. It is
flipped, rotated and zoomed with the images, and left alone otherwise.

Usage:
    PYTHONPATH=. ./env/bin/python -m fomo26.task2_meningioma.train \\
        --ckpt work_dir/fomo300k/teacher_213799.pth \\
        --config work_dir/fomo300k/config.yaml \\
        --out work_dir/fomo26_task2/methods_v1
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from monai.losses import DiceLoss, TverskyLoss
from scipy import ndimage
from sklearn.model_selection import StratifiedKFold

from fomo26.common.backbone import load_backbone
from fomo26.common.io import invert_to_native, resize_to
from fomo26.common.metrics import dice, lesion_detection, nsd_family
from fomo26.task1_infarct.inference import EnsemblePredictor
from fomo26.task1_infarct.train import _crop, _rand_center, deep_supervision_loss
from fomo26.task2_meningioma.data import (MODALITIES, load_all, tumour_volumes,
                                          volume_strata)
from fomo26.task2_meningioma.model import build_inputs, build_net, load_slim, slim_state_dict


# --------------------------------------------------------------------------- #
# sampling + augmentation
# --------------------------------------------------------------------------- #
def _centre_crop(a, box):
    """Centre-crop the trailing 3 axes of `a` to `box`."""
    sl = []
    for n, b in zip(a.shape[-3:], box):
        lo = max(0, (n - b) // 2)
        sl.append(slice(lo, lo + b))
    return a[(Ellipsis, *sl)]


def sample_patch(images, seg, roi, rng, fg_prob=0.5, fg_index=None, zoom=(1.0, 1.0),
                 rot_prob=0.0):
    """One (image, label) crop, optionally at a random scale.

    Zoom is implemented as "crop a differently-sized box, then resize to `roi`",
    which is how nnU-Net does it: it changes the apparent size of the tumour
    without changing the network's input shape.
    """
    shape = images.shape[1:]
    z = float(rng.uniform(*zoom)) if zoom[0] != zoom[1] else 1.0
    box = tuple(max(8, int(round(r * z))) for r in roi)
    # rotate the OVERSIZED box (1.3x) and centre-crop afterwards, so the corners hold
    # real neighbouring anatomy instead of the padding an in-place rotation leaves
    do_rot = rot_prob > 0 and rng.random() < rot_prob
    grab = tuple(int(round(b * 1.3)) for b in box) if do_rot else box

    center = None
    if fg_index is not None and len(fg_index[0]) and rng.random() < fg_prob:
        j = rng.integers(len(fg_index[0]))
        center = [int(fg_index[ax][j]) for ax in range(3)]
        center = [int(np.clip(c + rng.integers(-b // 4, b // 4 + 1), 0, s - 1))
                  for c, b, s in zip(center, box, shape)]
    if center is None:
        center = _rand_center(shape, box, rng)

    img = _crop(images, center, grab)
    lab = np.zeros(grab, dtype=np.float32) if seg is None else _crop(seg.astype(np.float32),
                                                                     center, grab)
    if do_rot:
        img, lab = _rotate3d(img, lab, rng)
        img, lab = _centre_crop(img, box), _centre_crop(lab, box)
    if box != tuple(roi):
        img = np.stack([resize_to(c, roi, "trilinear") for c in img], 0)
        lab = (resize_to(lab, roi, "trilinear") > 0.5).astype(np.float32)
    return np.ascontiguousarray(img), np.ascontiguousarray(lab)


def _sim_low_res(im, rng, zoom=(0.5, 1.0)):
    """nnU-Net's SimulateLowResolution: nearest-downsample, then trilinear back up.

    The single most on-target augmentation for this challenge's shift. Our two
    acquisition protocols differ by 2x in plane (swi 0.43-0.45 mm vs t2s ~0.9 mm),
    and the Danish scanners are a third unknown. `aug_nnunet.py` calls this "the one
    nnU-Net augmentation with no analogue at all in the old chain" -- and our chain
    still has none.
    """
    f = float(rng.uniform(*zoom))
    small = tuple(max(4, int(round(s * f))) for s in im.shape[1:])
    out = np.stack([resize_to(resize_to(c, small, "nearest"), im.shape[1:], "trilinear")
                    for c in im], 0)
    return out.astype(np.float32)


def _blur(im, rng, sigma=(0.5, 1.0)):
    """Per-axis Gaussian blur -- different reconstruction kernels and SNR across sites."""
    from scipy import ndimage as ndi
    s = [float(rng.uniform(*sigma)) for _ in range(3)]
    return np.stack([ndi.gaussian_filter(c, sigma=s) for c in im], 0).astype(np.float32)


def _rotate3d(img, seg, rng, max_deg=30.0):
    """Continuous rotation about a random axis; our chain only did 90 degree steps.

    Applied to the OVERSIZED box sampled by `sample_patch` before the centre crop, so
    the corners are filled with real neighbouring anatomy rather than border padding.
    """
    from scipy import ndimage as ndi
    ax = [(0, 1), (0, 2), (1, 2)][int(rng.integers(3))]
    a = float(rng.uniform(-max_deg, max_deg))
    kw = dict(axes=ax, reshape=False, order=1, mode="constant", cval=-1.0)
    img = np.stack([ndi.rotate(c, a, **kw) for c in img], 0)
    sg = ndi.rotate(seg, a, **{**kw, "cval": 0.0})
    return img.astype(np.float32), (sg > 0.5).astype(np.float32)


def _mr_artifact(im, rng):
    """torchio MR artefacts: motion / ghosting / spike, one at a time.

    Motion is the directionally-motivated one -- the Danish cohort is ~17 years older
    than ours, and older patients move more, so motion artefact is a shift we can
    expect rather than merely imagine.
    """
    import torchio as tio
    which = int(rng.integers(3))
    t = [tio.RandomMotion(degrees=5, translation=5, num_transforms=1),
         tio.RandomGhosting(num_ghosts=(2, 4), intensity=(0.2, 0.6)),
         tio.RandomSpike(num_spikes=1, intensity=(0.2, 0.6))][which]
    x = torch.from_numpy(im)[None] if im.ndim == 3 else torch.from_numpy(im)
    try:
        out = t(x.float()).numpy()
    except Exception:
        return im
    return np.clip(out, -1, 1).astype(np.float32)


def _bias_field(im, rng, grid=4, strength=0.25):
    """Multiply by a smooth random field, applied on the [0, 1] mapping of [-1, 1]."""
    ctrl = rng.normal(0.0, strength, size=(1, 1, grid, grid, grid)).astype(np.float32)
    field = F.interpolate(torch.from_numpy(ctrl), size=im.shape[1:],
                          mode="trilinear", align_corners=False)[0, 0].numpy()
    field = np.exp(field)
    x = np.clip((im + 1) / 2, 0, 1) * field
    return (np.clip(x, 0, 1) * 2 - 1).astype(np.float32)


def augment(img, seg, rng, n_image_ch, flair_index, drop_prob=0.15, protocol=0.0):
    """Geometric augmentation on every channel; intensity augmentation on images only.

    `img` is (M + P, X, Y, Z) with the prior channels last. Flips are safe --
    meningiomas occur on either side and at either pole -- and 90 degree rotations
    are restricted to the in-plane 0-1 axes, since axis 2 is the 5-7.5 mm slice
    direction and is not interchangeable with the others.
    """
    for ax in range(3):
        if rng.random() < 0.5:
            img = np.flip(img, axis=ax + 1)
            seg = np.flip(seg, axis=ax)
    if rng.random() < 0.5:
        k = int(rng.integers(1, 4))
        img = np.rot90(img, k, axes=(1, 2))
        seg = np.rot90(seg, k, axes=(0, 1))

    img = np.ascontiguousarray(img).astype(np.float32)
    seg = np.ascontiguousarray(seg).astype(np.float32)

    im = img[:n_image_ch]                          # intensity aug: images only
    # --- protocol / scanner-shift ops, all gated on `protocol` so the baseline recipe
    # is bit-identical when it is 0. These target the measured shift (resolution,
    # reconstruction kernel, motion) rather than generic intensity jitter.
    if protocol > 0:
        if rng.random() < protocol:
            im = _sim_low_res(im, rng)
        if rng.random() < protocol * 0.6:
            im = _blur(im, rng)
        if rng.random() < protocol * 0.5:
            im = _mr_artifact(im, rng)
    if rng.random() < 0.3:
        im = im + rng.normal(0, rng.uniform(0.01, 0.05), im.shape).astype(np.float32)
    if rng.random() < 0.3:
        # smooth multiplicative bias field. MRI's dominant nuisance variation and
        # the one most likely to differ between the Indian finetuning scanners and
        # the Danish test scanners; a 4^3 control grid upsampled to the patch is
        # the cheap version of what N4 would remove.
        im = _bias_field(im, rng)
    if rng.random() < 0.3:
        for m in range(n_image_ch):
            g = float(rng.uniform(0.7, 1.4))
            im[m] = np.clip((im[m] + 1) / 2, 0, 1) ** g * 2 - 1
    if rng.random() < 0.2:
        im = im * float(rng.uniform(0.9, 1.1)) + float(rng.uniform(-0.1, 0.1))

    # modality dropout: never FLAIR. -1 is the value air maps to after percentile
    # normalization, so a dropped channel reads as "no signal here", which is
    # exactly what a missing slice looks like.
    if drop_prob > 0 and n_image_ch > 1:
        for m in range(n_image_ch):
            if m != flair_index and rng.random() < drop_prob:
                im[m] = -1.0

    img[:n_image_ch] = np.clip(im, -1, 1)
    return img, seg


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
def make_loss(args):
    """Dice(+BCE) by default; Tversky when recall needs buying.

    `batch=False` -- PER-SAMPLE Dice, and this is not a detail. With `batch=True`
    (MONAI's and nnU-Net's usual setting) the intersection and union are pooled
    across the batch before the ratio is taken, so one patch's contribution is
    weighted by its tumour volume. Task 2's tumours span 76 to 111,537 mm^3, three
    orders of magnitude, so a 300 mm^3 meningioma sharing a batch with a 17,000
    mm^3 one contributes ~2% of the gradient.

    That is not hypothetical: measured on a first 800-iteration run, the model
    reached Dice 0.69-0.83 on large tumours it had TRAINED on while scoring
    exactly 0.000 on every training tumour under 600 mm^3 -- it had not even
    memorized them. nnU-Net gets away with `batch=True` because it trains 1000
    epochs on hundreds of cases; here there are 23 cases and one pass through the
    size range, so every patch has to count equally.

    Tversky with beta > alpha then penalizes false negatives harder than false
    positives, which is the right trade when mean per-case Dice factorises as
    (hit rate) x (Dice given a hit): a miss costs a whole case, over-segmentation
    costs a fraction of one.
    """
    kw = dict(sigmoid=True, batch=args.dice_batch, smooth_nr=1e-5, smooth_dr=1e-5)
    if args.loss == "tversky":
        seg_loss = TverskyLoss(alpha=args.tversky_alpha, beta=1.0 - args.tversky_alpha, **kw)
    else:
        seg_loss = DiceLoss(**kw)
    return seg_loss, torch.nn.BCEWithLogitsLoss()


def train_fold(backbone, inputs, segs, train_idx, args, device, seed=0, fold=0):
    net = build_net(backbone, args, device)
    if getattr(args, "init_from", None):
        # Warm-start from an already-trained fold. `stride` is NOT a parameter -- it only
        # sets how densely the (fixed, 16^3) patch-embed conv is applied, so a stride-8
        # checkpoint loads unchanged into a stride-4 net and only the token grid differs.
        # That makes "retrain at a finer stride" an ADAPTATION of a converged model rather
        # than a fresh run, which is the difference between ~9 h and ~37 h per fold.
        ck = torch.load(Path(args.init_from) / f"fold{fold}.pth",
                        map_location="cpu", weights_only=False)
        load_slim(net, ck["state_dict"])
        net = net.to(device)
        print(f"    warm-started from {args.init_from}/fold{fold}.pth", flush=True)
    dec, bb = net.trainable_parameters()
    groups = [{"params": dec, "lr": args.lr}]
    if bb:
        groups.append({"params": bb, "lr": args.lr * args.backbone_lr_scale})
    opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[g["lr"] for g in groups], total_steps=args.iters, pct_start=0.1)

    seg_loss, bce = make_loss(args)
    fg_index = {i: np.nonzero(segs[i]) for i in train_idx}
    rng = np.random.default_rng(seed)
    roi = tuple(args.roi)
    n_img = len(args.modalities)
    flair_i = list(args.modalities).index("flair")

    net.train()
    t0 = time.time()
    for it in range(args.iters):
        imgs, labs = [], []
        for _ in range(args.batch_size):
            i = int(rng.choice(train_idx))
            img, lab = sample_patch(inputs[i], segs[i], roi, rng, args.fg_prob,
                                    fg_index[i], zoom=(args.zoom_min, args.zoom_max),
                                    rot_prob=args.aug_protocol)
            img, lab = augment(img, lab, rng, n_img, flair_i, args.modality_dropout,
                               protocol=args.aug_protocol)
            imgs.append(img)
            labs.append(lab)

        x = torch.from_numpy(np.stack(imgs)).to(device, non_blocking=True)
        y = torch.from_numpy(np.stack(labs)).unsqueeze(1).to(device, non_blocking=True)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(x)
        loss = deep_supervision_loss(out["seg"], y, seg_loss, bce)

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
def predict_case(net, backbone, inputs, mask, roi, device, overlap=0.5, dtype=torch.bfloat16):
    """Full-volume probability map through the SAME code path the container uses."""
    pred = EnsemblePredictor(backbone, [net], roi=roi, overlap=overlap,
                             device=device, dtype=dtype)
    prob, _ = pred.predict(inputs, mask)
    return prob


def score_native(prob, tf, gt_native, threshold=0.5):
    """Invert to the native grid and score there. -> (metrics dict, binary mask)."""
    native = invert_to_native(prob.astype(np.float32), tf, "trilinear")
    binary = native > threshold
    row = {"dice": dice(binary, gt_native)}
    row.update(nsd_family(binary, gt_native, tf.native_spacing))
    det = lesion_detection(binary, gt_native)
    row.update({k: v for k, v in det.items() if k != "lesion_sizes"})
    return row, binary


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default="work_dir/fomo300k/teacher_213799.pth")
    ap.add_argument("--config", default="work_dir/fomo300k/config.yaml")
    ap.add_argument("--out", default="work_dir/fomo26_task2/methods_v1")
    ap.add_argument("--modalities", nargs="+", default=list(MODALITIES), choices=list(MODALITIES))
    ap.add_argument("--spacing", type=float, nargs="+", default=[1.0],
                    help="scalar (isotropic) or three per-axis values in the pretraining "
                         "frame (in-plane, in-plane, slice). Anisotropic targets are the "
                         "useful ones: native in-plane is 0.43-0.9 mm while slices are "
                         "5.2-7.5 mm, so refining in-plane recovers real detail while "
                         "refining through-plane only interpolates.")
    ap.add_argument("--roi", type=int, nargs=3, default=[96, 96, 96])
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--init_from", default=None,
                    help="run dir holding fold{k}.pth to warm-start each fold from. Weights "
                         "are stride-agnostic, so this is how a stride-4 model is obtained "
                         "by adapting the stride-8 one instead of retraining it.")
    ap.add_argument("--dec_ch", type=int, default=48)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--backbone_lr_scale", type=float, default=0.1)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--fg_prob", type=float, default=0.5)
    ap.add_argument("--zoom_min", type=float, default=0.7)
    ap.add_argument("--zoom_max", type=float, default=1.6)
    ap.add_argument("--modality_dropout", type=float, default=0.15)
    ap.add_argument("--aug_protocol", type=float, default=0.0,
                    help="Probability scale for the SCANNER-SHIFT augmentations: "
                         "SimulateLowResolution, Gaussian blur, torchio motion/ghosting/"
                         "spike, and continuous +-30 deg rotation. 0 disables them and "
                         "reproduces the baseline recipe exactly. These target the "
                         "measured protocol gap (swi 0.43 mm vs t2s 0.9 mm in-plane) "
                         "rather than generic intensity jitter.")
    ap.add_argument("--loss", choices=["dice", "tversky"], default="dice")
    ap.add_argument("--tversky_alpha", type=float, default=0.3,
                    help="FP weight; beta = 1 - alpha weights FN. alpha<0.5 favours recall.")
    ap.add_argument("--dice_batch", action="store_true", default=False,
                    help="pool Dice across the batch. Do NOT enable: tumour volume then "
                         "weights the gradient and sub-600mm3 tumours are never learned.")
    ap.add_argument("--scratch", action="store_true", default=False,
                    help="RANDOMLY RE-INITIALIZE the backbone after loading it. This is "
                         "the pretraining control: identical architecture, data pipeline, "
                         "augmentation, loss, folds and decision rule -- the ONLY "
                         "difference is whether the encoder starts from the FOMO300K SSL "
                         "teacher or from noise. Without it, nothing we have measured "
                         "attributes the score to pretraining rather than to the rest of "
                         "the recipe. `init_weights()` also regenerates the RoPE periods, "
                         "so this does not hit the all-zeros-periods failure mode.")
    ap.add_argument("--use_prior", action="store_true", default=True)
    ap.add_argument("--no_prior", dest="use_prior", action="store_false")
    ap.add_argument("--freeze", action="store_true", default=True)
    ap.add_argument("--unfreeze_last", type=int, default=0)
    ap.add_argument("--overlap", type=float, default=0.5)
    ap.add_argument("--threshold", type=float, default=0.5, help="reporting only; the "
                    "submission threshold is chosen by evaluate.py")
    ap.add_argument("--limit_folds", type=int, default=0,
                    help="stop after N folds (smoke test; leaves report.json partial)")
    ap.add_argument("--domain_split", choices=["susc"], default=None,
                    help="Replace K-fold CV with a held-out PROTOCOL split: train on the "
                         "15 t2s cases, test on the 8 swi cases. These are genuinely "
                         "different acquisitions -- swi is 0.43-0.45 mm in-plane on a "
                         "352-512 matrix, t2s is mostly 0.9 mm on 208-256 -- and the swi "
                         "tumours are 3.3x SMALLER (median 770 vs 2524 mm^3), i.e. the "
                         "same direction as the India->Denmark shift we actually face. "
                         "It is the only local measurement of out-of-domain transfer we "
                         "have; in-domain CV demonstrably is not one (0.611 CV -> 0.248 "
                         "leaderboard). Caveats: 8 test cases is noisy, and the "
                         "susceptibility CHANNEL differs between the groups, so part of "
                         "any gap is modality rather than protocol.")
    ap.add_argument("--only_folds", type=int, nargs="+", default=None,
                    help="run only these fold indices. Lets one CV be sharded across "
                         "GPUs writing into a SHARED --out: fold files and oof_maps do "
                         "not collide, and evaluate.py works off the merged maps. The "
                         "pooled summary is skipped when sharding (it would be partial).")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train_seed_offset", type=int, default=0,
                    help="shift the TRAINING seed without touching the CV split. --seed "
                         "feeds StratifiedKFold as well, so re-rolling a single fold with "
                         "a new --seed would silently re-partition the cohort and make the "
                         "re-run incomparable to the others.")
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    out_dir = Path(args.out)
    (out_dir / "oof_maps").mkdir(parents=True, exist_ok=True)
    device = args.device

    # a 1-element list means isotropic; `as_spacing` broadcasts it
    args.spacing = args.spacing[0] if len(args.spacing) == 1 else tuple(args.spacing)
    print(f"loading cases @ {args.spacing} mm ...", flush=True)
    recs, cases, tfs = load_all(target_spacing=args.spacing)

    keep = [MODALITIES.index(m) for m in args.modalities]
    inputs, segs, priors_ok = [], [], []
    for c in cases:
        c.images = np.ascontiguousarray(c.images[keep])
        c.modalities = tuple(args.modalities)
        x, info = build_inputs(c, use_prior=args.use_prior)
        inputs.append(x)
        segs.append(c.seg)
        priors_ok.append(True if info is None else bool(info["plausible"]))

    vols = tumour_volumes(cases, tfs)
    strata = volume_strata(vols)
    n_bad = len(priors_ok) - int(np.sum(priors_ok))
    print(f"{len(cases)} cases | modalities={args.modalities} | prior={args.use_prior}"
          f"{f' ({n_bad} implausible brain masks)' if n_bad else ''} | "
          f"roi={args.roi} | stride={args.stride} | channels={inputs[0].shape[0]}\n", flush=True)

    backbone, dtype = load_backbone(args.config, args.ckpt, device)
    if args.scratch:
        from fomo26.common.backbone import assert_input_sensitive
        w = backbone.blocks[0].attn.qkv.weight
        before = float(w.detach().abs().mean())
        backbone.init_weights()
        after = float(w.detach().abs().mean())
        assert_input_sensitive(backbone, device)   # random != degenerate
        print(f"SCRATCH CONTROL: backbone re-initialized "
              f"(block0 qkv |w| {before:.4f} -> {after:.4f}); pretraining discarded",
              flush=True)

    if args.domain_split == "susc":
        swi = np.array([r["susceptibility"] == "swi" for r in recs])
        splits = [(np.where(~swi)[0], np.where(swi)[0])]     # train t2s -> test swi
        print(f"PROTOCOL SPLIT: train on {int((~swi).sum())} t2s cases, "
              f"test on {int(swi.sum())} held-out swi cases "
              f"(median tumour {np.median(vols[~swi]):.0f} -> {np.median(vols[swi]):.0f} mm^3)\n",
              flush=True)
    else:
        skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
        splits = list(skf.split(np.zeros(len(strata)), strata))
    per_case = []

    for fold, (tr, va) in enumerate(splits):
        if args.only_folds is not None and fold not in args.only_folds:
            continue
        print(f"=== fold {fold + 1}/{len(splits)}  train={len(tr)} val={len(va)} ===", flush=True)
        net = train_fold(backbone, inputs, segs, tr, args, device,
                         seed=args.seed + fold + args.train_seed_offset, fold=fold)

        import nibabel as nib
        for i in va:
            prob = predict_case(net, backbone, inputs[i], cases[i].mask, tuple(args.roi),
                                device, args.overlap, dtype)
            np.save(out_dir / "oof_maps" / f"{cases[i].subject}.npy",
                    prob.astype(np.float16))

            gt = nib.load(recs[i]["seg"]).get_fdata() > 0
            row, _ = score_native(prob, tfs[i], gt, args.threshold)
            row.update({"subject": cases[i].subject, "fold": fold,
                        "volume_mm3": float(vols[i]), "stratum": int(strata[i])})
            per_case.append(row)
            print(f"  {cases[i].subject} vol={vols[i]:8.0f}mm3 dice={row['dice']:.3f} "
                  f"nsd@1={row['nsd@1']:.3f} det={row['detected']}/{row['n_lesions']} "
                  f"fp={row['false_positive_components']}", flush=True)

        torch.save({"state_dict": slim_state_dict(net.state_dict(), args.unfreeze_last),
                    "args": vars(args), "fold": fold, "slim": True},
                   out_dir / f"fold{fold}.pth")
        del net
        torch.cuda.empty_cache()
        if args.limit_folds and fold + 1 >= args.limit_folds:
            print(f"stopping after {fold + 1} fold(s) (--limit_folds)")
            break

    # ---- pooled out-of-fold summary ----------------------------------------- #
    if args.only_folds is not None:
        with open(out_dir / f"report_folds{'_'.join(map(str, args.only_folds))}.json", "w") as f:
            json.dump({"args": vars(args), "per_case": per_case}, f, indent=2)
        print(f"\nsharded run ({args.only_folds}); pooled summary skipped -- "
              f"run evaluate.py once every shard has finished")
        return

    d = np.array([r["dice"] for r in per_case])
    small = np.array([r["volume_mm3"] < 1000 for r in per_case])
    hit = np.array([r["detected"] > 0 for r in per_case])
    report = {
        "args": vars(args), "per_case": per_case,
        "mean_dice": float(d.mean()),
        "mean_dice_small": float(d[small].mean()) if small.any() else None,
        "mean_dice_large": float(d[~small].mean()) if (~small).any() else None,
        "hit_rate": float(hit.mean()),
        "mean_nsd@1": float(np.mean([r["nsd@1"] for r in per_case])),
        "mean_nsd@2": float(np.mean([r["nsd@2"] for r in per_case])),
        "mean_nsd@3": float(np.mean([r["nsd@3"] for r in per_case])),
    }
    print(f"\n=== pooled out-of-fold (threshold {args.threshold}, no post-processing) ===")
    print(f"  mean Dice        {report['mean_dice']:.3f}   "
          f"(small<1000mm3 {report['mean_dice_small']}, large {report['mean_dice_large']})")
    print(f"  hit rate         {report['hit_rate']:.3f}")
    print(f"  mean NSD @1/2/3  {report['mean_nsd@1']:.3f} / {report['mean_nsd@2']:.3f} "
          f"/ {report['mean_nsd@3']:.3f}")
    print("  -> run evaluate.py to choose the threshold and post-processing")

    with open(out_dir / "report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nwrote {out_dir}/report.json")


if __name__ == "__main__":
    main()

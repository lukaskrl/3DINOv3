"""Cross-validated fine-tuning for Task 4 (trigeminal nerve/vessel segmentation).

Protocol notes, because 40 cases and a 36 mm^3 target make the usual defaults
misleading:

* **The unit of training is a SIDE, not a case.** Each volume yields two ROIs, and
  the left one is mirrored onto the right, so one model sees 80 same-handed
  windows. The two classes are not lateralized -- a nerve is a nerve on both sides
  -- so this is a clean 2x data multiplier rather than the laterality-destroying
  flip that hurt the downstream segmentation benchmark. Folds are split by
  SUBJECT, so a subject's two sides never straddle the train/val boundary.

* **Training windows are jittered; validation windows are centred.** At inference
  the ROI centre comes from a localizer and is wrong by a few millimetres, so a
  model only ever shown perfectly-centred targets would be evaluated out of its
  training distribution. `--jitter` (in voxels, 0.5 mm each) sets how much
  localizer error is simulated.

* **There is no sliding window.** The ROI *is* the network input, so validation is
  one forward pass per side. Everything is scored on the NATIVE grid after
  `invert_roi`, with the organizers' own `surface_distance` package, because that
  is what the challenge computes.

* **Random flips are OFF by default.** Tasks 1 and 2 flip on all three axes freely;
  that is right for a lesion which can occur anywhere, and wrong here. This target
  is anatomically stereotyped -- the nerve runs pons -> Meckel's cave, which is a
  DIRECTION -- and the ROI is already canonicalized to one side. Flipping A-P or
  S-I would teach the model to ignore the orientation prior that makes the task
  tractable. `--flip_aug` turns them on for an A/B rather than assuming either way.

Usage:
    PYTHONPATH=. ./env/bin/python -m fomo26.task4_trigeminal.train \\
        --ckpt work_dir/fomo300k/teacher_213799.pth \\
        --config work_dir/fomo300k/config.yaml \\
        --out work_dir/fomo26_task4/methods_v1
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import KFold

from fomo26.common.backbone import load_backbone
from fomo26.task4_trigeminal import metrics as M
from fomo26.task4_trigeminal.data import (CLASSES, CONTEXT, N_CLASSES, ROI, center_offset,
                                          find_cases, invert_roi, load_all_rois, load_native,
                                          subcrop)
from fomo26.task4_trigeminal.model import build_net, deep_supervision_loss, make_loss, slim_state_dict


# --------------------------------------------------------------------------- #
# augmentation
# --------------------------------------------------------------------------- #
def _resize(a, out_shape, mode):
    t = torch.from_numpy(np.ascontiguousarray(a))[None, None].float()
    kw = {} if mode == "nearest" else {"align_corners": False}
    return F.interpolate(t, size=tuple(int(v) for v in out_shape), mode=mode, **kw)[0, 0].numpy()


def _sim_low_res(im, rng, zoom=(0.5, 1.0)):
    """nnU-Net's SimulateLowResolution: nearest-downsample, then trilinear back up.

    The most on-target augmentation available for this task's shift. Our finetuning
    cohort is a single Philips 3D T2w protocol at 0.5 mm; the test cohort is a Johns
    Hopkins CISS whose resolution we do not know. A model that has only ever seen
    0.5 mm detail will read an interpolated 0.8 mm CISS as a different texture.
    """
    f = float(rng.uniform(*zoom))
    small = tuple(max(8, int(round(s * f))) for s in im.shape[1:])
    return np.stack([_resize(_resize(c, small, "nearest"), im.shape[1:], "trilinear")
                     for c in im], 0).astype(np.float32)


def _blur(im, rng, sigma=(0.4, 1.0)):
    from scipy import ndimage as ndi
    s = [float(rng.uniform(*sigma)) for _ in range(3)]
    return np.stack([ndi.gaussian_filter(c, sigma=s) for c in im], 0).astype(np.float32)


def _sim_acquisition(im, rng, max_factor=6.0, p_aniso=0.7):
    """Anisotropic thick-slice acquisition WITH a slice profile, plus Rician noise.

    `_sim_low_res` above zooms every axis by one factor in [0.5, 1.0] and resamples
    nearest, which models a coarser but still isotropic 3D volume. It does not model
    the acquisition that actually breaks this network: a clinical 2D TSE integrates
    signal over a 3-4 mm slab, so a 2-voxel-thick nerve is averaged into the CSF around
    it rather than merely sampled coarsely. Measured on the released cases, that arm
    takes nerve Dice from 0.87 to 0.12 while the isotropic COARSE suite never fell below
    0.66 even at 1.5 mm -- the difference is the slice profile, not the voxel size.

    Rician rather than Gaussian noise for the same reason `tools/task4_geom_stress.py`
    uses it: magnitude-image noise lifts the background floor and compresses exactly the
    low-contrast nerve/CSF separation this task depends on.
    """
    f = np.ones(3, dtype=float)
    if rng.random() < p_aniso:
        ax = int(rng.integers(3))                    # one slice axis, as a 2D protocol has
        f[ax] = rng.uniform(2.0, max_factor)
        f[[a for a in range(3) if a != ax]] = rng.uniform(1.0, 2.0)
    else:
        f[:] = rng.uniform(1.0, 2.5)
    sigma = np.maximum(0.0, (f - 1.0) / 2.355 * 2.0)  # FWHM ~= the acquired voxel
    small = tuple(max(8, int(round(s / v))) for s, v in zip(im.shape[1:], f))

    from scipy import ndimage as ndi
    out = []
    for c in im:
        c = ndi.gaussian_filter(c, sigma=sigma)       # the slice profile
        out.append(_resize(_resize(c, small, "trilinear"), im.shape[1:], "trilinear"))
    im = np.stack(out, 0).astype(np.float32)

    if rng.random() < 0.7:
        # Rician noise lives in the MAGNITUDE domain, so it has to be applied on the
        # [0, 1] mapping and sent back. Applied directly to the [-1, 1] tensor the
        # rectification would move air from -1 to 0 -- a global intensity shift dressed
        # up as noise, and a much bigger perturbation than the noise itself.
        s = float(rng.uniform(0.01, 0.10))
        x = np.clip((im + 1.0) / 2.0, 0.0, 1.0)
        a = x + rng.normal(0.0, s, im.shape).astype(np.float32)
        b = rng.normal(0.0, s, im.shape).astype(np.float32)
        im = np.clip(np.sqrt(a * a + b * b), 0.0, 1.0) * 2.0 - 1.0
    return im.astype(np.float32)


def _random_contrast(im, rng, n_ctrl=5, min_spread=0.45, p_invert=0.35):
    """Random NON-MONOTONE intensity remap -- a different pulse sequence, not a gamma.

    Every intensity augmentation already here (gamma, bias, noise, rescale) is MONOTONE:
    it preserves the ordering of tissues, so percentile normalisation absorbs most of it
    and `tools/task4_geom_stress.py` measured all of them within +-0.013. A different
    sequence REORDERS tissues, and that is the one shift never simulated.

    How much it matters, measured on 30 HCP Wu-Minn sessions that carry a T1w and a T2w
    on the IDENTICAL 256x320x320 @ 0.7 mm grid -- same subject, same session, same
    scanner, so contrast is the only variable:

        T2w  nerve 37.7 mm3 median   (training GT prior is 35.8 -- calibrated)
        T1w  nerve  0.3 mm3 median   (= ONE voxel, i.e. `enforce_nonempty`'s forced one)
        Dice between the two predictions: 0.000

    The network is a T2w-CSF-bright detector with no contrast tolerance whatsoever. That
    is a far larger effect than the voxel-ROI bug, the thin-slab branch, or any
    resolution arm we have measured.

    Control points sit at fixed positions with random VALUES, deliberately unsorted, so
    the curve can be non-monotone. `min_spread` stops a draw that flattens the image into
    near-constant (which carries no signal and would just waste a training step), and air
    is pinned back to -1 because every real acquisition has a dark background -- letting
    it float bright is not a sequence any scanner produces.
    """
    x = np.clip((im + 1.0) / 2.0, 0.0, 1.0)
    air = x <= 1e-3
    xs = np.linspace(0.0, 1.0, n_ctrl)
    for _ in range(8):
        ys = rng.random(n_ctrl).astype(np.float32)
        if ys.max() - ys.min() >= min_spread:
            break
    else:
        ys = np.array([0.0, 1.0] * n_ctrl, dtype=np.float32)[:n_ctrl]
    if rng.random() < p_invert:
        # a clean inversion is by far the commonest real reordering (T1 vs T2), so give
        # it explicit mass rather than hoping the random draw stumbles onto it
        ys = np.sort(ys)[::-1].copy()
    y = np.interp(x, xs, ys).astype(np.float32)
    y[air] = 0.0
    return (y * 2.0 - 1.0).astype(np.float32)


def _ciss_vessel(im, seg, rng, p_partial=0.45):
    """Flip the VESSEL class from dark to bright: bSSFP flow enhancement.

    Sourced, not assumed. The finetuning cohort is OpenNeuro ds005713 -- Philips 3D T2w
    TSE at TE = 300 ms -- and the validation/test cohort is a Johns Hopkins CISS. At
    TE 300 ms flowing blood is a FLOW VOID; in bSSFP it is bright. Measured on 20 of the
    released cases against the cistern they sit in:

        vessel darker than its surround in 19/20 cases  (-0.135)
        nerve  darker than its surround in 18/20 cases  (-0.103)

    So the nerve keeps its polarity across the domain gap and the vessel INVERTS. That
    is why the vessel collapses to Dice 0.000 under every contrast arm while the nerve
    degrades gracefully, and why vessel volume sits at ~20% of its prior out of domain.

    `_random_contrast` cannot reproduce this. A global remap is a function of the source
    intensity, and flow enhancement is not -- blood and a flow void differ by their
    motion, not their T2. The simulation has to be label-guided.

    The hazard in painting a label is that a region with label-EXACT edges teaches the
    network "bright boundary = mask boundary", which is true only in the synthesis. Three
    things break that: the alpha is a blurred mask, so edges are soft and inexact; a
    random field masks out part of it, since flow enhancement is not uniform along a
    vessel anyway; and the brightness carries spatial noise rather than being flat.
    """
    m = (seg == 2)
    if not m.any():
        return im
    from scipy import ndimage as ndi
    a = ndi.gaussian_filter(m.astype(np.float32), sigma=float(rng.uniform(0.8, 2.0)))
    a = a / max(float(a.max()), 1e-6)
    if rng.random() < p_partial:
        field = ndi.gaussian_filter(rng.random(m.shape).astype(np.float32), 3.0)
        a = a * (field > np.percentile(field, float(rng.uniform(20, 60))))
    bright = float(np.percentile(im, float(rng.uniform(85, 98))))
    tgt = bright + rng.normal(0.0, 0.05, im.shape[1:]).astype(np.float32)
    out = np.stack([(1.0 - a) * c + a * tgt for c in im], 0)
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def _bias_field(im, rng, grid=4, strength=0.25):
    """Smooth multiplicative field on the [0, 1] mapping of [-1, 1]."""
    ctrl = rng.normal(0.0, strength, size=(1, 1, grid, grid, grid)).astype(np.float32)
    field = np.exp(F.interpolate(torch.from_numpy(ctrl), size=im.shape[1:],
                                 mode="trilinear", align_corners=False)[0, 0].numpy())
    x = np.clip((im + 1) / 2, 0, 1) * field
    return (np.clip(x, 0, 1) * 2 - 1).astype(np.float32)


def _rotate3d(img, seg, rng, max_deg=12.0):
    """Small continuous rotation about a random axis -- head positioning, not anatomy.

    Kept small on purpose: Tasks 1 and 2 use +-30 deg because a lesion has no
    canonical orientation. The trigeminal cistern does, and the ROI is already in a
    canonical frame, so large rotations would destroy a prior worth keeping.
    """
    from scipy import ndimage as ndi
    ax = [(0, 1), (0, 2), (1, 2)][int(rng.integers(3))]
    a = float(rng.uniform(-max_deg, max_deg))
    kw = dict(axes=ax, reshape=False, order=1, mode="constant")
    img = np.stack([ndi.rotate(c, a, cval=-1.0, **kw) for c in img], 0)
    # rotate the one-hot, not the integer label: order-1 interpolation of a {0,1,2}
    # array manufactures a "1.5" that would round into the wrong class along every
    # nerve/vessel boundary -- which is exactly where the two classes touch.
    oh = np.stack([ndi.rotate((seg == c).astype(np.float32), a, cval=0.0, **kw)
                   for c in range(N_CLASSES)], 0)
    return img.astype(np.float32), np.argmax(oh, axis=0).astype(np.uint8)


def _regional_contrast(im, rng, n_curves=3, n_ctrl=5, min_spread=0.35, sharp=6.0):
    """POSITION-DEPENDENT intensity remap: the one thing a global remap cannot do.

    `_random_contrast` is a function of intensity ALONE. Two tissues that share a value in
    T2w therefore map to the same output value under every draw it can make, no matter how
    aggressively it is applied -- which is the structural ceiling that `--aug_contrast 0.9`
    ran into (G5: -0.077 in-domain, no alignment gain). A real sequence change separates
    such tissues, because their contrast depends on relaxation properties the intensity
    does not carry.

    This draws several remap curves and blends them under a SMOOTH LOW-FREQUENCY SPATIAL
    FIELD, so the mapping applied at one location differs from the mapping applied at
    another. Two voxels with identical input intensity in different places come out
    different -- the property that makes intensity non-predictive and leaves shape and
    context as the only cues that survive across samples. The field is low-frequency so it
    perturbs tissue relationships rather than injecting high-frequency texture the network
    could mistake for anatomy.

    Air is pinned dark, as in `_random_contrast`: no scanner produces a bright background,
    and letting it float is not a sequence, just a corrupted image.
    """
    from scipy import ndimage as _ndi
    squeeze = (im.ndim == 4)
    x = im[0] if squeeze else im
    x = np.clip((x + 1.0) / 2.0, 0.0, 1.0)
    air = x <= 1e-3
    xs = np.linspace(0.0, 1.0, n_ctrl)

    curves = []
    for _ in range(n_curves):
        ys = rng.random(n_ctrl).astype(np.float32)
        for _ in range(8):
            if ys.max() - ys.min() >= min_spread:
                break
            ys = rng.random(n_ctrl).astype(np.float32)
        curves.append(ys)

    # One smooth weight field per curve, from a 4^3 seed blown up to the crop. Softmax so
    # the blend is a partition of unity and the result stays inside the curves' range.
    w = []
    for _ in range(n_curves):
        seed = rng.normal(size=(4, 4, 4)).astype(np.float32)
        w.append(_ndi.zoom(seed, [t / 4.0 for t in x.shape], order=1))
    # `sharp` controls how hard the selection is. At 2.0 the softmax averaged the
    # curves back into a near-global mapping (0.024 std on a uniform volume, against
    # curve spread ~0.5) -- i.e. it silently failed to have the property it exists for.
    w = np.stack(w, 0) * sharp
    w = np.exp(w - w.max(0, keepdims=True))
    w /= (w.sum(0, keepdims=True) + 1e-8)

    out = np.zeros_like(x, dtype=np.float32)
    for k, ys in enumerate(curves):
        out += w[k] * np.interp(x, xs, ys).astype(np.float32)
    out[air] = 0.0
    out = np.clip(out * 2.0 - 1.0, -1.0, 1.0).astype(np.float32)
    return out[None] if squeeze else out


def augment_geometry(img, seg, rng, args):
    """The GEOMETRIC half of `augment`: everything that moves voxels.

    Split out so a consistency pair can share one geometry and differ only in appearance.
    Token position i must mean the same anatomy in both views or the penalty compares
    unrelated locations -- the whole premise of the term is that correspondence is known
    for free, and it is only free while geometry is held identical.
    """
    if args.flip_aug:
        for ax in range(3):
            if rng.random() < 0.5:
                img, seg = np.flip(img, ax + 1), np.flip(seg, ax)
    img = np.ascontiguousarray(img, dtype=np.float32)
    seg = np.ascontiguousarray(seg, dtype=np.uint8)

    if args.rot_prob > 0 and rng.random() < args.rot_prob:
        img, seg = _rotate3d(img, seg, rng, args.rot_deg)
    return img, seg


def augment_appearance(img, seg, rng, args):
    """The APPEARANCE half of `augment`: shape-preserving, so correspondence survives.

    `_sim_low_res`, `_blur` and `_sim_acquisition` resample but return the original shape,
    so a token still covers the same millimetres. `_ciss_vessel` reads `seg` but does not
    alter it.
    """
    p = args.aug_protocol
    if p > 0:
        if rng.random() < p:
            img = _sim_low_res(img, rng)
        if rng.random() < p * 0.6:
            img = _blur(img, rng)
    # Kept as a SEPARATE knob from --aug_protocol so the A/B against the shipped blur
    # model isolates the thick-slice arm rather than confounding it with a re-tuned
    # low-resolution probability.
    # BEFORE the generic arms, so blur/noise/remap further perturb the painted region --
    # extra insurance against the network keying on a label-shaped bright blob.
    if args.aug_ciss > 0 and rng.random() < args.aug_ciss:
        img = _ciss_vessel(img, seg, rng)
    if args.aug_acq > 0 and rng.random() < args.aug_acq:
        img = _sim_acquisition(img, rng, args.aug_acq_max)
    # Applied BEFORE the monotone intensity arms below, so gamma/bias/noise perturb the
    # remapped sequence rather than the native one -- which is the order a real scanner
    # would produce them in.
    if args.aug_contrast > 0 and rng.random() < args.aug_contrast:
        img = _random_contrast(img, rng)
    if args.aug_regional > 0 and rng.random() < args.aug_regional:
        img = _regional_contrast(img, rng)
    if rng.random() < 0.3:
        img = img + rng.normal(0, rng.uniform(0.01, 0.05), img.shape).astype(np.float32)
    if rng.random() < 0.3:
        img = _bias_field(img, rng)
    if rng.random() < 0.3:
        g = float(rng.uniform(0.7, 1.4))
        img = np.clip((img + 1) / 2, 0, 1) ** g * 2 - 1
    if rng.random() < 0.2:
        img = img * float(rng.uniform(0.9, 1.1)) + float(rng.uniform(-0.1, 0.1))
    return np.clip(img, -1, 1).astype(np.float32)


def augment(img, seg, rng, args):
    """Geometry then intensity. `img` is (1, *ROI) in [-1, 1]; `seg` is (*ROI) uint8.

    Unchanged in behaviour: the two halves run back to back off the SAME rng, so the draw
    sequence is identical to before the split and `--lambda_cons 0` reproduces every
    earlier run exactly.
    """
    img, seg = augment_geometry(img, seg, rng, args)
    return augment_appearance(img, seg, rng, args), seg


# --------------------------------------------------------------------------- #
# sampling
# --------------------------------------------------------------------------- #
def _rescale(img, seg, out):
    """Resample a window and its labels onto the network's ROI grid.

    The label travels through its one-hot, never the integer map: trilinear on a
    {0, 1, 2} array manufactures a 1.5 exactly along the nerve/vessel interface,
    and in 31 of 40 cases those two structures are in contact.
    """
    im = np.stack([_resize(c, out, "trilinear") for c in img], 0).astype(np.float32)
    oh = np.stack([_resize((seg == c).astype(np.float32), out, "trilinear")
                   for c in range(N_CLASSES)], 0)
    return im, np.argmax(oh, axis=0).astype(np.uint8)


def consistency_loss(tok_a, tok_b):
    """Mean cosine distance between matched token positions of two appearance views.

    Cosine, not MSE, because it is the quantity the retrieval probe actually measured:
    the frozen backbone already recovers matched anatomy across T2w/T1w at 85x chance and
    the fine-tuned one at 179x, so the structure is present and merely misaligned. MSE
    would additionally penalise feature MAGNITUDE, which carries no correspondence
    information and would push toward the collapse the cross-subject null already warns
    about -- similarity 0.92 to everything is not invariance.

    Averaged over ALL taps rather than the deepest alone: the decoder consumes the whole
    pyramid, so aligning one level leaves the others free to stay contrast-dependent.
    """
    tot = 0.0
    for a, b in zip(tok_a, tok_b):
        x = torch.nn.functional.normalize(a.flatten(2).transpose(1, 2).float(), dim=-1)
        y = torch.nn.functional.normalize(b.flatten(2).transpose(1, 2).float(), dim=-1)
        tot = tot + (1.0 - (x * y).sum(-1)).mean()
    return tot / max(len(tok_a), 1)


def sample_window(entry, args, rng, views=1):
    """One jittered, scaled, canonicalized (image, label) window out of a cached context.

    SCALE is the one spatial augmentation FOMO25 singled out as helping segmentation
    (the count of spatial augmentations correlated positively with segmentation score,
    while total augmentation count hurt classification and regression). Task 2, where
    this codebase ranks first, uses zoom 0.7-1.6; Task 4 had none at all. It is also
    the augmentation most on-target for the domain shift, since the Johns Hopkins CISS
    resolution is unknown and a scale-invariant model does not care.

    The 128^3 context caps zoom-out at 128/96 = 1.33; zoom-in has no such limit.
    """
    roi, ctx = tuple(args.roi), tuple(args.context)
    z = (float(rng.uniform(args.zoom_min, args.zoom_max))
         if args.zoom_max > args.zoom_min else 1.0)
    src = tuple(min(c, max(16, int(round(r * z)))) for r, c in zip(roi, ctx))
    base = center_offset(ctx, src)
    off = tuple(int(np.clip(b + rng.integers(-args.jitter, args.jitter + 1), 0, c - v))
                for b, c, v in zip(base, ctx, src))
    flip = args.canonicalize and entry["side"] == "L"
    img, seg, _ = subcrop(entry["img"], entry["seg"], entry["tf"], src, off, flip)
    if src != roi:
        img, seg = _rescale(img, seg, roi)
    if views == 1:
        return augment(img, seg, rng, args)
    # Geometry drawn ONCE and shared; appearance drawn independently per view. Each view
    # gets its own copy because `_ciss_vessel` paints into the array it is handed.
    img, seg = augment_geometry(img, seg, rng, args)
    return [augment_appearance(img.copy(), seg, rng, args) for _ in range(views)], seg


def centred_window(entry, args):
    """The window validation and inference use: centred, canonicalized, no augmentation."""
    base = center_offset(tuple(args.context), tuple(args.roi))
    flip = args.canonicalize and entry["side"] == "L"
    return subcrop(entry["img"], entry["seg"], entry["tf"], tuple(args.roi), base, flip)


# --------------------------------------------------------------------------- #
# training / inference
# --------------------------------------------------------------------------- #
@torch.no_grad()
def roi_dice(net, sides, idx, args, device):
    """Mean per-class Dice on the val sides, measured in ROI space.

    Cheap enough to run mid-training (one forward per side, no volume I/O, no
    pasting back to the native grid). It is not the submitted metric, but it is a
    faithful proxy: the crop-only preprocessing is exactly invertible, so ROI-space
    Dice and native Dice differ only where the two side ROIs overlap.
    """
    was_training = net.training
    net.eval()
    inter = np.zeros(args.n_classes)
    tot = np.zeros(args.n_classes)
    for i in idx:
        img, lab, _ = centred_window(sides[int(i)], args)
        prob = predict_window(net, img, device, tta_flips=False)
        pred = np.argmax(prob, axis=0)
        for c in range(1, args.n_classes):
            p, g = pred == c, lab == c
            inter[c] += 2.0 * np.count_nonzero(p & g)
            tot[c] += np.count_nonzero(p) + np.count_nonzero(g)
    if was_training:
        net.train()
    return [inter[c] / tot[c] if tot[c] else float("nan") for c in range(1, args.n_classes)]


def train_fold(backbone, sides, train_idx, args, device, seed=0, pristine=None,
               val_idx=None):
    # A fine-tuned backbone must NOT survive into the next fold. `backbone` is loaded
    # once and shared by every fold, and `--unfreeze_last` updates its blocks IN PLACE,
    # so without this restore fold N would start from an encoder already trained on
    # folds 1..N-1 -- whose training sets contain fold N's validation subjects. That
    # leak is what made the first sweep's unfreeze-24 arm climb 0.196 -> 0.601 -> 0.712
    # across folds while the frozen arm (which never touches the backbone) stayed flat.
    if pristine is not None:
        w = backbone.blocks[-1].attn.qkv.weight
        before = float(w.detach().abs().mean())
        backbone.load_state_dict(pristine)
        after = float(w.detach().abs().mean())
        # Printed every fold on purpose: `after` must be identical across folds. If it
        # drifts, the restore is not taking and the folds are leaking again.
        print(f"  backbone reset: last-block |qkv| {before:.6f} -> {after:.6f}", flush=True)
    net = build_net(backbone, args, device)
    dec, bb = net.trainable_parameters()
    groups = [{"params": dec, "lr": args.lr}]
    if bb:
        groups.append({"params": bb, "lr": args.lr * args.backbone_lr_scale})
    opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[g["lr"] for g in groups], total_steps=args.iters, pct_start=0.1)
    loss_fn = make_loss(args, device)
    hcp_a = hcp_b = None
    if args.lambda_hcp > 0 and args.hcp_cache:
        _z = np.load(args.hcp_cache)
        hcp_a, hcp_b = _z["a"].astype(np.float32), _z["b"].astype(np.float32)
        print(f"  HCP consistency: {len(hcp_a)} real cross-contrast pairs "
              f"from {args.hcp_cache}", flush=True)
    rng = np.random.default_rng(seed)
    best = [-1.0, None, 0]      # [score, cpu state_dict, iteration]

    net.train()
    t0 = time.time()
    for it in range(args.iters):
        nv = 2 if args.lambda_cons > 0 else 1
        imgs, imgs2, labs = [], [], []
        for _ in range(args.batch_size):
            e = sides[int(rng.choice(train_idx))]
            got, lab = sample_window(e, args, rng, views=nv)
            if nv == 1:
                imgs.append(got)
            else:
                imgs.append(got[0]); imgs2.append(got[1])
            labs.append(lab)
        x = torch.from_numpy(np.stack(imgs)).to(device, non_blocking=True)
        y = torch.from_numpy(np.stack(labs)).unsqueeze(1).long().to(device, non_blocking=True)

        cons = None
        if nv == 1:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = net(x)
            loss = deep_supervision_loss(out["seg"], y, loss_fn, n_classes=args.n_classes)
        else:
            # Two appearances of the SAME geometry. The segmentation term is averaged so
            # it keeps the single-view scale and `--lambda_cons` stays interpretable
            # against the matched control, which differs only by this term.
            x2 = torch.from_numpy(np.stack(imgs2)).to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                i1, p1 = net.split_inputs(x)
                i2, p2 = net.split_inputs(x2)
                t1, t2 = net._tokens(i1), net._tokens(i2)
                o1 = net.decode(t1, i1.shape[2:], p1, img=i1)
                o2 = net.decode(t2, i2.shape[2:], p2, img=i2)
                cons = consistency_loss(t1, t2)
            seg_loss = 0.5 * (
                deep_supervision_loss(o1["seg"], y, loss_fn, n_classes=args.n_classes)
                + deep_supervision_loss(o2["seg"], y, loss_fn, n_classes=args.n_classes))
            loss = seg_loss + args.lambda_cons * cons

        hcons = None
        if hcp_a is not None:
            # Unlabelled: no segmentation term, only the demand that two REAL sequences of
            # the same anatomy land in the same place in feature space.
            j = rng.choice(len(hcp_a), size=min(args.batch_size, len(hcp_a)), replace=False)
            ha = torch.from_numpy(hcp_a[j]).to(device, non_blocking=True)
            hb = torch.from_numpy(hcp_b[j]).to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ia, _pa = net.split_inputs(ha)
                ib, _pb = net.split_inputs(hb)
                hcons = consistency_loss(net._tokens(ia), net._tokens(ib))
            loss = loss + args.lambda_hcp * hcons

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 5.0)
        opt.step()
        sched.step()
        if (it + 1) % args.log_every == 0:
            ctag = f"  cons {cons.item():.4f}" if cons is not None else ""
            ctag += f"  hcp {hcons.item():.4f}" if hcons is not None else ""
            print(f"    it {it + 1}/{args.iters}  loss {loss.item():.4f}{ctag}  "
                  f"({(time.time() - t0) / (it + 1):.2f}s/it)", flush=True)
        # Held-out Dice on a schedule, so "is 3000 iterations enough?" is answered by a
        # curve rather than by comparing two end-points. Training loss cannot answer it:
        # OneCycleLR anneals the LR to ~0, so the loss flattens at the end of ANY budget.
        if args.val_every and val_idx is not None and (it + 1) % args.val_every == 0:
            d = roi_dice(net, sides, val_idx, args, device)
            score = float(np.nanmean(d))
            tag = ""
            # Both 12k runs ended ~0.05 below their own peak: the curve rises to
            # ~it 2500-5000 and then drifts down. Keeping the last weights throws
            # that away for nothing, so keep the best instead.
            if args.keep_best and score > best[0]:
                best[0] = score
                best[1] = {k: v.detach().clone().cpu() for k, v in net.state_dict().items()}
                best[2] = it + 1
                tag = "  <- best"
            print(f"    it {it + 1}/{args.iters}  VAL roi-dice "
                  + "  ".join(f"{n} {v:.3f}" for n, v in zip(CLASSES, d)) + tag, flush=True)
    if args.keep_best and best[1] is not None:
        print(f"  restoring best checkpoint: it {best[2]}, mean roi-dice {best[0]:.3f}",
              flush=True)
        net.load_state_dict(best[1])
    return net


@torch.no_grad()
def predict_window(net, img, device, tta_flips=False):
    """(1, *ROI) -> (n_classes, *ROI) softmax probabilities."""
    net.eval()
    x = torch.from_numpy(img[None]).to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = net(x)["seg"]
    logits = (out[0] if isinstance(out, list) else out).float()
    prob = torch.softmax(logits, dim=1)
    if tta_flips:
        # Only the two axes that are NOT the left/right canonicalization axis: mirroring
        # axis 0 would map the canonical side onto the other one, which is precisely the
        # variation the canonicalization removed.
        for ax in (3, 4):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = net(torch.flip(x, dims=[ax]))["seg"]
            o = (o[0] if isinstance(o, list) else o).float()
            prob = prob + torch.flip(torch.softmax(o, dim=1), dims=[ax])
        prob = prob / 3.0
    return prob[0].cpu().numpy()


def predict_case(net, entries, args, device):
    """-> (per-class probability on the native grid (C, *shape), list of (prob, tf))."""
    native = None
    per_side = []
    for e in entries:
        img, _, tf = centred_window(e, args)
        prob = predict_window(net, img, device, args.tta)
        native = invert_roi(prob, tf, out=native)
        per_side.append((prob.astype(np.float16), tf))
    return native, per_side


def to_mask(native_prob, min_prob=0.0):
    """(C, *shape) probabilities -> {0, 1, 2} label map by argmax.

    Argmax over the softmax is the natural rule for a multiclass head and needs no
    calibration, so it is the baseline. It couples the two classes' errors where
    they touch, which is exactly where nerve and vessel meet in a TN patient, so
    `evaluate.py` will sweep per-class thresholds against it rather than assume it.
    """
    lab = np.argmax(native_prob, axis=0).astype(np.uint8)
    if min_prob > 0:
        lab[np.max(native_prob[1:], axis=0) < min_prob] = 0
    return lab


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default="work_dir/fomo300k/teacher_213799.pth")
    ap.add_argument("--config", default="work_dir/fomo300k/config.yaml")
    ap.add_argument("--out", default="work_dir/fomo26_task4/methods_v1")
    ap.add_argument("--roi", type=int, nargs=3, default=list(ROI))
    ap.add_argument("--context", type=int, nargs=3, default=list(CONTEXT))
    ap.add_argument("--norm", choices=("volume", "roi"), default="volume")
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--dec_ch", type=int, default=48)
    ap.add_argument("--n_classes", type=int, default=N_CLASSES)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--backbone_lr_scale", type=float, default=0.1)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--jitter", type=int, default=10,
                    help="max ROI-centre jitter in voxels (0.5 mm each). Simulates the "
                         "localizer error that inference will actually have.")
    ap.add_argument("--canonicalize", action="store_true", default=True)
    ap.add_argument("--no_canon", dest="canonicalize", action="store_false")
    ap.add_argument("--flip_aug", action="store_true", default=False,
                    help="random flips on all three axes. Off by default: the target is "
                         "anatomically oriented and the ROI is already canonicalized.")
    ap.add_argument("--zoom_min", type=float, default=1.0,
                    help="scale augmentation range; 1.0/1.0 disables it. The cached "
                         "context caps zoom-out at context/roi (1.33 at the defaults).")
    ap.add_argument("--zoom_max", type=float, default=1.0)
    ap.add_argument("--rot_prob", type=float, default=0.3)
    ap.add_argument("--rot_deg", type=float, default=12.0)
    ap.add_argument("--aug_ciss", type=float, default=0.0,
                    help="probability of flipping the vessel class dark->bright, "
                         "simulating bSSFP flow enhancement. See _ciss_vessel.")
    ap.add_argument("--aug_contrast", type=float, default=0.0,
                    help="probability of a random non-monotone intensity remap "
                         "(pulse-sequence change). See _random_contrast.")
    ap.add_argument("--aug_acq", type=float, default=0.0,
                    help="probability of the anisotropic thick-slice + Rician "
                         "acquisition simulation")
    ap.add_argument("--aug_acq_max", type=float, default=6.0,
                    help="coarsest slice factor _sim_acquisition may draw")
    ap.add_argument("--aug_protocol", type=float, default=0.0,
                    help="probability scale for SCANNER-SHIFT augmentation "
                         "(SimulateLowResolution, blur). 0 reproduces the in-domain "
                         "baseline exactly; raise it for the CISS domain-gap arm.")
    ap.add_argument("--ce_weight", type=float, nargs="+", default=None,
                    help="per-class cross-entropy weights, e.g. 0.1 1 1")
    ap.add_argument("--aug_regional", type=float, default=0.0,
                    help="probability of a POSITION-DEPENDENT intensity remap. Unlike "
                         "--aug_contrast, whose remap is a function of intensity alone and "
                         "so can never separate two tissues that share a value, this blends "
                         "several curves under a smooth spatial field.")
    ap.add_argument("--hcp_cache", default="",
                    help="npz of REAL cross-contrast ROI pairs (tools/task4_build_hcp_cache.py). "
                         "Unlabelled: they enter the loss only through --lambda_hcp.")
    ap.add_argument("--lambda_hcp", type=float, default=0.0,
                    help="weight on the SEMI-SUPERVISED consistency penalty over real "
                         "T1w/T2w pairs. Unlike --lambda_cons, whose two views are "
                         "synthetic remaps of one volume -- a global function of intensity, "
                         "which cannot separate tissues that share a value -- these are two "
                         "genuine acquisitions of the same anatomy on the same grid.")
    ap.add_argument("--lambda_cons", type=float, default=0.0,
                    help="weight on the cross-appearance FEATURE CONSISTENCY penalty. "
                         "0 disables it and reproduces the single-view baseline exactly, "
                         "including the rng draw sequence. Above 0 each step draws TWO "
                         "appearances of one geometry and penalises the cosine distance "
                         "between their tokens, which costs ~2x per iteration.")
    ap.add_argument("--lambda_dice", type=float, default=1.0)
    ap.add_argument("--lambda_ce", type=float, default=1.0)
    ap.add_argument("--freeze", action="store_true", default=True)
    ap.add_argument("--unfreeze_last", type=int, default=0)
    ap.add_argument("--train_patch_embed", action="store_true", default=False)
    ap.add_argument("--hybrid", action="store_true", default=False,
                    help="add the parallel full-resolution CNN branch "
                         "(HybridDenseNet). The token decoder alone holds exactly "
                         "one spatial resolution -- 4.4 mm at ROI 96^3 -- against a "
                         "nerve 1.6-2 mm thick.")
    ap.add_argument("--cnn_ch", type=int, nargs=3, default=[16, 32, 48],
                    help="channels of the CNN branch at 1/1, 1/2, 1/4 resolution")
    ap.add_argument("--tta", action="store_true", default=False)
    ap.add_argument("--scratch", action="store_true", default=False,
                    help="randomly re-initialize the backbone: the pretraining control. "
                         "Identical everything else; the only difference is whether the "
                         "encoder starts from the FOMO300K teacher or from noise.")
    ap.add_argument("--limit_folds", type=int, default=0)
    ap.add_argument("--only_folds", type=int, nargs="+", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--keep_best", action="store_true", default=False,
                    help="restore the best-scoring checkpoint by --val_every "
                         "held-out Dice instead of keeping the last one.")
    ap.add_argument("--val_every", type=int, default=0,
                    help="run held-out ROI-space Dice every N iterations (0 = off). Turns "
                         "the convergence question into an observable curve; costs one "
                         "forward pass per validation side.")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    out_dir = Path(args.out)
    (out_dir / "oof").mkdir(parents=True, exist_ok=True)
    device = args.device

    print("loading cached side ROIs ...", flush=True)
    recs, entries = load_all_rois(find_cases(), tuple(args.context), args.norm)
    # flatten to sides, remembering which subject each came from
    sides, side_case = [], []
    for i, pair in enumerate(entries):
        for e in pair:
            sides.append(e)
            side_case.append(i)
    side_case = np.array(side_case)
    print(f"{len(recs)} cases -> {len(sides)} side ROIs | context={tuple(args.context)} "
          f"roi={tuple(args.roi)} norm={args.norm} stride={args.stride} "
          f"canonicalize={args.canonicalize}\n", flush=True)

    backbone, dtype = load_backbone(args.config, args.ckpt, device)
    if args.scratch:
        from fomo26.common.backbone import assert_input_sensitive
        w = backbone.blocks[0].attn.qkv.weight
        before = float(w.detach().abs().mean())
        backbone.init_weights()
        assert_input_sensitive(backbone, device)
        print(f"SCRATCH CONTROL: backbone re-initialized (block0 qkv |w| {before:.4f} -> "
              f"{float(w.detach().abs().mean()):.4f}); pretraining discarded", flush=True)

    # The reference encoder every fold restarts from. Kept on CPU (~1.4 GB for ViT-L)
    # and copied in before each fold; see the note in `train_fold`.
    pristine = {k: v.detach().clone().cpu() for k, v in backbone.state_dict().items()}
    if args.unfreeze_last or args.train_patch_embed:
        print(f"per-fold backbone reset ARMED ({len(pristine)} tensors cached on CPU)",
              flush=True)

    kf = KFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    splits = list(kf.split(np.arange(len(recs))))
    per_case = []

    for fold, (tr_c, va_c) in enumerate(splits):
        if args.only_folds is not None and fold not in args.only_folds:
            continue
        tr = np.where(np.isin(side_case, tr_c))[0]
        va = np.where(np.isin(side_case, va_c))[0]
        print(f"=== fold {fold + 1}/{len(splits)}  train {len(tr_c)} cases "
              f"({len(tr)} sides)  val {len(va_c)} cases ===", flush=True)
        net = train_fold(backbone, sides, tr, args, device, seed=args.seed + fold,
                         pristine=pristine, val_idx=va)

        for i in va_c:
            vol = load_native(recs[i])
            native, per_side = predict_case(net, entries[i], args, device)
            pred = to_mask(native)
            row = M.score_case(pred, vol.seg, vol.spacing)
            np.savez_compressed(
                out_dir / "oof" / f"{recs[i]['subject']}.npz",
                **{f"prob{k}": p for k, (p, _) in enumerate(per_side)},
                tfs=np.array(json.dumps([tf.as_dict() for _, tf in per_side])))
            per_case.append({"subject": recs[i]["subject"], "fold": fold,
                             "dice": {str(k): v for k, v in row["dice"].items()},
                             "nsd": {str(k): v for k, v in row["nsd"].items()},
                             "mean_dice": row["mean_dice"], "mean_nsd": row["mean_nsd"]})
            print(f"  {recs[i]['subject']}  "
                  + "  ".join(f"{CLASSES[c-1]} dice {row['dice'].get(c, float('nan')):.3f} "
                              f"nsd {row['nsd'].get(c, float('nan')):.3f}" for c in (1, 2)),
                  flush=True)

        # `train_patch_embed` MUST be forwarded: `backbone.patch_embed.*` starts with
        # "backbone." but matches no block prefix, so slimming drops it even when it
        # trained -- task 1's open_v5_hardtrain shipped zero patch_embed tensors that
        # way and its local score was never reproducible from disk. Read the flag off
        # the NET, not args: the net clamps it to `n_unfrozen >= depth`, which is what
        # actually determined whether the tensors moved.
        torch.save({"state_dict": slim_state_dict(
                        net.state_dict(), args.unfreeze_last,
                        train_patch_embed=bool(getattr(net, "train_patch_embed", False))),
                    "args": vars(args), "fold": fold, "slim": True},
                   out_dir / f"fold{fold}.pth")
        del net
        torch.cuda.empty_cache()
        if args.limit_folds and fold + 1 >= args.limit_folds:
            print(f"stopping after {fold + 1} fold(s) (--limit_folds)")
            break

    rows = [{"dice": {int(k): v for k, v in r["dice"].items()},
             "nsd": {int(k): v for k, v in r["nsd"].items()},
             "mean_dice": r["mean_dice"], "mean_nsd": r["mean_nsd"]} for r in per_case]
    summary = M.summarize(rows)
    tag = "" if args.only_folds is None else f"_folds{'_'.join(map(str, args.only_folds))}"
    with open(out_dir / f"report{tag}.json", "w") as f:
        json.dump({"args": vars(args), "per_case": per_case, "summary": summary}, f, indent=2)

    print(f"\n=== out-of-fold, argmax, no post-processing ({len(per_case)} cases) ===")
    for c in (1, 2):
        print(f"  {CLASSES[c-1]:7s} Dice {summary[f'dice_{c}']:.3f} "
              f"(min {summary[f'dice_{c}_min']:.3f}, hit rate {summary[f'hit_{c}']:.2f})   "
              f"NSD@1 {summary[f'nsd_{c}']:.3f}")
    print(f"  mean Dice {summary['mean_dice']:.3f}   mean NSD {summary['mean_nsd']:.3f}   "
          f"task score {summary['task_score']:.3f}")
    print(f"\nwrote {out_dir}/report{tag}.json")


if __name__ == "__main__":
    main()

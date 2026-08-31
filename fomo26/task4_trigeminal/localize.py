"""Find the two cerebellopontine-angle ROIs in a volume the model has never seen.

At inference the container gets one T2w and nothing else, so something has to
decide *where* to crop before the segmenter runs. That decision is worth more than
anything in the decoder: a 48 mm ROI holds a target whose largest per-side extent
is 13.0 x 20.5 x 17.1 mm, so there is roughly +-13 mm of slack, and outside it the
score is exactly zero no matter how good the segmenter is.

Two localizers, in order of how much can go wrong with them:

`anchor_centers` -- LEARNING-FREE. Measured on the 40 released cases, the two ROI
centres sit at a near-fixed offset from the head's foreground centroid: A +2.3 +-
3.7 mm, S -6.2 +- 5.0 mm, R +-18 mm. Zero parameters, nothing to overfit, runs in
~0.3 s. Its weakness is structural rather than statistical: a *foreground
centroid* is a property of the FIELD OF VIEW, not of the head. Our finetuning
cohort is uniformly a whole-head 3D T2w including orbits and upper neck; the Johns
Hopkins test cohort is a CISS protocol whose FOV is unknown and plausibly a
posterior-fossa slab. Crop the neck off and the centroid moves several centimetres
-- so this is a baseline and a fallback, not a shipping localizer.

`HeatmapLocalizer` -- LEARNED, and the one meant to ship. It predicts a coarse
(1.5 mm) blob around each ROI centre from frozen backbone features and reads the
two peaks off it. Because it is driven by local anatomy rather than by global
geometry, an FOV change moves the picture it sees but not the landmark it keys
on -- and `--fov_aug` trains it under simulated slab croppings so that claim is
tested rather than asserted.

Both are scored the same way, by the only thing that matters downstream: the
fraction of ground-truth voxels a 96^3 ROI at the predicted centre would contain.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage

from fomo26.task4_trigeminal.data import (CONTEXT, ROI, COARSE_SPACING, _src_dst, find_cases,
                                          load_coarse, load_native, side_centers)

# Offsets from the head foreground centroid to each ROI centre, in mm (R, A, S).
# Fitted by `fit_anchor` on all 40 released cases; refitted per training fold when
# it is used as a fold-honest baseline.
ANCHOR_MM = {"R": (18.0, 2.3, -6.2), "L": (-18.0, 2.3, -6.2)}


# --------------------------------------------------------------------------- #
# learning-free anchor
# --------------------------------------------------------------------------- #
def head_centroid(vol, frac=0.6):
    """Centroid of the head foreground, in native voxel indices.

    Thresholds at a percentile of the whole volume rather than at an absolute
    intensity, so it does not depend on the scanner's scaling. Computed on a
    subsampled grid: the centroid of a 94 M-voxel mask does not need every voxel,
    and striding by 4 makes it ~60x cheaper.
    """
    sub = vol.img[::4, ::4, ::4]
    thr = np.percentile(sub, 100.0 * frac)
    idx = np.argwhere(sub > thr)
    if not len(idx):
        return tuple(n / 2 for n in vol.shape)
    return tuple(float(v) * 4 for v in idx.mean(0))


def anchor_centers(vol, anchor_mm=ANCHOR_MM):
    """-> {"R": center, "L": center} in native voxel indices. Zero parameters."""
    c = np.array(head_centroid(vol))
    sp = np.array(vol.spacing)
    return {s: tuple(c + np.array(off) / sp) for s, off in anchor_mm.items()}


def scan_case(rec):
    """One streaming pass over a case -> the compact record every localizer needs.

    Deliberately keeps no image data. The 40 volumes are 377 MB each; holding them
    all was a 15 GB working set that made a 40-case sweep unrunnable, and none of
    it is needed once the centroid and the label coordinates are known.
    """
    vol = load_native(rec)
    return {"subject": rec["subject"], "shape": vol.shape, "spacing": vol.spacing,
            "affine": vol.affine,
            "centroid": head_centroid(vol), "gt_centers": side_centers(vol.seg),
            "pts": {c: np.argwhere(vol.seg == c) for c in (1, 2)}}


def scan_all(recs, verbose=False):
    out = []
    for k, rec in enumerate(recs):
        out.append(scan_case(rec))
        if verbose:
            print(f"  [{k + 1}/{len(recs)}] {rec['subject']}", flush=True)
    return out


def fit_anchor(scans, world=True):
    """Mean offsets from head centroid to each GT ROI centre, and their sd.

    `world=True` expresses the offset in TRUE RAS millimetres, by pushing the voxel
    displacement through the affine's direction matrix. `world=False` reproduces the
    original convention -- voxel displacement times spacing -- which is only the same
    thing when the voxel axes ARE the RAS axes.

    They are not, even here: the released cases carry 1.5-5.1 deg of obliquity from the
    organizers' RAS step, so the old fit absorbed a per-case rotation as noise (part of
    the documented 5.9 mm anchor error). It matters much more at inference. The challenge
    site lists Task 4's val/test preprocessing as "None", so those volumes arrive as
    acquired, and `predict.to_ras()` snaps to the nearest axis-aligned frame and leaves
    obliquity untouched. Applying voxel-axis offsets to a grid rotated by 20 deg costs
    0.171 mean Dice, and 30 deg costs 0.407 (12 cases, `--suite oblique`).

    Both ends must agree: `predict.locate()` inverts this with the same affine.
    """
    acc = {"R": [], "L": []}
    for s in scans:
        c = np.array(s["centroid"], dtype=float)
        A = np.asarray(s["affine"], dtype=float)[:3, :3]
        sp = np.array(s["spacing"], dtype=float)
        for side, ctr in s["gt_centers"].items():
            d = np.array(ctr, dtype=float) - c
            acc[side].append(A @ d if world else d * sp)
    return {k: tuple(np.mean(v, axis=0)) for k, v in acc.items()}, \
           {k: tuple(np.std(v, axis=0)) for k, v in acc.items()}


# --------------------------------------------------------------------------- #
# learned heatmap localizer
# --------------------------------------------------------------------------- #
class HeatmapLocalizer(nn.Module):
    """Coarse whole-volume features -> a single-channel blob heatmap at 1/4 scale.

    One channel, not two: predicting "left ROI" and "right ROI" as separate classes
    would make the head learn laterality, which is a global-geometry cue and the
    exact thing that breaks under an FOV change. Instead it predicts "an ROI centre
    is here" and sides are assigned afterwards by the R coordinate, which is a
    property of the image axes and cannot be got wrong.

    The output stays at 1/4 of the 1.5 mm grid (= 6 mm voxels). Decoding to full
    resolution would cost ~640 MB per feature map for no benefit: the centre is read
    off as an intensity-weighted centroid, which is sub-voxel accurate, and the ROI
    it feeds has >=13 mm of slack.
    """

    def __init__(self, backbone, dec_ch=32, stride=8, n_unfrozen=0):
        super().__init__()
        from fomo26.task1_infarct.model import dense_taps_partial  # noqa: F401
        self.backbone = backbone
        self.stride = stride
        depth = int(getattr(backbone, "n_blocks", len(backbone.blocks)))
        self.taps = [depth // 2 - 1, depth - 1]
        self.n_unfrozen = int(n_unfrozen)
        for p in self.backbone.parameters():
            p.requires_grad = False
        if self.n_unfrozen > 0:
            for blk in self.backbone.blocks[depth - self.n_unfrozen:]:
                for p in blk.parameters():
                    p.requires_grad = True

        E = int(backbone.embed_dim)
        self.proj = nn.Conv3d(2 * E, dec_ch, 1)
        self.body = nn.Sequential(
            nn.Conv3d(dec_ch, dec_ch, 3, padding=1), nn.InstanceNorm3d(dec_ch, affine=True),
            nn.GELU(), nn.Conv3d(dec_ch, dec_ch, 3, padding=1), nn.GELU())
        self.head = nn.Conv3d(dec_ch, 1, 1)

    def forward(self, x):
        from fomo26.task1_infarct.model import dense_taps_partial
        out_size = tuple(max(1, s // 4) for s in x.shape[2:])
        taps = dense_taps_partial(self.backbone, x, self.taps, self.stride, self.n_unfrozen)
        f = torch.cat(taps, dim=1)
        f = F.interpolate(f, size=out_size, mode="trilinear", align_corners=False)
        return self.head(self.body(self.proj(f)))

    def trainable_parameters(self):
        dec, bb = [], []
        for n, p in self.named_parameters():
            if p.requires_grad:
                (bb if n.startswith("backbone.") else dec).append(p)
        return dec, bb


def blob_target(shape, centers, scale, spacing, radius_mm=8.0):
    """Binary balls of `radius_mm` at each ROI centre, on the coarse grid."""
    tgt = np.zeros(shape, dtype=np.float32)
    grid = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij"), -1)
    vox_mm = np.array(spacing) / np.array(scale)          # coarse voxel size in mm
    for c in centers.values():
        cc = np.array(c) * np.array(scale)
        d = ((grid - cc) * vox_mm).astype(np.float32)
        tgt[np.sqrt((d ** 2).sum(-1)) <= radius_mm] = 1.0
    return tgt


def peaks_from_heatmap(prob, scale, min_sep_vox=6, thresh=0.5):
    """-> up to two ROI centres in NATIVE voxel indices, ordered R then L.

    Reads an intensity-weighted centroid per connected component rather than the
    argmax voxel: on a 6 mm grid the argmax is quantized to 6 mm, while the centroid
    of a blob spanning several voxels is good to ~1 mm.
    """
    m = prob >= thresh
    if not m.any():
        m = prob >= max(float(prob.max()) * 0.5, 1e-6)
    lab, n = ndimage.label(m)
    if n == 0:
        return []
    mass = ndimage.sum(prob, lab, range(1, n + 1))
    order = np.argsort(mass)[::-1] + 1
    picked = []
    for k in order:
        c = np.array(ndimage.center_of_mass(prob, lab, int(k)))
        if any(np.linalg.norm(c - p) < min_sep_vox for p in picked):
            continue
        picked.append(c)
        if len(picked) == 2:
            break
    native = [tuple(c / np.array(scale)) for c in picked]
    native.sort(key=lambda c: -c[0])                       # largest R first
    return native


# --------------------------------------------------------------------------- #
# evaluation -- the only number that matters is downstream ROI capture
# --------------------------------------------------------------------------- #
def roi_capture(pts, centers, shape, roi=ROI):
    """Fraction of GT voxels of each class inside `roi` windows at `centers`.

    Takes the label VOXEL COORDINATES ({class: (N, 3) array}) rather than the
    segmentation volume: capture is a box-membership test, and the coordinates are
    ~1,500 rows per case against a 94 M-voxel mask. That is what makes a 40-case
    fold-honest sweep run in seconds instead of paging 15 GB of images.
    """
    out = {}
    boxes = []
    for c in centers:
        origin = np.array([int(round(v)) - r // 2 for v, r in zip(c, roi)])
        boxes.append((np.maximum(origin, 0),
                      np.minimum(origin + np.array(roi), np.array(shape))))
    for cls, p in pts.items():
        if not len(p):
            out[cls] = 1.0
            continue
        inside = np.zeros(len(p), dtype=bool)
        for lo, hi in boxes:
            inside |= np.all((p >= lo) & (p < hi), axis=1)
        out[cls] = float(inside.mean())
    return out


def center_error(pred_centers, gt_centers, spacing):
    """Mean distance (mm) from each GT ROI centre to the nearest predicted centre."""
    if not pred_centers:
        return float("inf")
    sp = np.array(spacing)
    errs = []
    for g in gt_centers.values():
        errs.append(min(np.linalg.norm((np.array(g) - np.array(p)) * sp) for p in pred_centers))
    return float(np.mean(errs))


def evaluate_anchor(recs=None, roi=ROI, folds=5, seed=0, verbose=True, scans=None,
                    fit_scans=None):
    """Fold-honest evaluation of the learning-free anchor.

    The offsets are refitted on each training fold, so a case never contributes to
    the anchor that localizes it. With 40 cases and 3 numbers per side this barely
    moves -- but a baseline that is quietly fitted on its own test set is not a
    baseline, and this one is meant to be the floor everything else clears.
    """
    from sklearn.model_selection import KFold

    recs = recs if recs is not None else find_cases()
    if scans is None:
        print(f"scanning {len(recs)} cases ...", flush=True)
        scans = scan_all(recs, verbose=verbose)
    rows = []
    for tr, va in KFold(n_splits=folds, shuffle=True, random_state=seed).split(scans):
        # `fit_scans` lets the anchor be FITTED on one view of the data and TESTED on
        # another -- whole-head fit, slab test -- which is the only direction that
        # matches reality: we fit on the released cohort and do not choose the test FOV.
        src = fit_scans if fit_scans is not None else scans
        off, _ = fit_anchor([src[i] for i in tr])
        for i in va:
            s = scans[i]
            c, sp = np.array(s["centroid"]), np.array(s["spacing"])
            pred = [tuple(c + np.array(off[side]) / sp) for side in ("R", "L")]
            cap = roi_capture(s["pts"], pred, s["shape"], roi)
            rows.append({"subject": s["subject"],
                         "err_mm": center_error(pred, s["gt_centers"], sp),
                         "cap1": cap[1], "cap2": cap[2]})
            if verbose:
                print(f"  {rows[-1]['subject']}  err {rows[-1]['err_mm']:5.1f} mm   "
                      f"capture nerve {cap[1]:.3f} vessel {cap[2]:.3f}", flush=True)
    return rows


FOV_SIMS = {
    "whole_head": None,                       # as released
    "no_neck": ("crop_inferior", 0.25),       # drop the lowest 25% of the S axis
    "slab_80mm": ("slab_S", 80.0),            # +-40 mm about the target in S
    "slab_50mm": ("slab_S", 50.0),
    "posterior_fossa": ("box", (140.0, 120.0, 70.0)),   # a targeted TN protocol
}


def simulate_fov(rec, mode):
    """Re-scan a case as if it had been acquired with a smaller FOV.

    The point is to attack `anchor_centers` where it is structurally weak. Its input
    is the centroid of the image FOREGROUND, which is a property of what the scanner
    chose to cover -- so if the Johns Hopkins CISS is a posterior-fossa slab rather
    than a whole head, the anchor's offsets are fitted to a centroid that no longer
    exists. This measures how much that costs, instead of leaving it as a worry.

    Cropping is centred on the ground-truth target only for the `slab_*`/`box`
    modes, which is optimistic (a real protocol is centred on the anatomy a
    radiographer chose, not on the label) -- so these numbers are an UPPER bound on
    how well the anchor survives.
    """
    vol = load_native(rec)
    if mode is not None:
        kind, param = mode
        sp = np.array(vol.spacing)
        gt = side_centers(vol.seg)
        ctr = np.mean([gt["R"], gt["L"]], axis=0)
        keep = [slice(0, n) for n in vol.shape]
        if kind == "crop_inferior":
            lo = int(vol.shape[2] * param)
            keep[2] = slice(lo, vol.shape[2])
        elif kind == "slab_S":
            half = param / 2.0 / sp[2]
            keep[2] = slice(max(0, int(ctr[2] - half)), min(vol.shape[2], int(ctr[2] + half)))
        elif kind == "box":
            for ax in range(3):
                half = param[ax] / 2.0 / sp[ax]
                keep[ax] = slice(max(0, int(ctr[ax] - half)),
                                 min(vol.shape[ax], int(ctr[ax] + half)))
        keep = tuple(keep)
        vol.img = np.ascontiguousarray(vol.img[keep])
        vol.seg = np.ascontiguousarray(vol.seg[keep])
        # the crop shifts the origin, so every coordinate below is in the NEW frame
    return {"subject": rec["subject"], "shape": vol.shape, "spacing": vol.spacing,
            "centroid": head_centroid(vol), "gt_centers": side_centers(vol.seg),
            "pts": {c: np.argwhere(vol.seg == c) for c in (1, 2)}}


def evaluate_fov(recs, roi=ROI, folds=5, seed=0, sims=FOV_SIMS):
    """Fit the anchor on whole-head data, then apply it under each simulated FOV.

    Fitting on whole-head and testing on slabs is the honest direction: we only ever
    get to fit on the released cohort, and the test cohort's FOV is not ours to
    choose.
    """
    base = scan_all(recs)
    out = {}
    for name, mode in sims.items():
        scans = base if mode is None else [simulate_fov(r, mode) for r in recs]
        rows = evaluate_anchor(recs, roi, folds, seed, verbose=False, scans=scans,
                               fit_scans=base)
        out[name] = report(rows, f"anchor under FOV '{name}'")
        out[name]["shape"] = list(scans[0]["shape"])
    return out


def report(rows, name):
    err = np.array([r["err_mm"] for r in rows])
    c1 = np.array([r["cap1"] for r in rows])
    c2 = np.array([r["cap2"] for r in rows])
    print(f"\n=== {name} ({len(rows)} cases) ===")
    print(f"  centre error   mean {err.mean():5.2f} mm   median {np.median(err):5.2f}   "
          f"max {err.max():5.2f}")
    print(f"  ROI capture    nerve  mean {c1.mean():.4f}  min {c1.min():.4f}  "
          f"cases <100% {(c1 < 0.9999).sum()}/{len(c1)}")
    print(f"                 vessel mean {c2.mean():.4f}  min {c2.min():.4f}  "
          f"cases <100% {(c2 < 0.9999).sum()}/{len(c2)}")
    return {"n": len(rows), "err_mean": float(err.mean()), "err_max": float(err.max()),
            "cap_nerve_mean": float(c1.mean()), "cap_nerve_min": float(c1.min()),
            "cap_vessel_mean": float(c2.mean()), "cap_vessel_min": float(c2.min())}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--anchor", action="store_true", help="evaluate the learning-free anchor")
    ap.add_argument("--fov", action="store_true",
                    help="fit the anchor on whole-head data and test it under simulated "
                         "reduced fields of view -- the CISS-slab risk, measured")
    ap.add_argument("--fit", action="store_true", help="print the fitted anchor offsets")
    ap.add_argument("--roi", type=int, nargs=3, default=list(ROI))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    recs = find_cases()[:a.limit]
    if a.fit:
        off, sd = fit_anchor(scan_all(recs, verbose=True))
        print("\noffset from head centroid to ROI centre (mm, R/A/S):")
        for s in ("R", "L"):
            print(f"  {s}: mean {np.round(off[s], 1)}  sd {np.round(sd[s], 1)}")
        return
    if a.fov:
        res = evaluate_fov(recs, tuple(a.roi), a.folds)
        print("\n=== summary: ROI capture under simulated FOV ===")
        print(f"{'fov':18s} {'shape':>18s} {'err_mm':>8s} {'nerve':>8s} {'vessel':>8s} {'lost':>6s}")
        for k, v in res.items():
            lost = sum(1 for m in ('cap_nerve_min', 'cap_vessel_min') if v[m] < 0.9999)
            print(f"{k:18s} {str(tuple(v['shape'])):>18s} {v['err_mean']:8.2f} "
                  f"{v['cap_nerve_mean']:8.4f} {v['cap_vessel_mean']:8.4f} {lost:6d}")
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            json.dump(res, open(a.out, "w"), indent=2)
        return
    if a.anchor:
        t0 = time.time()
        rows = evaluate_anchor(recs, tuple(a.roi), a.folds)
        summ = report(rows, f"learning-free anchor, ROI {tuple(a.roi)}")
        print(f"  ({time.time() - t0:.0f}s total)")
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            json.dump({"rows": rows, "summary": summ}, open(a.out, "w"), indent=2)
        return
    ap.print_help()


if __name__ == "__main__":
    main()

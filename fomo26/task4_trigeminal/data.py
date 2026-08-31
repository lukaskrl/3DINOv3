"""Task 4 (trigeminal nerve/vessel segmentation) case discovery and preprocessing.

On-disk layout of the released finetuning set:

    Task_4/preprocessed/sub-XX/ses-01/t2w.nii.gz      single modality
    Task_4/labels/sub-XX/ses-01/seg.nii.gz            {0, 1, 2}, present for all 40

Facts about this set that drive the design (measured, not assumed):

  * 40 sessions, uniform geometry: (360, 512, 512) at 0.5 x 0.488 x 0.488 mm, RAS,
    whole head (orbits and upper neck included), defaced, NOT skull-stripped.
  * label 1 = NERVE, label 2 = VESSEL. Not stated by the organizers; established
    from geometry by `label_semantics()` -- seven independent discriminators agree
    (components per side 1.01 vs 1.63, elongation 3.83 vs 2.71, thickness 1.59 vs
    1.90 mm, L-R mirror asymmetry 4.3 vs 6.5 mm, intensity/local-CSF 0.69 vs 0.63,
    principal axis |R|,|A|,|S| = [.14,.95,.20] vs [.38,.70,.41]). Label 1 is one
    straight thin tube per side running antero-posteriorly: the cisternal
    trigeminal segment. Re-run `--semantics` if the released data ever changes.
  * The targets are TINY: nerve median 36 mm^3 and vessel median 104 mm^3, summed
    over BOTH sides, inside a 94 M-voxel volume. Both classes are bilateral in
    40/40 cases; the nerve is exactly 2 components in 39/40.
  * Per-side the whole target spans, at most, 13.0 x 20.5 x 17.1 mm (mean
    7.7 x 13.4 x 9.1), which is what sets ROI and CONTEXT below.
  * The targets are DARK structures inside BRIGHT CSF (label median 0.63-0.69x the
    median of a shell around it), i.e. a cisternographic contrast.

Why this module looks nothing like `task{1,2}.data`:

  **It does not resample.** Tasks 1 and 2 resample to 1 mm. Round-tripping THIS
  label through 1 mm caps a perfect model at Dice 0.646 (nerve) / 0.579 (vessel);
  even the near-identity 0.488 -> 0.5 mm step costs 0.598/0.490 with nearest
  interpolation, because the structures are 2-4 voxels thick. So the model path is
  a pure CROP on the native grid -- inversion is then exact by construction, not
  merely good (`--selftest` asserts Dice == 1.0).

  A resampled whole-volume view still exists, but only for the LOCALIZER
  (`load_coarse`), which needs to see the whole head cheaply and does not need
  boundary precision. Its labels go through per-class trilinear + 0.5, never
  nearest.

  **Two ROI sizes.** `CONTEXT` (128^3 = 64 mm) is what gets cached; `ROI` (96^3 =
  48 mm) is what the network sees. Training samples a jittered `ROI` sub-crop out
  of the cached `CONTEXT`, which buys translation augmentation for free and --
  more importantly -- makes the training distribution match inference, where the
  ROI centre comes from a localizer and is therefore *wrong by a few millimetres*.
  A model only ever shown perfectly-centred ROIs would not survive that.

  **Normalization is a parameter, not a constant.** `common.io.percentile_norm`
  takes percentiles over the whole volume, which is a pretraining-faithful choice
  only as long as the FOV is a whole head. The test cohort is a Johns Hopkins CISS
  protocol whose FOV is unknown and plausibly a posterior-fossa slab, where the
  air/CSF mix -- and therefore the same anatomy's intensity -- moves. Both
  `norm="volume"` and `norm="roi"` are implemented so the choice can be measured
  instead of assumed. Percentiles are always taken at CONTEXT scale, so a jittered
  sub-crop never shifts its own intensity mapping.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

ROOT = Path(os.environ.get("FOMO_TASK4_ROOT", "/home/lukas/data/FOMO300K-eval/Task_4"))
CACHE = Path(os.environ.get("FOMO_TASK4_CACHE",
                            "/home/lukas/data/FOMO300K-eval/.cache/task4"))

CLASSES = ("nerve", "vessel")          # label 1, label 2  -- see label_semantics()
N_CLASSES = 3                          # background + the two above
ROI = (96, 96, 96)                     # network input, native voxels = 48 x 47 x 47 mm
CONTEXT = (128, 128, 128)              # cached crop, = 64 x 62 x 62 mm
COARSE_SPACING = 1.5                   # mm, localizer only
AIR = -1.0


# --------------------------------------------------------------------------- #
# discovery
# --------------------------------------------------------------------------- #
def find_cases(root=ROOT):
    """-> ordered list of {subject, session, t2, seg}. Deterministic."""
    root = Path(root)
    cases = []
    for sub_dir in sorted((root / "preprocessed").glob("sub-*")):
        for ses_dir in sorted(sub_dir.glob("ses-*")):
            t2 = ses_dir / "t2w.nii.gz"
            if not t2.is_file():
                continue
            seg = root / "labels" / sub_dir.name / ses_dir.name / "seg.nii.gz"
            cases.append({"subject": sub_dir.name, "session": ses_dir.name,
                          "t2": str(t2), "seg": str(seg) if seg.is_file() else None})
    return cases


# --------------------------------------------------------------------------- #
# native-grid volume
# --------------------------------------------------------------------------- #
def _percentiles(arr, lower=0.05, upper=99.95, max_samples=8_000_000):
    """Percentile pair, subsampled on large arrays.

    A whole 94 M-voxel volume costs ~2 s to sort exactly; a fixed-stride subsample
    of 8 M voxels agrees to <0.1% on these images and is ~8x cheaper. The stride is
    deterministic, so the cache is reproducible.
    """
    flat = np.asarray(arr).reshape(-1)
    if flat.size > max_samples:
        flat = flat[:: int(np.ceil(flat.size / max_samples))]
    lo, hi = np.percentile(flat, [lower, upper])
    return float(lo), float(hi)


def normalize(arr, pct):
    """(lo, hi) -> [-1, 1] with clipping. Matches `common.io.percentile_norm`'s map."""
    lo, hi = pct
    return np.clip((arr - lo) / (hi - lo + 1e-6) * 2.0 - 1.0, -1.0, 1.0).astype(np.float32)


@dataclass
class Volume:
    """One case on its NATIVE grid. `img` is raw (un-normalized) intensity."""
    subject: str
    img: np.ndarray                  # (X, Y, Z) float32, raw
    seg: np.ndarray | None           # (X, Y, Z) uint8 in {0, 1, 2}
    affine: np.ndarray
    spacing: tuple
    vol_pct: tuple                   # whole-volume (lo, hi) percentiles

    @property
    def shape(self):
        return tuple(self.img.shape)


def load_native(rec):
    """Load one case at native resolution, WITHOUT resampling or normalizing."""
    im = nib.load(rec["t2"])
    img = np.asanyarray(im.dataobj, dtype=np.float32)
    while img.ndim > 3:
        img = img[..., 0]
    img = np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0)
    seg = None
    if rec.get("seg"):
        seg = np.asanyarray(nib.load(rec["seg"]).dataobj).astype(np.uint8)
        while seg.ndim > 3:
            seg = seg[..., 0]
        if seg.shape != img.shape:
            raise ValueError(f"{rec['subject']}: seg {seg.shape} != image {img.shape}")
    return Volume(subject=rec["subject"], img=img, seg=seg, affine=im.affine,
                  spacing=tuple(float(v) for v in im.header.get_zooms()[:3]),
                  vol_pct=_percentiles(img))


# --------------------------------------------------------------------------- #
# sides
# --------------------------------------------------------------------------- #
def side_centers(seg, min_vox=8):
    """-> {"R": (i,j,k), "L": (i,j,k)} ROI centres derived from the ground truth.

    TRAINING ONLY -- at inference the sides come from `localize.py`.

    The split is driven by the NERVE label rather than by the image midline: the
    nerve is exactly one component per side in 39/40 cases, so its two largest
    components ARE the two sides, and that stays true whatever the head's position
    in the FOV. Vessel components are then assigned to the nearer nerve centroid,
    and each ROI centre is the centroid of everything on its side. Sides are named
    by the R axis (axis 0 of a RAS volume), so "R" is the patient's right.
    """
    nerve = seg == 1
    lab, n = ndimage.label(nerve)
    sizes = ndimage.sum(nerve, lab, range(1, n + 1))
    keep = [i + 1 for i in np.argsort(sizes)[::-1] if sizes[i] >= min_vox][:2]
    if len(keep) < 2:
        raise ValueError(f"expected two nerve components, found {len(keep)}")
    anchors = np.array([ndimage.center_of_mass(nerve, lab, k) for k in keep])
    anchors = anchors[np.argsort(anchors[:, 0])[::-1]]        # largest R first

    pts = np.argwhere(seg > 0)
    which = np.argmin(((pts[:, None, :] - anchors[None]) ** 2).sum(-1), axis=1)
    out = {}
    for s, name in enumerate(("R", "L")):
        sel = pts[which == s]
        out[name] = tuple(float(v) for v in (sel.mean(0) if len(sel) else anchors[s]))
    return out


# --------------------------------------------------------------------------- #
# ROI crop, and its exact inverse
# --------------------------------------------------------------------------- #
@dataclass
class RoiTf:
    """Everything needed to paste an ROI prediction back onto the native grid.

    The crop is described by a single `origin` -- the native index of ROI voxel
    (0,0,0), which may be NEGATIVE when the ROI runs off the edge of the volume.
    Deriving the clamped source/destination slices from it on demand (`_src_dst`)
    rather than storing them makes sub-cropping pure arithmetic
    (`origin + offset`), which is what lets training jitter a 96^3 window inside a
    cached 128^3 context and still invert exactly. There is no resampling anywhere
    in the chain, so the inverse is exact rather than approximate.
    """
    orig_shape: tuple
    orig_affine: np.ndarray
    native_spacing: tuple
    origin: tuple                    # native index of ROI voxel (0,0,0); may be < 0
    roi_shape: tuple                 # size of the tensor the network sees
    flip: bool = False               # axis-0 mirror (left side canonicalized to right)
    side: str = "?"
    src_shape: tuple | None = None   # native voxels actually cropped; None == roi_shape

    @property
    def src(self):
        """Native extent of the crop. Differs from `roi_shape` only under `roi_mm`."""
        return tuple(self.roi_shape if self.src_shape is None else self.src_shape)

    def as_dict(self):
        return {"orig_shape": list(self.orig_shape),
                "orig_affine": np.asarray(self.orig_affine).tolist(),
                "native_spacing": list(self.native_spacing),
                "origin": [int(v) for v in self.origin],
                "roi_shape": list(self.roi_shape), "flip": bool(self.flip),
                "side": self.side,
                "src_shape": None if self.src_shape is None else list(self.src_shape)}

    @classmethod
    def from_dict(cls, d):
        return cls(orig_shape=tuple(d["orig_shape"]),
                   orig_affine=np.asarray(d["orig_affine"], dtype=np.float64),
                   native_spacing=tuple(d["native_spacing"]),
                   origin=tuple(int(v) for v in d["origin"]),
                   roi_shape=tuple(d["roi_shape"]), flip=bool(d["flip"]),
                   side=d.get("side", "?"),
                   src_shape=None if d.get("src_shape") is None
                   else tuple(d["src_shape"]))


def _src_dst(origin, roi_shape, orig_shape):
    """-> (source slices in the native grid, destination slices in the ROI)."""
    src, dst = [], []
    for o, r, n in zip(origin, roi_shape, orig_shape):
        s0, s1 = max(0, int(o)), min(int(n), int(o) + int(r))
        if s1 <= s0:
            raise ValueError(f"ROI at origin {tuple(origin)} size {tuple(roi_shape)} "
                             f"misses a volume of shape {tuple(orig_shape)}")
        src.append(slice(s0, s1))
        dst.append(slice(s0 - int(o), s1 - int(o)))
    return tuple(src), tuple(dst)


def origin_from_center(center, roi_shape):
    return tuple(int(round(c)) - r // 2 for c, r in zip(center, roi_shape))


def roi_voxels(spacing, roi_mm):
    """Native voxel count spanning `roi_mm` millimetres, per axis.

    A 96^3 crop is 48 mm only at the released spacing (0.5 x 0.488 x 0.488). On a
    0.8 mm acquisition the same crop spans 77 mm, so the network is shown anatomy
    at 0.6x the scale it was trained on -- measured to take vessel Dice from 0.875
    to 0.059 (`tools/task4_geom_stress.py`). Cropping a fixed number of
    MILLIMETRES and resampling to the network's tensor size removes the
    dependence on the acquisition grid.
    """
    return tuple(max(8, int(round(m / float(s)))) for m, s in zip(roi_mm, spacing))


def crop_roi(vol: Volume, center=None, roi=ROI, origin=None, flip=False,
             norm="volume", pct=None, side="?", roi_mm=None):
    """-> (img (1, *roi) float32 in [-1, 1], seg (*roi) uint8 or None, RoiTf).

    `norm="volume"` uses the whole-volume percentiles carried on `vol` (the
    pretraining-faithful choice); `norm="roi"` recomputes them inside the crop,
    which is invariant to how much air and neck the acquisition happened to
    include. Pass `pct` to force a mapping computed elsewhere -- training does
    this so a jittered sub-crop inherits its context's mapping instead of
    silently renormalizing itself. Out-of-volume voxels are filled with AIR = -1
    AFTER normalization, so padding can never move the percentiles.
    """
    if (center is None) == (origin is None):
        raise ValueError("pass exactly one of center= or origin=")
    # `src_vox` is what gets cut out of the native grid; `roi` is what the network
    # is handed. They are equal unless a physical ROI was requested.
    src_vox = tuple(roi) if roi_mm is None else roi_voxels(vol.spacing, roi_mm)
    origin = tuple(int(v) for v in (origin if origin is not None
                                    else origin_from_center(center, src_vox)))
    src, dst = _src_dst(origin, src_vox, vol.shape)

    raw = vol.img[src]
    if pct is None:
        pct = vol.vol_pct if norm == "volume" else _percentiles(raw)
    img = np.full(src_vox, AIR, dtype=np.float32)
    img[dst] = normalize(raw, pct)

    seg = None
    if vol.seg is not None:
        seg = np.zeros(src_vox, dtype=np.uint8)
        seg[dst] = vol.seg[src]

    if src_vox != tuple(roi):
        # Pad value AIR is already applied, so resampling can only interpolate
        # between real intensities and the same air the network saw in training.
        img = _resize(img, roi, "trilinear").astype(np.float32)
        if seg is not None:
            seg = _resize_labels(seg, roi)

    if flip:
        img = np.ascontiguousarray(img[::-1])
        if seg is not None:
            seg = np.ascontiguousarray(seg[::-1])

    tf = RoiTf(orig_shape=vol.shape, orig_affine=vol.affine, native_spacing=vol.spacing,
               origin=origin, roi_shape=tuple(roi), flip=bool(flip), side=side,
               src_shape=None if src_vox == tuple(roi) else src_vox)
    return img[None], seg, tf


def subcrop(img, seg, tf: RoiTf, roi=ROI, offset=(0, 0, 0), flip=False):
    """Take a smaller window out of an already-cropped ROI. -> (img, seg, RoiTf).

    `offset` is in UNFLIPPED ROI coordinates, i.e. the same frame as `tf.origin`,
    so composing crops is just addition. `flip` is applied last and XORs with any
    flip already recorded.
    """
    if tf.flip:
        raise ValueError("subcrop expects an unflipped context; flip at the end instead")
    off = tuple(int(v) for v in offset)
    if any(o < 0 or o + r > c for o, r, c in zip(off, roi, tf.roi_shape)):
        raise ValueError(f"offset {off} + roi {tuple(roi)} exceeds context {tf.roi_shape}")
    sl = tuple(slice(o, o + r) for o, r in zip(off, roi))

    out_img = img[(Ellipsis,) + sl]
    out_seg = None if seg is None else seg[sl]
    if flip:
        out_img = np.ascontiguousarray(out_img[..., ::-1, :, :])
        if out_seg is not None:
            out_seg = np.ascontiguousarray(out_seg[::-1])
    else:
        out_img = np.ascontiguousarray(out_img)
        if out_seg is not None:
            out_seg = np.ascontiguousarray(out_seg)

    new_tf = RoiTf(orig_shape=tf.orig_shape, orig_affine=tf.orig_affine,
                   native_spacing=tf.native_spacing,
                   origin=tuple(o + d for o, d in zip(tf.origin, off)),
                   roi_shape=tuple(roi), flip=bool(flip), side=tf.side)
    return out_img, out_seg, new_tf


def invert_roi(arr, tf: RoiTf, out=None):
    """ROI-space array -> native-grid array. Exact: un-flip, then paste.

    `arr` may be (..., *roi) so a per-class probability stack inverts in one call.
    Pass `out` to accumulate several ROIs (the two sides) into one volume; the
    merge is an element-wise maximum, because the two 48 mm ROIs overlap on the
    narrower heads and a sum would double-count the shared voxels.
    """
    a = np.asarray(arr)
    if tuple(a.shape[-3:]) != tuple(tf.roi_shape):
        raise ValueError(f"expected (..., {tf.roi_shape}), got {a.shape}")
    if tf.flip:
        a = a[..., ::-1, :, :]
    if tf.src_shape is not None and tuple(tf.src_shape) != tuple(tf.roi_shape):
        # Back to the acquisition grid. Trilinear on PROBABILITIES (never on the
        # argmax): downsampling a label map by nearest deletes most of a
        # 2-voxel-thick nerve, which is the same mistake `load_coarse` avoids.
        a = np.stack([_resize(c, tf.src_shape, "trilinear") for c in
                      a.reshape((-1,) + tuple(tf.roi_shape))], 0
                     ).reshape(a.shape[:-3] + tuple(tf.src_shape))
    src, dst = _src_dst(tf.origin, tf.src, tf.orig_shape)
    a = a[(Ellipsis,) + dst]

    if out is None:
        out = np.zeros(a.shape[:-3] + tuple(tf.orig_shape), dtype=np.float32)
    out[(Ellipsis,) + src] = np.maximum(out[(Ellipsis,) + src], a)
    return out


# --------------------------------------------------------------------------- #
# coarse whole-volume view (localizer)
# --------------------------------------------------------------------------- #
def _resize(a, out_shape, mode):
    t = torch.from_numpy(np.ascontiguousarray(a))[None, None].float()
    kw = {} if mode == "nearest" else {"align_corners": False}
    return F.interpolate(t, size=tuple(int(v) for v in out_shape), mode=mode, **kw)[0, 0].numpy()


def _resize_labels(seg, out_shape):
    """Resample a {0..N-1} label map by per-class trilinear + argmax."""
    oh = np.stack([_resize((seg == c).astype(np.float32), out_shape, "trilinear")
                   for c in range(N_CLASSES)], 0)
    return np.argmax(oh, axis=0).astype(np.uint8)


def load_coarse(vol: Volume, spacing=COARSE_SPACING, norm="volume"):
    """Whole volume at `spacing` mm -> (img (1, *shape), seg (*shape) uint8, scale).

    Labels are resampled PER CLASS with trilinear + 0.5, never nearest: at 1.5 mm a
    nearest-sampled nerve loses most of its voxels, and the localizer's target
    would then be biased toward the thicker vessel. `scale` maps native voxel
    indices to coarse ones (multiply).
    """
    out_shape = tuple(max(1, int(round(n * s / spacing))) for n, s in zip(vol.shape, vol.spacing))
    small = _resize(vol.img, out_shape, "trilinear")
    img = normalize(small, vol.vol_pct if norm == "volume" else _percentiles(small))
    seg = None
    if vol.seg is not None:
        seg = np.zeros(out_shape, dtype=np.uint8)
        for c in (1, 2):
            seg[_resize((vol.seg == c).astype(np.float32), out_shape, "trilinear") > 0.5] = c
    scale = np.array([o / n for o, n in zip(out_shape, vol.shape)], dtype=np.float64)
    return img[None], seg, scale


# --------------------------------------------------------------------------- #
# cached side-ROI dataset
# --------------------------------------------------------------------------- #
def _roi_key(rec, side, context, norm):
    return (f"{rec['subject']}_{rec['session']}_{side}_"
            + "x".join(str(int(v)) for v in context) + f"_{norm}")


def load_rois(rec, context=CONTEXT, norm="volume", cache_dir=CACHE, use_cache=True,
              vol=None):
    """-> list of {side, img, seg, tf} -- one CONTEXT crop per side, memoized on disk.

    Crops are cached UNFLIPPED. Left/right canonicalization is a `subcrop(flip=True)`
    at use time, not a property of the cache, so one cached array serves both the
    canonicalized and the raw experiment.
    """
    keys = {s: Path(cache_dir) / f"{_roi_key(rec, s, context, norm)}.npz" for s in ("R", "L")}
    if use_cache and all(p.is_file() for p in keys.values()):
        out = []
        for s, p in keys.items():
            z = np.load(p, allow_pickle=False)
            out.append({"side": s, "img": z["img"],
                        "seg": z["seg"] if "seg" in z.files else None,
                        "tf": RoiTf.from_dict(json.loads(str(z["tf"])))})
        return out

    vol = vol if vol is not None else load_native(rec)
    if vol.seg is None:
        raise ValueError(f"{rec['subject']} has no segmentation; use localize.py instead")
    centers = side_centers(vol.seg)
    out = []
    for s in ("R", "L"):
        img, seg, tf = crop_roi(vol, center=centers[s], roi=context, norm=norm, side=s)
        out.append({"side": s, "img": img, "seg": seg, "tf": tf})
        if use_cache:
            p = keys[s]
            p.parent.mkdir(parents=True, exist_ok=True)
            payload = {"img": img, "tf": np.array(json.dumps(tf.as_dict()))}
            if seg is not None:
                payload["seg"] = seg
            tmp = p.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **payload)
            os.replace(tmp, p)
    return out


def load_all_rois(recs=None, context=CONTEXT, norm="volume", cache_dir=CACHE,
                  use_cache=True, verbose=False):
    """-> (recs, entries) where entries[i] is a list of the two side dicts."""
    recs = recs if recs is not None else find_cases()
    entries = []
    for k, rec in enumerate(recs):
        entries.append(load_rois(rec, context, norm, cache_dir, use_cache))
        if verbose:
            print(f"  [{k + 1}/{len(recs)}] {rec['subject']}", flush=True)
    return recs, entries


def center_offset(context=CONTEXT, roi=ROI):
    """The offset that puts a `roi` window at the centre of a `context` window."""
    return tuple((c - r) // 2 for c, r in zip(context, roi))


# --------------------------------------------------------------------------- #
# analyses that back the docstring
# --------------------------------------------------------------------------- #
def label_semantics(root=ROOT, limit=None):
    """Print the geometry evidence that label 1 is the nerve and label 2 the vessel."""
    recs = find_cases(root)[:limit]
    acc = {k: {1: [], 2: []} for k in ("ncc", "lin", "elong", "thick", "sym", "rel")}
    axes = {1: [], 2: []}
    contact = []
    for rec in recs:
        full = np.asanyarray(nib.load(rec["seg"]).dataobj)
        idx = np.argwhere(full > 0)
        lo = np.maximum(idx.min(0) - 8, 0)
        hi = np.minimum(idx.max(0) + 9, full.shape)
        sl = tuple(slice(a, b) for a, b in zip(lo, hi))
        l = full[sl]
        img = np.asanyarray(nib.load(rec["t2"]).dataobj[sl], dtype=np.float32)
        sp = np.array(nib.load(rec["t2"]).header.get_zooms()[:3], dtype=float)
        mid = full.shape[0] / 2 - lo[0]
        xs = np.arange(l.shape[0])[:, None, None]

        u = l > 0
        shell = ndimage.binary_dilation(u, iterations=4) & ~ndimage.binary_dilation(u, iterations=1)
        csf = float(np.median(img[shell]))
        for lab in (1, 2):
            m = l == lab
            per = {k: [] for k in ("ncc", "lin", "elong", "thick")}
            for keep in (xs > mid, xs < mid):
                half = m & keep
                if half.sum() < 10:
                    continue
                _, n = ndimage.label(half)
                pts = np.argwhere(half) * sp
                pts = pts - pts.mean(0)
                ev, evec = np.linalg.eigh(np.cov(pts.T))
                v = evec[:, -1]
                ev = ev[::-1]
                per["ncc"].append(n)
                per["lin"].append(ev[0] / ev.sum())
                per["elong"].append(np.sqrt(ev[0] / max(ev[1], 1e-9)))
                length = np.ptp(pts @ v)
                per["thick"].append(2 * np.sqrt(half.sum() * np.prod(sp)
                                                / (np.pi * max(length, 1e-6))))
                axes[lab].append(np.abs(v))
            for k, vals in per.items():
                if vals:
                    acc[k][lab].append(float(np.mean(vals)))
            iR, iL = np.argwhere(m & (xs > mid)), np.argwhere(m & (xs < mid))
            if len(iR) and len(iL):
                Rm = iR.mean(0).copy()
                Rm[0] = 2 * mid - Rm[0]
                acc["sym"][lab].append(float(np.linalg.norm((Rm - iL.mean(0)) * sp)))
            acc["rel"][lab].append(float(np.median(img[m])) / csf)
        contact.append(float((ndimage.binary_dilation(l == 1, iterations=2) & (l == 2)).sum())
                       / max((l == 2).sum(), 1))

    names = {"ncc": "components per side", "lin": "PCA linearity l1/sum",
             "elong": "elongation sqrt(l1/l2)", "thick": "thickness proxy (mm)",
             "sym": "L-R mirror asymmetry (mm)", "rel": "intensity / local CSF"}
    print(f"{'metric':30s} {'label 1 (nerve)':>20s} {'label 2 (vessel)':>20s}")
    for k, name in names.items():
        a, b = np.array(acc[k][1]), np.array(acc[k][2])
        print(f"{name:30s} {a.mean():10.3f} +-{a.std():6.3f} {b.mean():10.3f} +-{b.std():6.3f}")
    print(f"{'principal axis |R|,|A|,|S|':30s} "
          f"{np.round(np.stack(axes[1]).mean(0), 2)}          {np.round(np.stack(axes[2]).mean(0), 2)}")
    c = np.array(contact)
    print(f"\nneurovascular contact (vessel within 1 mm of nerve): {(c > 0).sum()}/{len(c)} cases")
    print("=> label 1 is one straight thin tube per side, running antero-posteriorly,\n"
          "   brighter than label 2 and more mirror-symmetric: the cisternal trigeminal\n"
          "   nerve. label 2 is thicker, branchier, darker and asymmetric: the vessel.")


def _selftest(roi=ROI, context=CONTEXT, norm="volume", use_cache=True, limit=None,
              jitter=8, seed=0):
    """Verify the crop path is EXACTLY invertible and that the ROI holds the target.

    Both the centred ROI and a randomly JITTERED, FLIPPED one are checked, because
    those are the two windows training and inference actually use, and a bug in the
    offset arithmetic would show up in only one of them.
    """
    rng = np.random.default_rng(seed)
    recs = find_cases()[:limit]
    print(f"{len(recs)} cases | context {context} | roi {roi} | norm={norm} | "
          f"jitter +-{jitter} vox\n")
    print(f"{'sub':8s} {'nerve_mm3':>9s} {'vess_mm3':>9s} {'ext_R(mm)':>22s} "
          f"{'cap1':>6s} {'inv1':>6s} {'cap2':>6s} {'inv2':>6s} {'jcap1':>6s} {'jcap2':>6s}")

    caps = {1: [], 2: []}
    invs = {1: [], 2: []}
    jcaps = {1: [], 2: []}
    exts = []
    base = center_offset(context, roi)

    for rec in recs:
        vol = load_native(rec)
        vox = float(np.prod(vol.spacing))
        entries = load_rois(rec, context=context, norm=norm, use_cache=use_cache, vol=vol)

        centers = side_centers(vol.seg)
        pts = np.argwhere(vol.seg > 0)
        which = np.argmin(((pts[:, None, :] - np.array([centers["R"], centers["L"]])[None]) ** 2
                           ).sum(-1), axis=1)
        ext = (np.ptp(pts[which == 0], axis=0) + 1) * np.array(vol.spacing)
        exts.append(ext)

        # centred (validation/inference) and jittered+flipped (training) windows
        centred = [subcrop(e["img"], e["seg"], e["tf"], roi, base) for e in entries]
        jittered = [subcrop(e["img"], e["seg"], e["tf"], roi,
                            tuple(int(np.clip(b + rng.integers(-jitter, jitter + 1), 0, c - r))
                                  for b, c, r in zip(base, context, roi)),
                            flip=bool(rng.integers(2)))
                    for e in entries]

        row = [rec["subject"], f"{(vol.seg == 1).sum() * vox:9.0f}",
               f"{(vol.seg == 2).sum() * vox:9.0f}",
               f"{np.array2string(ext, precision=1, floatmode='fixed'):>22s}"]
        for c in (1, 2):
            gt = vol.seg == c
            # Capture is measured on the UNION of the two pasted ROIs, not the sum of
            # their voxel counts: the 48 mm windows overlap on the narrower heads, and
            # summing counts the shared voxels twice (which is how this first read
            # 1.0006 -- an impossible capture -- rather than 1.000).
            back = None
            for _, sg, tf in centred:
                back = invert_roi((sg == c).astype(np.float32), tf, out=back)
            back = back > 0.5
            caps[c].append(int((back & gt).sum()) / max(int(gt.sum()), 1))
            invs[c].append(2 * int((back & gt).sum()) / max(int(back.sum()) + int(gt.sum()), 1))

            jback = None
            for _, sg, tf in jittered:
                jback = invert_roi((sg == c).astype(np.float32), tf, out=jback)
            jcaps[c].append(int(((jback > 0.5) & gt).sum()) / max(int(gt.sum()), 1))
            row += [f"{caps[c][-1]:6.3f}", f"{invs[c][-1]:6.3f}"]
        row += [f"{jcaps[1][-1]:6.3f}", f"{jcaps[2][-1]:6.3f}"]
        print(" ".join(row))

    print()
    for c in (1, 2):
        cap, inv, jc = np.array(caps[c]), np.array(invs[c]), np.array(jcaps[c])
        print(f"{CLASSES[c-1]:7s} centred capture {cap.mean():.4f} (min {cap.min():.4f})  "
              f"round-trip Dice {inv.mean():.4f} (min {inv.min():.4f})  "
              f"jittered+flipped capture {jc.mean():.4f} (min {jc.min():.4f})")
    ext = np.stack(exts)
    print(f"\nper-side target extent (mm): mean {np.round(ext.mean(0), 1)}  "
          f"max {np.round(ext.max(0), 1)}   (ROI is "
          f"{np.round(np.array(roi) * np.array(load_native(recs[0]).spacing), 1)} mm)")

    bad = [c for c in (1, 2) if np.min(invs[c]) < 0.9999]
    if bad:
        raise SystemExit(f"crop path is NOT exactly invertible for class(es) {bad} -- "
                         "impossible without a resample; fix before training")
    if min(np.min(caps[1]), np.min(caps[2])) < 0.9999:
        raise SystemExit(f"centred ROIs do not contain the whole target on some case; "
                         f"enlarge ROI (current {roi})")
    print("\nOK: crop path exactly invertible, centred ROIs capture 100% of both classes.")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--semantics", action="store_true")
    ap.add_argument("--roi", type=int, nargs=3, default=list(ROI))
    ap.add_argument("--context", type=int, nargs=3, default=list(CONTEXT))
    ap.add_argument("--norm", choices=("volume", "roi"), default="volume")
    ap.add_argument("--no_cache", dest="cache", action="store_false", default=True)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    if a.semantics:
        label_semantics(limit=a.limit)
    elif a.selftest:
        _selftest(tuple(a.roi), tuple(a.context), a.norm, a.cache, a.limit)
    else:
        for r in find_cases():
            print(r["subject"], r["session"], "seg" if r["seg"] else "NO SEG")

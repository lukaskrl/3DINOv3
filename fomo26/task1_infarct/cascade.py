"""Candidate-ROI cascade: propose at full resolution, classify at high resolution.

Measured motivation (see `candidates.py` and `diagnose.py`):

  * At 1 mm the ViT's patch receptive field is 16 mm of anatomy, so a 4.5 mm lesion
    is ~2% of any token's input. Empirically the model's probability INSIDE all five
    sub-350 mm^3 lesions is exactly 0.000 -- they are not missed, they are
    unrepresentable.
  * Halving the spacing halves the receptive field, but running the whole brain at
    0.5 mm costs ~8x and running it at genuinely lesion-matched resolution (~0.4 mm,
    stride 4) costs ~48x. Neither fits.
  * The learning-free mismatch map, however, PROPOSES every small lesion -- just not
    at rank 1 (ranks 3, 6, 18, 32). recall@20 within 5 mm is 11/13, recall@50 is 12/13.

So: spend the expensive high-resolution ViT only on ~20 proposals per case instead of
the whole brain. That is ~1.7x the current compute for HALF the receptive field,
because 95% of the brain is obviously normal and does not need a transformer.

Two consequences worth stating plainly:

  * The detection problem becomes a candidate-classification problem. Negatives also
    generate ~140 proposals each, all of which must be rejected, and the case score is
    a max over proposals -- so the per-proposal false-positive rate is now the thing
    that matters.
  * Training gets strictly better. Instead of random 96^3 crops that are almost always
    empty, every training sample is a location that already looks like restricted
    diffusion, so the negatives are HARD negatives. With 21 cases that is a far more
    informative gradient than air and normal white matter.

At TRAINING time we additionally seed ground-truth-centred ROIs, because two positives
(sub-01 at rank 32, sub-09 at rank 133) fall outside any practical top-N and would
otherwise contribute no positive sample at all. That is standard practice for
detection cascades and is not leakage: it changes which windows we learn from, never
what the model sees at inference.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from fomo26.task1_infarct.candidates import local_maxima
from fomo26.task1_infarct.physics import mismatch_map

# 0.5 x 0.5 mm in plane recovers native detail (scans are 0.44-0.9 mm and we were
# throwing it away at 1 mm); 1.0 mm through plane, because slices are 5.2-7.2 mm thick
# and upsampling that axis further only interpolates -- it manufactures no information.
SPACING = (0.5, 0.5, 1.0)
# 96 x 96 x 48 voxels = a 48 mm cube of anatomy -> an 11 x 11 x 5 token grid (605
# tokens/modality), CHEAPER per window than the 1331 we spend now at 1 mm.
ROI = (96, 96, 48)


# Defaults reproduce every run up to open_v6_gentle. Kept in ONE place because the
# proposer defines the negative training ROIs (build_rois -> propose), so a model
# trained against one map and evaluated against another is a silent train/test
# mismatch rather than a tuning choice -- the same bug family as the two score-squash
# bugs. `proposer_kw` reads the identical `prop_*` keys out of train args and out of
# the container's meta.json, so the three call paths cannot drift.
PROPOSER = {"erode_mm": 3.0, "smooth_mm": 2.0, "w_flair": 0.0}


def proposer_kw(src):
    """-> {erode_mm, smooth_mm, w_flair} from a train-args or container-meta dict."""
    src = src or {}
    return {k: float(src.get(f"prop_{k}", v)) for k, v in PROPOSER.items()}


def propose(case, n=20, min_sep_mm=8.0, erode_mm=3.0, smooth_mm=2.0, w_flair=0.0):
    """Top-`n` non-maximum-suppressed peaks of the DWI/ADC mismatch map -> (n, 3) coords.

    Uses no labels, so it is identical at train and inference time.
    """
    score, mask = mismatch_map(case, erode_mm, smooth_mm, w_flair)
    coords, vals = local_maxima(score, mask, case.spacing, min_sep_mm)
    return coords[:n], vals[:n]


def extract(case, center, roi=ROI, zoom=1):
    """Center-crop (zero-padded) -> (images (M, *out), seg (*out) float32).

    `zoom` > 1 upsamples the two IN-PLANE axes after cropping, so the network sees the
    same anatomy on a finer grid. The patch embed is a fixed 16^3 conv, so its receptive
    field is `16 x spacing` of ANATOMY -- zooming shrinks that without touching a single
    weight, moving a small lesion into the scale band the pretrained filters have
    features for. It adds no information (below ~0.44 mm native in-plane it is pure
    interpolation); it changes the SCALE RATIO, which is what the patch size cares about.

    In-plane only: slices are 5.2-7.2 mm thick and already interpolated 6-12x at 1 mm,
    so refining that axis further would only blur it more.

    Cropping at base spacing and then zooming (instead of caching a finer volume) keeps
    the token count fixed: (64,64,32) zoomed 2x gives the same 675 tokens as (96,96,48)
    unzoomed, at HALF the receptive field and no extra compute.
    """
    img = np.zeros((case.images.shape[0], *roi), dtype=np.float32)
    seg = np.zeros(roi, dtype=np.float32)
    src, dst = [], []
    for ax in range(3):
        lo = int(center[ax]) - roi[ax] // 2
        s0, s1 = max(0, lo), min(case.images.shape[ax + 1], lo + roi[ax])
        src.append(slice(s0, s1))
        dst.append(slice(s0 - lo, s0 - lo + (s1 - s0)))
    img[(slice(None), *dst)] = case.images[(slice(None), *src)]
    if case.seg is not None:
        seg[tuple(dst)] = case.seg[tuple(src)].astype(np.float32)

    if zoom and zoom > 1:
        import torch
        import torch.nn.functional as F
        out = (roi[0] * zoom, roi[1] * zoom, roi[2])
        img = F.interpolate(torch.from_numpy(img)[None], size=out, mode="trilinear",
                            align_corners=False)[0].numpy()
        seg = F.interpolate(torch.from_numpy(seg)[None, None].float(), size=out,
                            mode="nearest")[0, 0].numpy()
    return img, seg


def build_rois(case, case_idx, n_candidates=20, roi=ROI, add_gt=True, gt_jitter=None,
               rng=None, **propose_kw):
    """-> list of {case_idx, center, positive} for one case.

    `positive` means the extracted window actually contains lesion voxels, which is
    what the segmentation loss can learn from -- not merely "the proposal was near
    the lesion".
    """
    coords, _ = propose(case, n_candidates, **propose_kw)
    out = [{"case_idx": case_idx, "center": tuple(int(v) for v in c), "positive": False,
            "source": "proposal"} for c in coords]

    if add_gt and case.seg is not None and case.seg.sum() > 0:
        rng = rng or np.random.default_rng(0)
        lab, n = ndimage.label(case.seg > 0)
        # one seeded window per GT component, so multi-focal cases are all represented
        for i in range(1, n + 1):
            idx = np.argwhere(lab == i)
            c = idx[rng.integers(len(idx))]
            if gt_jitter is not None:
                c = [int(np.clip(v + rng.integers(-j, j + 1), 0, s - 1))
                     for v, j, s in zip(c, gt_jitter, case.shape)]
            out.append({"case_idx": case_idx, "center": tuple(int(v) for v in c),
                        "positive": True, "source": "gt"})

    for r in out:
        if case.seg is not None:
            _, seg = extract(case, r["center"], roi)
            r["positive"] = bool(seg.sum() > 0)
    return out


def case_score(roi_scores):
    """Proposals -> one scalar per case.

    A max: the case is positive if ANY window contains a lesion. This is also why the
    per-proposal false-positive rate dominates -- with ~20 windows per case, a rejection
    rate that looks fine per window compounds across the whole set.
    """
    return float(np.max(roi_scores)) if len(roi_scores) else 0.0

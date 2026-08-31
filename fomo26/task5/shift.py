"""Simulated test-time domain shift, used for model *selection*.

Clean cross-validation on the finetuning set answers a question nobody is
scoring: how well does this pipeline separate Canadian pediatric JPEG exports of
healthy children from ones of children with polymicrogyria. The scored question
is how well it separates Danish clinical T1 of epilepsy patients with and
without polymicrogyria. The two differ in at least five measurable ways, and each
one is simulated here so a candidate can be ranked on the question we actually
care about.

The direction matters and is easy to get backwards. The usual instinct is to add
artefacts to training data so the model becomes robust to them. Here the
artefacts are in the *training* data and absent at test:

| property | finetune (ours) | validation/test |
| --- | --- | --- |
| source | 8-bit JPEG slice exports, PACS window/level applied | clinical NIfTI |
| slice consistency | per-slice window drift, visible banding | consistent 3D volume |
| resolution | 0.43-0.77 mm in-plane, 0.7-1.2 mm through | unknown; routine T1 is often thick-slice |
| face | present in cases, cropped in controls | removed by pydeface 2.0.2 |
| age | under 18 | over 1, mostly adult |
| negatives | healthy children | epilepsy patients *without* polymicrogyria |

So the shifts below degrade a held-out fold toward the test distribution, and a
candidate is selected on how little it loses. `abnormal_not_pmg` is the odd one
out and the most important: it tests whether a model has learned
"polymicrogyria" or merely "something is wrong with this brain", which is the
failure that turns a good cross-validation into a 0.5 leaderboard entry.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

RNG = np.random.default_rng(0)


def thick_slice(vol, mm=4.0, axis=1, spacing=1.0):
    """Blur and re-sample along one axis to mimic a 2D thick-slice acquisition.

    Routine clinical T1 is frequently acquired at 3-5 mm slices, and the
    grey-white junction sign -- the one polymicrogyria is most reliably read from
    -- degrades to plain blurring at that thickness. If a candidate collapses
    here, it has been reading a resolution the test set may not have.
    """
    vol = np.asarray(vol, np.float32)
    sigma = max(mm / spacing, 1.0) / 2.355 * 2.0
    s = [0.0, 0.0, 0.0]
    s[axis] = sigma
    blur = ndi.gaussian_filter(vol, s)
    step = max(int(round(mm / spacing)), 1)
    idx = np.arange(0, vol.shape[axis], step)
    low = np.take(blur, idx, axis=axis)
    zoom = [1.0, 1.0, 1.0]
    zoom[axis] = vol.shape[axis] / low.shape[axis]
    out = ndi.zoom(low, zoom, order=1, prefilter=False)
    return _fit(out, vol.shape)


def bias_field(vol, mask=None, strength=0.25, scale_mm=60.0, rng=RNG):
    """Smooth multiplicative field -- the vendor/coil difference we cannot see."""
    vol = np.asarray(vol, np.float32)
    small = rng.normal(size=[max(s // int(scale_mm), 2) for s in vol.shape])
    field = ndi.zoom(small, [a / b for a, b in zip(vol.shape, small.shape)], order=3)
    field = _fit(field, vol.shape)
    field = 1.0 + strength * (field - field.mean()) / (field.std() + 1e-6)
    return (vol * field).astype(np.float32)


def gamma(vol, g=1.3, mask=None):
    """Monotone contrast change, the thing histogram standardization should absorb."""
    vol = np.asarray(vol, np.float32)
    lo, hi = float(np.percentile(vol, 1)), float(np.percentile(vol, 99))
    if hi <= lo:
        return vol
    t = np.clip((vol - lo) / (hi - lo), 0, 1)
    return (lo + (hi - lo) * t ** g).astype(np.float32)


def noise(vol, sigma=0.03, rng=RNG):
    return (np.asarray(vol, np.float32) + rng.normal(0, sigma, vol.shape)).astype(np.float32)


def smooth_jpeg(vol, sigma=0.7):
    """Remove the 8-bit/JPEG high-frequency signature present only in training."""
    return ndi.gaussian_filter(np.asarray(vol, np.float32), sigma)


def deface(vol, mask, margin_mm=8.0):
    """Zero everything anterior-inferior to the brain, mimicking pydeface 2.0.2.

    The validation and test volumes are defaced; ours are not. Within the
    canonical box most of the face is already outside the crop, so this is a
    small change -- which is itself worth knowing, and is why it is measured
    rather than assumed.
    """
    vol = np.asarray(vol, np.float32).copy()
    idx = np.argwhere(mask)
    if idx.size == 0:
        return vol
    ap_front = idx[:, 1].max()
    si_bottom = idx[:, 2].min()
    m = int(round(margin_mm))
    kill = np.zeros(vol.shape, bool)
    kill[:, ap_front + m:, :] = True
    kill[:, :, :max(si_bottom - m, 0)] = True
    kill &= ~mask
    vol[kill] = 0.0
    return vol


def abnormal_not_pmg(vol, mask, rng=RNG, n=3, radius_mm=(6, 14)):
    """Inject focal non-polymicrogyria abnormality into a control.

    The single most important simulation on this page. Our negatives are healthy
    children; the scored negatives are epilepsy patients, who carry focal cortical
    dysplasia, hippocampal sclerosis, gliosis, tumours and post-surgical change. A
    model that learned "this brain is abnormal" rather than "this cortex is
    overfolded" separates our classes beautifully and scores ~0.5 against theirs.

    The test: a control with lesions injected should NOT move toward the
    polymicrogyria class. If it does, the model is reading abnormality.
    """
    vol = np.asarray(vol, np.float32).copy()
    idx = np.argwhere(mask)
    if idx.size == 0:
        return vol
    lo, hi = float(np.percentile(vol[mask], 20)), float(np.percentile(vol[mask], 80))
    gx, gy, gz = np.mgrid[0:vol.shape[0], 0:vol.shape[1], 0:vol.shape[2]]
    for _ in range(n):
        c = idx[rng.integers(len(idx))]
        r = rng.uniform(*radius_mm)
        d2 = (gx - c[0]) ** 2 + (gy - c[1]) ** 2 + (gz - c[2]) ** 2
        blob = d2 < r * r
        if not blob.any():
            continue
        target = lo if rng.random() < 0.5 else hi
        w = np.exp(-d2 / (2 * (r / 2) ** 2))
        vol = vol * (1 - w) + target * w
    return vol.astype(np.float32)


PRESETS = {
    "clean": [],
    "thick3": [("thick_slice", dict(mm=3.0))],
    "thick5": [("thick_slice", dict(mm=5.0))],
    "vendor": [("bias_field", dict(strength=0.30)), ("gamma", dict(g=1.35)),
               ("noise", dict(sigma=0.03))],
    "dejpeg": [("smooth_jpeg", dict(sigma=0.8))],
    "defaced": [("deface", {})],
    # Everything at once, the honest worst case.
    "clinical": [("thick_slice", dict(mm=4.0)), ("bias_field", dict(strength=0.25)),
                 ("gamma", dict(g=1.25)), ("noise", dict(sigma=0.02)),
                 ("deface", {})],
}

_NEEDS_MASK = {"deface", "abnormal_not_pmg", "bias_field"}


def apply_preset(vol, mask, preset, rng=None):
    """Apply a named chain of degradations to one canonical volume."""
    fns = dict(thick_slice=thick_slice, bias_field=bias_field, gamma=gamma,
               noise=noise, smooth_jpeg=smooth_jpeg, deface=deface,
               abnormal_not_pmg=abnormal_not_pmg)
    out = np.asarray(vol, np.float32)
    for name, kw in PRESETS[preset]:
        kw = dict(kw)
        if name in _NEEDS_MASK:
            kw["mask"] = mask
        if rng is not None and name in ("bias_field", "noise", "abnormal_not_pmg"):
            kw["rng"] = rng
        out = fns[name](out, **kw)
    return out


def restandardize(vol, mask):
    """Re-apply the canonical intensity standardization after a degradation.

    A shifted volume must go through the same normalization the container would
    apply to it, or the comparison measures the normalization rather than the
    shift.
    """
    from fomo26.task5.canon import histogram_standardize
    return histogram_standardize(vol, mask)


def _fit(a, shape):
    out = np.zeros(shape, a.dtype)
    sl = tuple(slice(0, min(s, t)) for s, t in zip(a.shape, shape))
    out[sl] = a[sl]
    return out

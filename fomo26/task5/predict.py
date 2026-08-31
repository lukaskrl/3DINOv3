#!/usr/bin/env python3
"""FOMO26 Task 5 container entrypoint.

    apptainer run --nv container.sif --t1 /input/t1.nii.gz --output /output/output.txt

Writes a single float in [0, 1]: the probability that the scan shows
polymicrogyria. AUROC is rank-only, so the value needs no calibration -- but the
validator *does* range-check it (unlike task 3), so it is clipped.

Failure policy: never raise. The validator's sample input for a classification
task is a small synthetic volume with no head in it, and a crash is scored at the
worst possible value on every test case, whereas 0.5 is scored at chance. Every
stage is therefore wrapped, and any failure falls through to `FALLBACK`.
"""
from __future__ import annotations

import argparse
import sys
import traceback

FALLBACK = 0.5

# Plausibility guards on the brain mask.
#
# The validator's classification fixture is a small synthetic noise volume with no
# head in it. deepbet dutifully returns *a* mask -- on a 32x32x16 cube, a few
# thousand noise voxels clear any size floor -- and the pipeline then computes
# morphometry on nonsense and emits a confident 1.0. Not crashing is not the same
# as behaving: an unusual real volume that defeats the mask would get the same
# confident wrong answer on a scored case.
#
# So the mask has to look like a brain before its features are trusted. The range
# is deliberately generous: 300-2500 mL spans a small child to a large adult with
# room to spare, and the point is to catch "this is not a head", not to
# second-guess anatomy. Anything outside it returns chance.
MIN_BRAIN_ML = 300.0
MAX_BRAIN_ML = 2500.0
MAX_EMPTY_FRAC = 0.35        # more than a third of the box mirror-filled = not a head
MIN_IN_BOX_FRAC = 0.35       # most of the brain should land inside the box


def _log(msg):
    print(f"[task5] {msg}", file=sys.stderr, flush=True)


def predict_one(path, bundle, masker=None, backbone=None, device="cuda:0"):
    """NIfTI path -> probability in [0, 1]."""
    import numpy as np
    import nibabel as nib

    from fomo26.task5.canon import canonicalize

    img = nib.as_closest_canonical(nib.load(str(path)))
    arr = np.asanyarray(img.dataobj, dtype=np.float32)
    while arr.ndim > 3:
        arr = arr[..., 0]
    spacing = tuple(float(v) for v in img.header.get_zooms()[:3])
    _log(f"input {arr.shape} spacing {tuple(round(s, 3) for s in spacing)}")

    vol, info, mask = canonicalize(arr, spacing, masker=masker)
    if info.failed or mask.sum() < 1000:
        _log(f"canonicalization failed ({info.notes}); returning {FALLBACK}")
        return FALLBACK
    _log(f"brain {info.brain_vol_ml:.0f} mL, mask source {info.source}, "
         f"empty {info.empty_frac:.3f}, in-box {info.in_box_frac:.3f}")

    reasons = []
    if not (MIN_BRAIN_ML <= info.brain_vol_ml <= MAX_BRAIN_ML):
        reasons.append(f"brain volume {info.brain_vol_ml:.0f} mL outside "
                       f"[{MIN_BRAIN_ML:.0f}, {MAX_BRAIN_ML:.0f}]")
    if info.empty_frac > MAX_EMPTY_FRAC:
        reasons.append(f"{info.empty_frac:.2f} of the box has no source data")
    if info.in_box_frac < MIN_IN_BOX_FRAC:
        reasons.append(f"only {info.in_box_frac:.2f} of the brain is inside the box")
    if reasons:
        _log("input does not look like a brain (" + "; ".join(reasons) +
             f"); returning {FALLBACK}")
        return FALLBACK

    feats = {}
    if "morph" in bundle["members"]:
        from fomo26.task5.morphometry import features as morph_features
        feats["morph"] = _vectorize(morph_features(vol, mask), bundle["morph_names"])
    if "deep" in bundle["members"]:
        from fomo26.task5.extract import cortex_mask, features_from_volume
        ribbon = cortex_mask(vol, mask)
        feats["deep"] = features_from_volume(backbone, vol, ribbon, device,
                                             stride=bundle["stride"], tap=bundle["tap"])

    acq = None
    if bundle.get("residualized"):
        # The same acquisition covariates the model was made orthogonal to, from
        # this case. Computed on the canonical volume so the columns mean exactly
        # what they meant at fit time.
        from fomo26.task5.audit import geometry_features
        gf = geometry_features(vol, (bundle.get("out_mm", 1.0),) * 3, mask=mask)
        acq = _vectorize(gf, bundle["acq_names"]).reshape(1, -1)

    scores = []
    for name in bundle["members"]:
        clf = bundle["models"][name]
        x = feats[name].reshape(1, -1)
        if acq is not None:
            scores.append(float(clf.predict_proba(x, acq)[0, 1]))
        elif bundle.get("score_space") == "decision":
            # Same space the stored out-of-fold distribution is in. See `aug_oof`.
            scores.append(float(clf.decision_function(x)[0]))
        else:
            scores.append(float(clf.predict_proba(x)[0, 1]))
        _log(f"member {name}: {scores[-1]:.4f}")

    # Blend on PERCENTILE, not on probability.
    #
    # The two members' probabilities live on different scales -- 77 morphometric
    # features against 30240 pooled token features -- and the cross-validated
    # gain was measured on ranks. A rank is undefined for a single test case, so
    # each member's score is mapped through the empirical CDF of its own
    # out-of-fold distribution, which reproduces the rank-average for one unseen
    # subject. Averaging the raw probabilities instead would silently let
    # whichever member happens to be more confident dominate the ordering.
    oof = bundle.get("oof_by_member") or {}
    if len(scores) > 1 and all(n in oof for n in bundle["members"]):
        from fomo26.task5.blend import percentile_of
        # Weights are keyed BY NAME, never by position. Deriving them from
        # `members[0]` / `members[1]` would silently swap the two members if the
        # bundle's member order ever changed, and the result would still look
        # like a valid probability.
        wts = bundle.get("blend_weights")
        if not wts:
            w = float(bundle.get("blend_w", 0.5))
            wts = {"morph": 1.0 - w, "deep": w}
        missing = [n for n in bundle["members"] if n not in wts]
        if missing:
            raise KeyError(f"bundle has no blend weight for {missing}")
        p = 0.0
        for name, sc in zip(bundle["members"], scores):
            q = float(percentile_of(oof[name], sc))
            _log(f"member {name}: percentile {q:.4f} (weight {wts[name]:.2f})")
            p += wts[name] * q
    else:
        p = float(np.mean(scores))
    return float(min(max(p, 0.0), 1.0))


def _vectorize(d, names):
    import numpy as np
    return np.nan_to_num(np.array([d.get(n, 0.0) for n in names], float),
                         nan=0.0, posinf=0.0, neginf=0.0)


def load_bundle(path):
    import joblib
    return joblib.load(path)


def _backbone_paths(bundle_path, bundle):
    """Prefer the copies staged NEXT TO the bundle over the paths baked into it.

    `spec.py` records absolute host paths, and `package.py` copies the config and
    checkpoint into the same directory as `bundle.joblib`. Inside the container
    the recorded paths do not exist, so following them would fail the backbone
    load and return the fallback for every single case -- a silent 0.5 across the
    board, which scores exactly chance and looks like a weak model rather than a
    broken one. Resolving siblings of the bundle works in the container and in a
    staged local tree alike.
    """
    import os
    d = os.path.dirname(os.path.abspath(bundle_path))
    cfg = os.path.join(d, "config.yaml")
    ckpt = os.path.join(d, "backbone.pth")
    return (cfg if os.path.exists(cfg) else bundle["config"],
            ckpt if os.path.exists(ckpt) else bundle["ckpt"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--t1", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--bundle", default="/app/model/bundle.joblib")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    p = FALLBACK
    try:
        import torch
        device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        bundle = load_bundle(args.bundle)
        from fomo26.task5.canon import BrainMasker
        masker = BrainMasker(no_gpu=(device == "cpu"))
        backbone = None
        if "deep" in bundle["members"]:
            from fomo26.task5.extract import load_backbone_for_eval
            cfg, ckpt = _backbone_paths(args.bundle, bundle)
            _log(f"backbone config={cfg} ckpt={ckpt}")
            backbone = load_backbone_for_eval(device, cfg, ckpt)
        p = predict_one(args.t1, bundle, masker=masker, backbone=backbone, device=device)
    except Exception:
        traceback.print_exc(file=sys.stderr)
        _log(f"unhandled failure; returning {FALLBACK}")
        p = FALLBACK

    try:
        with open(args.output, "w") as f:
            f.write(f"{p:.6f}\n")
    except Exception:
        traceback.print_exc(file=sys.stderr)
        return 1
    _log(f"wrote {p:.6f} -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

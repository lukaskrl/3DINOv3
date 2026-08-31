#!/usr/bin/env python
"""FOMO26 Task 4 container entrypoint -- trigeminal nerve/vessel segmentation.

Challenge contract (verified against github.com/fomo26/container-validator,
`container_validator/tasks.py::TASKS["task4"]` and the `multiclass_segmentation_nifti`
suite):

    python predict.py --t2 T2.nii.gz --output OUT.nii.gz

The validator checks, and each of these is easy to violate:

  * output loads as a NIfTI with a finite, non-degenerate affine;
  * output is 3D and its shape EQUALS one of the input shapes;
  * output is integer-valued (or float holding exact integers);
  * labels lie in [0, 2].

Note what is NOT checked: nothing requires labels 1 and 2 to be present. An
all-zero mask therefore PASSES validation and scores zero, which is the opposite
of Task 2's binary suite where an empty mask failed outright. So the empty-mask
failure mode here is silent, and `--min_voxels` guarantees each class is emitted.

Two things this entrypoint must survive that the training path never sees:

  * **A volume with no head in it.** The validator's own sample case is a
    32x32x16 synthetic block at 1 mm with an identity affine. Every localizer
    here therefore degrades to "centre of the volume" rather than raising, and
    every crop is clamped to the volume bounds.
  * **An unknown FOV.** The finetuning cohort is whole-head 3D T2w; the test
    cohort is a Johns Hopkins CISS of unknown coverage. `--norm roi` recomputes
    the intensity mapping inside the ROI so a slab acquisition does not shift the
    backbone's input distribution.

Nothing is resampled anywhere: the ROI is a pure crop on the native grid and
`invert_roi` pastes it back exactly, so the output lands on the reference grid by
construction rather than by a rounding that happens to agree.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

_APP = Path(__file__).resolve().parent
for p in (_APP, _APP.parent, _APP.parent.parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from fomo26.task4_trigeminal.data import (CONTEXT, N_CLASSES, ROI, Volume,  # noqa: E402
                                          _percentiles, crop_roi, invert_roi,
                                          load_native, roi_voxels)
from fomo26.task4_trigeminal.model import build_net, load_slim                # noqa: E402


def as_label_image(mask, ref):
    """Integer label map -> NIfTI on the reference geometry, guaranteed to read back exact.

    The reference header supplies the affine, but NOT its dtype or intensity
    scaling: a clinical T2w commonly carries scl_slope/scl_inter, and inheriting
    those would make the labels read back as {0, slope, 2*slope} -- which fails
    `check_output_labels_in_range` after the container has already reported
    success.
    """
    hdr = ref.header.copy()
    hdr.set_data_dtype(np.uint8)
    try:
        hdr.set_slope_inter(1.0, 0.0)
    except (AttributeError, ValueError):
        pass
    return nib.Nifti1Image(mask.astype(np.uint8), ref.affine, hdr)


def to_ras(im):
    """NIfTI -> (RAS image array, RAS affine, inverse orientation transform).

    NOTHING ELSE IN THIS PIPELINE LOOKS AT THE AFFINE. `locate()` places ROIs by
    voxel arithmetic on (R, A, S) millimetre offsets, the canonicalization flip
    mirrors AXIS 0 because that is left-right in a RAS volume, and `side_centers`
    says so in its docstring. All 40 released cases are stored RAS with identical
    geometry, so training never had to care -- but they come from one Philips
    protocol at one hospital, and the test cohort is Siemens CISS from another.
    A volume stored LAS or LPS, or with a transposed axis order, would send the
    anchor offsets in the wrong directions and mirror the wrong axis: not a domain
    gap, a near-total failure that would be easy to misread as one.

    Reorienting is exact and lossless, which is why it is the right fix rather than
    training with flip augmentation -- flips would buy invariance by destroying the
    orientation prior (the nerve runs pons -> Meckel's cave, a direction) that makes
    this task tractable in the first place.

    The returned transform inverts the reorientation, because the output must be
    written on the INPUT's array layout: a transposed mask fails
    `check_output_shape_matches_any_input` and invalidates the submission.
    """
    src = nib.orientations.io_orientation(im.affine)
    ras = nib.orientations.axcodes2ornt(("R", "A", "S"))
    fwd = nib.orientations.ornt_transform(src, ras)
    arr = np.asanyarray(im.dataobj, dtype=np.float32)
    while arr.ndim > 3:
        arr = arr[..., 0]
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if np.array_equal(fwd, nib.orientations.ornt_transform(src, src)):
        return arr, im.affine, None                      # already RAS: no-op
    ras_arr = nib.orientations.apply_orientation(arr, fwd)
    ras_aff = im.affine @ nib.orientations.inv_ornt_aff(fwd, arr.shape)
    inv = nib.orientations.ornt_transform(ras, src)
    return ras_arr, ras_aff, inv


def locate(vol, meta):
    """-> list of (side, centre) in native voxel indices. Never raises.

    The SIDE is not decoration. Training canonicalizes by mirroring every left ROI
    onto the right, so the network has only ever seen right-handed windows; the crop
    must be flipped back the same way at inference or the left side is fed an
    orientation that never appeared in training. An earlier version of this function
    built its centres from `anchor.values()` and dropped the keys, which silently
    cost roughly half the score -- 0.166 end-to-end against 0.544 in cross-validation
    -- while every structural check the challenge runs still passed.
    """
    from fomo26.task4_trigeminal.localize import ANCHOR_MM, head_centroid

    anchor = meta.get("anchor_mm") or ANCHOR_MM
    roi = tuple(meta.get("roi", ROI))
    roi_mm = meta.get("roi_mm")
    sp0 = float(vol.spacing[0]) if float(vol.spacing[0]) > 0 else 1.0
    try:
        c = np.array(head_centroid(vol))
        sp = np.array(vol.spacing, dtype=float)
        if not np.all(np.isfinite(c)) or not np.all(sp > 0):
            raise ValueError("degenerate geometry")
        # `anchor_world` in meta.json means the offsets are TRUE RAS millimetres and
        # must come back through the affine, which carries spacing AND rotation. Absent
        # the flag the offsets are the old voxel-axis convention and divide by spacing,
        # so an existing package keeps its exact behaviour. See localize.fit_anchor.
        if meta.get("anchor_world"):
            A = np.asarray(vol.affine, dtype=float)[:3, :3]
            try:
                centers = [(side, tuple(c + np.linalg.solve(A, np.asarray(off, float))))
                           for side, off in anchor.items()]
            except np.linalg.LinAlgError:
                centers = [(side, tuple(c + np.array(off) / sp)) for side, off in anchor.items()]
        else:
            centers = [(side, tuple(c + np.array(off) / sp)) for side, off in anchor.items()]
    except Exception:
        centers = []
    # A volume too narrow to hold two separated windows collapses to one centred crop,
    # side "?" meaning "do not canonicalize" -- there is no laterality to speak of in a
    # window that covers the whole image. That is right for the validator's 32x32x16
    # dummy and wrong for everything else, because the test used to be
    # `min(vol.shape) < min(ROI)`: ANY short axis tripped it.
    #
    # The two sides are separated along AXIS 0 (R-L). Thinness in the slice direction
    # does not prevent placing two windows -- and a trigeminal CISS is routinely a thin
    # axial slab through the posterior fossa, 40 mm at 0.5 mm being 82 slices. Under
    # the old test an 82-slice acquisition silently lost both side windows AND the
    # canonicalization flip: measured 0.83 -> 0.32 mean Dice across a 96-voxel step,
    # a cliff no released case could ever reveal (all 40 are 360x512x512).
    # `crop_roi` already clamps and AIR-pads a window that runs off the volume, so a
    # short axis needs no special handling at all.
    need_lr = roi[0] if roi_mm is None else max(8, int(round(roi_mm[0] / sp0)))
    if not centers or vol.shape[0] < need_lr:
        centers = [("?", tuple(n / 2 for n in vol.shape))]

    # Keep every centre INSIDE the image. The anchor is a millimetre offset from the
    # head centroid, and on a very thin acquisition that offset can exceed the volume:
    # a 12-slice stack at 0.5 mm puts the centroid near voxel 6 and the -6.59 mm S
    # offset 13 voxels below it, i.e. centre -7. `_src_dst` then raises "ROI ... misses
    # a volume", predict.py exits non-zero and the whole submission is rejected --
    # which is exactly how 9777137 came back INVALID. Clamping guarantees the window
    # overlaps by at least one voxel, and `crop_roi` AIR-pads the rest. It is a no-op
    # whenever the centre was already inside, so nothing else changes.
    centers = [(side, tuple(float(np.clip(v, 0, n - 1)) for v, n in zip(c, vol.shape)))
               for side, c in centers]
    return centers


def build_predictor(model_dir, device):
    """Load the shared backbone plus every fold decoder in `model_dir`."""
    from fomo26.common.backbone import load_backbone

    model_dir = Path(model_dir)
    meta = json.loads((model_dir / "meta.json").read_text())
    backbone, dtype = load_backbone(str(model_dir / meta["config"]),
                                    str(model_dir / meta["backbone"]), device)

    # A fully fine-tuned fold ships its OWN encoder, so each fold needs a separate
    # module -- sharing one would make every `load_slim` overwrite the previous fold's
    # encoder, leaving an "ensemble" of K decoders all running the LAST fold's backbone.
    # Rebuilding via `load_backbone` per fold re-reads the 1.4 GB checkpoint each time;
    # deep-copying a pristine CPU reference is equivalent and far cheaper.
    pristine, nets = None, []
    for name in meta["folds"]:
        ck = torch.load(model_dir / name, map_location="cpu", weights_only=False)
        a = ck["args"]
        own_encoder = any(k.startswith("backbone.") for k in ck["state_dict"])
        if not own_encoder:
            bb = backbone
        elif pristine is None:
            pristine = copy.deepcopy(backbone).cpu()
            bb = backbone
        else:
            bb = copy.deepcopy(pristine).to(device)
        net = build_net(bb, a, device)
        load_slim(net, ck["state_dict"])
        nets.append(net.eval())
    del pristine
    return backbone, nets, meta, dtype


@torch.no_grad()
def predict_window(nets, img, device, tta=False):
    """(1, *ROI) -> mean softmax over the fold ensemble, (n_classes, *ROI)."""
    x = torch.from_numpy(img[None]).to(device)
    views = [(x, None)]
    if tta:
        # MEASURED HARMFUL ON THIS TASK -- default off, and do not re-enable without
        # re-running the A/B. Flip TTA assumes the model is invariant to the flips it
        # averages over. Training sets `--flip_aug` False on purpose: this target is
        # anatomically stereotyped (the nerve runs pons -> Meckel's cave, a DIRECTION),
        # so the network was never given invariance on ANY axis, not just the
        # laterality one. Averaging in predictions from orientations it has never seen
        # cost 0.21 mean Dice out-of-fold (0.540 -> 0.328, n=16).
        views += [(torch.flip(x, dims=[3]), 3), (torch.flip(x, dims=[4]), 4)]
    acc = None
    for net in nets:
        for v, ax in views:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = net(v)["seg"]
            logit = (out[0] if isinstance(out, list) else out).float()
            p = torch.softmax(logit, dim=1)
            if ax is not None:
                p = torch.flip(p, dims=[ax])
            acc = p if acc is None else acc + p
    return (acc / (len(nets) * len(views)))[0].cpu().numpy()


def enforce_nonempty(lab, prob, min_voxels=1):
    """Guarantee each foreground class is present.

    Both metrics punish an absent class: Dice scores 0 whenever the ground truth
    has it, and NSD returns 0.0 even when BOTH are empty. Since all 40 released
    cases carry both classes, emitting nothing can only lose. When argmax produced
    no voxels for a class, take its `min_voxels` most confident locations instead.
    """
    for c in range(1, N_CLASSES):
        if (lab == c).sum() >= min_voxels:
            continue
        flat = prob[c].reshape(-1)
        k = min(min_voxels, flat.size)
        idx = np.argpartition(flat, -k)[-k:]
        lab.reshape(-1)[idx] = c
    return lab


def predict_prob(backbone, nets, meta, t2_path, device):
    """-> (native probability map or None, Volume, RAS->input relabeller).

    Split out of `predict_one` so a sweep can price many decision rules against ONE
    inference pass. The container still calls `predict_one`, so the deployed path is
    the same code, not a re-implementation of it.
    """

    # `subject` is required by `load_native` (it names the volume in its error
    # messages). Training always supplies it from `find_cases`; inference has only a
    # path, and omitting it raised KeyError on EVERY case -- which the container
    # would have reported as a failed run, not a bad score.
    im = nib.load(str(t2_path))
    img, aff, inv_ornt = to_ras(im)
    vol = Volume(subject=Path(t2_path).stem, img=img, seg=None, affine=aff,
                 spacing=tuple(float(v) for v in np.sqrt((aff[:3, :3] ** 2).sum(0))),
                 vol_pct=_percentiles(img))
    roi = tuple(meta.get("roi", ROI))
    norm = meta.get("norm", "volume")
    # A physical ROI decouples the window from the acquisition grid. Absent from
    # meta.json the behaviour is exactly the old one, so an existing package is
    # unaffected until it is rebuilt with `--roi_mm`.
    roi_mm = meta.get("roi_mm")

    canon = bool(meta.get("canonicalize", True))
    native = None
    for side, center in locate(vol, meta):
        # clamp the ROI so a small-FOV volume still yields a valid window
        if roi_mm is None:
            eff, eff_mm = tuple(min(r, n) for r, n in zip(roi, vol.shape)), None
        else:
            # Shrink the requested millimetres, not the tensor: the network keeps
            # its 96^3 input and simply covers less of a small volume.
            src = roi_voxels(vol.spacing, roi_mm)
            eff = roi
            eff_mm = tuple(m * min(1.0, n / v) for m, n, v
                           in zip(roi_mm, vol.shape, src))
        # `flip` mirrors the left window onto the right, exactly as training did;
        # `invert_roi` reads tf.flip and un-mirrors the probabilities on the way back.
        img, _, tf = crop_roi(vol, center=center, roi=eff, norm=norm,
                              pct=vol.vol_pct if norm == "volume" else None,
                              flip=canon and side == "L", side=side, roi_mm=eff_mm)
        prob = predict_window(nets, img, device, meta.get("tta", False))
        native = invert_roi(prob, tf, out=native)

    def _back(lab):
        """RAS array layout -> the input file's layout, so shapes match exactly."""
        return lab if inv_ornt is None else \
            nib.orientations.apply_orientation(lab, inv_ornt).astype(np.uint8)

    return native, vol, _back


def predict_one(backbone, nets, meta, t2_path, device, rule=None):
    """-> (label map on the INPUT array layout, Volume)."""
    native, vol, _back = predict_prob(backbone, nets, meta, t2_path, device)
    if native is None:
        return _back(np.zeros(vol.shape, dtype=np.uint8)), vol
    # Voxels no ROI covered have all-zero probability; every rule makes them
    # background, which is what they are.
    #
    # `package.py` REFUSES to build without a swept `decision_rule.json` and writes it
    # into meta.json -- and this function used to ignore it and run plain argmax, so
    # the container's behaviour silently disagreed with its own metadata and with the
    # rule `evaluate.py` had chosen. Same failure class as the dropped canonicalization
    # flip and the enabled-but-harmful TTA: a setting recorded in one place and not
    # honoured in another.
    from fomo26.task4_trigeminal.evaluate import default_rule, postprocess
    rule = rule or meta.get("decision_rule") or default_rule()
    lab = postprocess(native, rule, spacing=vol.spacing)
    return _back(enforce_nonempty(lab, native, meta.get("min_voxels", 1))), vol


def main():
    ap = argparse.ArgumentParser(description="FOMO26 Task 4 -- trigeminal segmentation")
    ap.add_argument("--t2", "--t2w", dest="t2", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model_dir", default=os.environ.get("FOMO_MODEL_DIR", "/app/model"))
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    backbone, nets, meta, _ = build_predictor(args.model_dir, args.device)
    mask, vol = predict_one(backbone, nets, meta, args.t2, args.device)

    ref = nib.load(args.t2)
    if mask.shape != ref.shape[:3]:
        raise RuntimeError(f"mask shape {mask.shape} != reference {ref.shape[:3]}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    nib.save(as_label_image(mask, ref), str(out))
    print(f"task4: nerve {int((mask == 1).sum())} vox, vessel {int((mask == 2).sum())} vox, "
          f"shape {mask.shape} -> {out}")

    # `load_backbone` initializes a single-rank process group; leaving it dangling emits
    # a ProcessGroupNCCL destructor warning and can stall the harness between cases.
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()
    except Exception:
        pass


if __name__ == "__main__":
    main()

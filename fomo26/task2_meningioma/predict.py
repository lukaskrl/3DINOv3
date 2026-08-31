#!/usr/bin/env python
"""FOMO26 Task 2 container entrypoint -- meningioma segmentation.

Challenge contract (verified against github.com/fomo25/container-validator,
`task2_segmentation/predict.py` and `main.py::_validate_segmentation_outputs`):

    python predict.py --flair F --dwi_b1000 D [--t2s T | --swi S] --output OUT.nii.gz

Three hard requirements, each of which the validator checks and each of which is
easy to violate:

  * the output must have EXACTLY the reference image's shape -- hence the
    `Transform` recorded by `prepare_case` and `invert_to_native`;
  * it must carry the reference affine and header, so the mask lands in the same
    physical space;
  * `np.unique(mask)` must equal `[0, 1]`. An all-zero mask therefore FAILS
    VALIDATION rather than merely scoring zero, which is why `postprocess` always
    emits at least one voxel.

Thresholding happens on the native grid, after inversion, not before: the
probability map is resampled with trilinear interpolation and cut afterwards, so
the boundary keeps sub-voxel precision. Doing it the other way round costs the
most on the small tumours, which is where this task is decided.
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

from fomo26.common.io import invert_to_native, prepare_case          # noqa: E402
from fomo26.task1_infarct.inference import EnsemblePredictor          # noqa: E402
from fomo26.task2_meningioma.anatomy import (intracranial_mask,       # noqa: E402
                                             prior_channel)
from fomo26.task2_meningioma.model import (MultiModalDenseLesionNet,  # noqa: E402
                                           load_slim)
from fomo26.task2_meningioma.postproc import default_rule, postprocess  # noqa: E402


def as_label_image(mask, ref):
    """Binary mask -> NIfTI on the reference geometry, guaranteed to read back as {0, 1}.

    The reference header is reused for the affine/geometry but its data dtype and
    intensity scaling are NOT: a clinical FLAIR commonly carries scl_slope /
    scl_inter, and inheriting those would make `get_fdata()` return {0, slope}
    instead of {0, 1} -- which the challenge validator rejects outright, after
    the container has already reported success.
    """
    hdr = ref.header.copy()
    hdr.set_data_dtype(np.uint8)
    try:
        hdr.set_slope_inter(1.0, 0.0)
    except (AttributeError, ValueError):
        pass
    return nib.Nifti1Image(mask.astype(np.uint8), ref.affine, hdr)


def build_predictor(model_dir, device, config=None, backbone_ckpt=None,
                    overlap=None, tta_flips=None):
    """Load the frozen backbone plus every fold decoder in `model_dir`."""
    from fomo26.common.backbone import load_backbone

    model_dir = Path(model_dir)
    meta = json.loads((model_dir / "meta.json").read_text())
    config = config or str(model_dir / meta["config"])
    backbone_ckpt = backbone_ckpt or str(model_dir / meta["backbone"])

    backbone, dtype = load_backbone(config, backbone_ckpt, device)

    # A fully fine-tuned fold ships its OWN encoder (384 backbone tensors), so each fold
    # needs a separate module -- sharing one would make every `load_slim` overwrite the
    # previous fold's encoder, leaving an "ensemble" of K decoders all running on the
    # LAST fold's backbone. But building each one with `load_backbone` re-reads
    # backbone.pth (1.55 GB) and re-runs setup_config per fold, which measured 22 s for
    # 3 folds on a WARM cache and is worse from squashfs. Clone a pristine copy in
    # memory instead: the fold's own tensors overwrite every block anyway, and the
    # tensors slim_state_dict drops (patch_embed, cls_token, norms -- all frozen) are
    # identical across folds by construction.
    pristine = None
    nets = []
    for name in meta["folds"]:
        ck = torch.load(model_dir / name, map_location="cpu", weights_only=False)
        a = ck["args"]
        own_encoder = any(k.startswith("backbone.") for k in ck["state_dict"])
        if not own_encoder:
            bb = backbone                      # frozen: one shared encoder, ~1x cost
        elif pristine is None:
            pristine = copy.deepcopy(backbone).cpu()   # keep a clean CPU reference
            bb = backbone
        else:
            bb = copy.deepcopy(pristine).to(device)
        net = MultiModalDenseLesionNet(
            bb, n_modalities=len(a["modalities"]), dec_ch=a["dec_ch"],
            stride=a["stride"], freeze_backbone=True, cls_head=False, n_classes=1,
            n_unfrozen=a.get("unfreeze_last", 0),
            n_prior=1 if a.get("use_prior", True) else 0)
        load_slim(net, ck["state_dict"])
        nets.append(net.to(device).eval())
    del pristine

    pred = EnsemblePredictor(
        backbone, nets, roi=meta["roi"],
        overlap=meta["overlap"] if overlap is None else overlap,
        device=device, dtype=dtype,
        tta_flips=meta.get("tta_flips", False) if tta_flips is None else tta_flips)
    return pred, meta


def predict_one(pred, meta, modality_paths, reference_path):
    """-> (binary mask on the native grid, reference nibabel image)."""
    case, tf = prepare_case("case", modality_paths, target_spacing=meta["spacing"],
                            return_transform=True)
    dwi_i = list(meta["modalities"]).index("dwi")
    images = case.images
    if meta.get("use_prior", True):
        prior, _ = prior_channel(case.images, case.mask, dwi_index=dwi_i,
                                 spacing=case.spacing)
        images = np.concatenate([images, prior], axis=0)

    prob, _ = pred.predict(images, case.mask)
    native = invert_to_native(prob.astype(np.float32), tf, "trilinear")

    rule = dict(meta.get("decision_rule") or default_rule())
    intra = None
    if rule.pop("intracranial", False):
        m, _ = intracranial_mask(case.images, case.mask, dwi_i, case.spacing)
        intra = invert_to_native(m.astype(np.float32), tf, "trilinear") > 0.5
    mask = postprocess(native, spacing=tf.native_spacing, intracranial=intra, **rule)

    ref = nib.load(reference_path)
    if mask.shape != ref.shape:
        raise RuntimeError(f"mask shape {mask.shape} != reference {ref.shape}")
    return mask, ref


def main():
    ap = argparse.ArgumentParser(description="FOMO26 Task 2 -- meningioma segmentation")
    ap.add_argument("--flair", required=True)
    # the FOMO25 baseline spells this --dwi_b1000; accept --dwi as well
    ap.add_argument("--dwi_b1000", "--dwi", dest="dwi_b1000", required=True)
    ap.add_argument("--t2s", default=None)
    ap.add_argument("--swi", default=None)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model_dir", default=os.environ.get("FOMO_MODEL_DIR", "/app/model"))
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--overlap", type=float, default=None)
    ap.add_argument("--tta", dest="tta", action="store_true", default=None)
    ap.add_argument("--no_tta", dest="tta", action="store_false")
    args = ap.parse_args()

    susc = args.swi or args.t2s
    if susc is None:
        raise SystemExit("one of --swi / --t2s must be provided")

    modality_paths = {"dwi": args.dwi_b1000, "flair": args.flair, "swi_or_t2s": susc}

    pred, meta = build_predictor(args.model_dir, args.device, overlap=args.overlap,
                                 tta_flips=args.tta)
    modality_paths = {k: modality_paths[k] for k in meta["modalities"]}
    mask, ref = predict_one(pred, meta, modality_paths, args.flair)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    nib.save(as_label_image(mask, ref), str(out))
    print(f"meningioma mask: {int(mask.sum())} voxels, shape {mask.shape} -> {out}")

    # `load_backbone` initializes a single-rank process group. Leaving it dangling emits
    # a ProcessGroupNCCL destructor warning and can stall the evaluation harness between
    # cases, so tear it down explicitly rather than relying on interpreter exit.
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()
    except Exception:
        pass


if __name__ == "__main__":
    main()

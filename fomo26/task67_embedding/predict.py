#!/usr/bin/env python3
"""FOMO26 Tasks 6 + 7 container entrypoint.

    apptainer run --nv container.sif --input /input/scan.nii.gz --output /output/output.npy

Writes ONE 1-D float32 embedding. The organizers then train a linear probe on it
(their code: github.com/fomo26/fomo-lp) and score task 6 on OvR AUROC/F1 and task 7
on group disparity. No finetuning is permitted and none happens here: the backbone
is frozen, and the only fitted object shipped is an unsupervised whitening transform
estimated on FOMO300K.

Failure policy, which is stricter here than for a scalar task. A missing or
non-finite embedding is scored at the WORST possible value on every test case, and
an embedding whose dimension disagrees with the other subjects makes the whole
submission unloadable (`lp_fomo.py` raises on inconsistent feature dimensions). So
every stage is wrapped and any failure falls through to a deterministic zero vector
of exactly the right length -- uninformative, but loadable and consistent, which
keeps the rest of the cohort scoreable.
"""
from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path

APP = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get("FOMO_MODEL_DIR", "/app/model"))
BUNDLE = APP / "bundle.npz"

# Self-locate. The container sets PYTHONPATH=/app, but the harness runs the
# entrypoint from an arbitrary cwd and task 3 already hit this: `cwd=/tmp` with only
# the app dir importable. Adding our own root removes the dependency on the
# environment being set up correctly, and costs nothing when it already is.
_ROOT = str(APP.parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


def _log(msg):
    print(f"[task67] {msg}", file=sys.stderr, flush=True)


def parse_args():
    ap = argparse.ArgumentParser(description="FOMO26 Task 6/7 embedding")
    ap.add_argument("--input", required=True, help="input NIfTI (any modality)")
    ap.add_argument("--output", required=True, help="path to write the .npy embedding")
    return ap.parse_args()


def _bundle_path():
    for cand in (MODEL_DIR / "bundle.npz", BUNDLE):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"bundle.npz not found in {MODEL_DIR} or {APP}")


def embed(input_path, bundle, backbone, device):
    import numpy as np
    from fomo26.task67_embedding import condition as C
    from fomo26.task67_embedding.data import BrainMasker, prepare_volume
    from fomo26.task67_embedding.extract import derive, superset_from_volume

    spec = bundle["spec"]
    want_mask = bool(spec.get("morph"))
    vol, info = prepare_volume(input_path, masker=BrainMasker(), norm=spec["norm"],
                               want_mask=want_mask)
    _log(f"volume {vol.shape} centre={info['source']} brain={info['brain_vol_ml']:.0f}mL "
         f"empty={info['empty_frac']:.3f} native={info['native_spacing']}")
    sup = superset_from_volume(backbone, vol, device, stride=spec["stride"],
                               taps=(spec["tap"],), pool=spec["pool"],
                               both=bool(spec["tta"]))
    vec = derive(sup, 0, spec["pool_out"], bool(spec["use_cls"]), True, bool(spec["tta"]))
    m = None
    if want_mask:
        from fomo26.task67_embedding import morph
        m = morph.features(vol, info)
        if m.shape[0] != morph.DIM:
            raise ValueError(f"morph vector {m.shape[0]} != {morph.DIM}")
        m = m[np.asarray(bundle["morph_keep"], int)]
        if m.shape[0] != int(spec["morph_dim"]):
            raise ValueError(f"morph dim {m.shape[0]} != spec {spec['morph_dim']}")
    out = C.compose(bundle["cond"], vec, bundle.get("morph_std"), m)
    out = np.asarray(out, np.float32).ravel()
    if not np.isfinite(out).all():
        raise ValueError("non-finite embedding")
    return out


def main():
    args = parse_args()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    import numpy as np
    dim, vec = None, None
    try:
        import json

        import torch

        from fomo26.task67_embedding import condition as C
        from fomo26.task67_embedding.extract import load_backbone_for_eval

        bundle_path = _bundle_path()
        z = np.load(bundle_path, allow_pickle=False)
        cond = C.load(bundle_path)
        sj = z["spec_json"]
        spec = json.loads(bytes(sj).decode("utf-8") if sj.dtype == np.uint8
                          else str(sj))
        dim = int(cond["out_dim"])
        morph_std = None
        if spec.get("morph"):
            morph_std = {"mean": z["morph_mean"], "std": z["morph_std"],
                         "clip": float(z["morph_clip"][0]),
                         "dim": int(spec["morph_dim"])}
            dim += int(spec["morph_dim"])
        bundle = {"cond": cond, "spec": spec, "morph_std": morph_std,
                  "morph_keep": (z["morph_keep"] if spec.get("morph") else None)}

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        cfg = spec.get("config") or str(MODEL_DIR / "config.yaml")
        ckpt = spec.get("ckpt") or str(MODEL_DIR / "teacher.pth")
        backbone = load_backbone_for_eval(device, cfg, ckpt)
        vec = embed(args.input, bundle, backbone, device)
        if vec.shape[0] != dim:
            raise ValueError(f"embedding dim {vec.shape[0]} != expected {dim}")
    except Exception:                                             # noqa: BLE001
        _log("FAILED -- emitting a zero embedding of the expected dimension")
        traceback.print_exc(file=sys.stderr)
        # If the bundle itself failed to load we never learned the true dimension.
        # FALLBACK_DIM is asserted against the shipped bundle at package time, so
        # even a total failure emits a vector of the RIGHT length -- which keeps the
        # submission loadable (lp_fomo.py raises on inconsistent feature dims and
        # would otherwise refuse the whole cohort, not just this case).
        if dim is None:
            try:
                from fomo26.task67_embedding.spec import FALLBACK_DIM as dim
            except Exception:
                dim = 512
        vec = np.zeros(dim, dtype=np.float32)

    np.save(out_path, vec.astype(np.float32))
    _log(f"wrote {out_path} shape={vec.shape} dtype=float32")

    try:                                       # a dangling NCCL group can stall a harness
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())

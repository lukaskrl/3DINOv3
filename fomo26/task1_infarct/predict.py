#!/usr/bin/env python
"""FOMO26 Task 1 container entrypoint -- infarct detection.

Challenge contract (wiki 640840):

    python predict.py --flair F --adc A --dwi D [--t2s T | --swi S] --output OUT

    OUT is a .txt holding a SINGLE probability that an infarct is present, e.g.
    "0.750". All four images are always supplied; a model may use a subset.

Scored by AUROC, which is rank-only -- the written value needs to order cases
correctly, not to be calibrated. We still emit a number in [0, 1] so the output
is well-formed.

The segmentation masks that trained this model are a training signal only;
nothing here consumes a mask.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

_APP = Path(__file__).resolve().parent
for p in (_APP, _APP.parent, _APP.parent.parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from fomo26.common.io import prepare_case                       # noqa: E402
from fomo26.task1_infarct.inference import EnsemblePredictor    # noqa: E402
from fomo26.task1_infarct.model import MultiModalDenseLesionNet, load_slim, pool_score  # noqa: E402


def build_predictor(model_dir, device, config=None, backbone_ckpt=None,
                    roi=None, overlap=0.25, tta_flips=False):
    """Load the frozen backbone plus every fold decoder in `model_dir`."""
    from fomo26.common.backbone import load_backbone

    model_dir = Path(model_dir)
    meta = json.loads((model_dir / "meta.json").read_text())
    config = config or str(model_dir / meta["config"])
    backbone_ckpt = backbone_ckpt or str(model_dir / meta["backbone"])

    backbone, dtype = load_backbone(config, backbone_ckpt, device)

    nets = []
    for name in meta["folds"]:
        ck = torch.load(model_dir / name, map_location="cpu", weights_only=False)
        a = ck["args"]
        net = MultiModalDenseLesionNet(
            backbone, n_modalities=len(a["modalities"]), dec_ch=a["dec_ch"],
            stride=a["stride"], freeze_backbone=True, cls_head=a["cls_head"],
            n_unfrozen=a.get("unfreeze_last", 0))
        load_slim(net, ck["state_dict"])
        nets.append(net.to(device).eval())

    pred = EnsemblePredictor(backbone, nets, roi=roi or meta["roi"], overlap=overlap,
                             device=device, dtype=dtype, tta_flips=tta_flips)
    return pred, meta


def build_cascade(model_dir, device, n_candidates=None, tta=False):
    """Load the candidate-ROI cascade: K fold models over a shared frozen prefix.

    Each fold checkpoint carries only its own trainable tail (`slim_state_dict`), so
    the shared frozen blocks come from `backbone.pth`. ONE backbone instance is shared
    by every fold and only the trained tail blocks are duplicated, which is what lets
    `CascadePredictor` compute the prefix once and keeps a 15-model ensemble inside
    memory (a per-fold deepcopy of the whole ViT-L was 21.8 GB).
    """
    import copy

    from fomo26.common.backbone import load_backbone
    from fomo26.task1_infarct.cascade_inference import CascadePredictor

    model_dir = Path(model_dir)
    meta = json.loads((model_dir / "meta.json").read_text())
    base, dtype = load_backbone(str(model_dir / meta["config"]),
                                str(model_dir / meta["backbone"]), device)

    nets, tails = [], []
    depth = len(base.blocks)
    split = max(0, depth - int(meta.get("n_unfrozen", 0)))
    for name in meta["folds"]:
        ck = torch.load(model_dir / name, map_location="cpu", weights_only=False)
        a = ck["args"]
        nu = int(a.get("unfreeze_last", 0))
        # SHARE one backbone across folds and snapshot only each fold's trained TAIL.
        # Deep-copying a whole ViT-L per fold costs 1.36 GB x K -- 21.8 GB for a
        # 15-model ensemble, nearly all of it byte-identical frozen blocks. `load_slim`
        # writes this fold's tail into `base`, so we copy those blocks out immediately;
        # the frozen prefix is never touched (a slim dict contains no prefix tensors).
        net = MultiModalDenseLesionNet(
            base, n_modalities=len(a["modalities"]), dec_ch=a["dec_ch"],
            stride=a["stride"], freeze_backbone=(nu == 0), cls_head=a["cls_head"],
            n_unfrozen=nu, train_patch_embed=a.get("train_patch_embed", False),
            n_prior=int(bool(a.get("prior", False))))
        load_slim(net, ck["state_dict"])
        if nu > 0:
            tails.append(copy.deepcopy(
                torch.nn.ModuleList([base.blocks[i] for i in range(split, depth)])
            ).to(device).eval())
        else:
            tails.append(None)
        nets.append(net.to(device).eval())

    pred = CascadePredictor([base], nets, meta, device, dtype, n_candidates,
                            tails=tails if any(t is not None for t in tails) else None)
    pred.tta_flips = bool(tta) or bool(meta.get('tta_flips', False))
    return pred, meta


def predict_one(pred, meta, modality_paths, device):
    case = prepare_case("case", modality_paths, target_spacing=meta["spacing"])

    if meta.get("mode") == "cascade":
        score, _ = pred.score_case(case)
        if meta.get("read_out") == "cls":
            # `cls` scores are LOGITS (measured range -3.2 .. +15.3 over the 21 cases),
            # not probabilities. Falling through to the clip below -- which is what this
            # function did before the cls read-out existed -- collapses every case with
            # logit <= 0 to exactly 0.0 and every case with logit >= 1 to exactly 1.0,
            # i.e. it discards the ranking and emits a near-binary score. The official
            # validator CANNOT catch this: 0.000000 is a perfectly well-formed
            # probability, so all 20 tests pass while the submission is worthless.
            # AUROC is rank-only, so any strictly monotone squash preserves the measured
            # ordering exactly. Temperature 4 keeps the observed range inside
            # (0.31, 0.98), leaving six printed decimals far from collision -- a plain
            # sigmoid would round +15.3 and +14.9 to the same 1.000000 and tie two cases.
            score = 1.0 / (1.0 + np.exp(-score / 4.0))
        elif meta.get("score_stat", "cc0.5_conf").startswith("top"):
            # top-k means are ALREADY probabilities in [0,1] -- the mm^3 squash below
            # would divide them by ~1000 into the 0.000xyz range, where six printed
            # decimals collide and the smallest scores round to 0.000000. Monotone, so
            # the measured AUROC survives in principle, but the PRINTED file loses the
            # ordering -- the same failure the cls-logit clip had, and the validator
            # passes it just as happily. Leave them alone; the clip below is a no-op.
            pass
        elif meta.get("score_stat", "cc0.5_conf") != "cc0.5_conf":
            # cc0.5_mm3 / mass are volumes in mm^3, so squash into [0,1)
            score = score / (score + float(meta.get("score_norm_mm3", 1000.0)))
        return float(np.clip(score, 0.0, 1.0))

    prob_map, cls_logit = pred.predict(case.images, case.mask)
    score = pool_score(prob_map, case.mask, smooth_sigma=meta.get("smooth_sigma", 1.0),
                       top_k=meta.get("top_k", 50))
    if meta.get("use_cls_head") and cls_logit is not None:
        score = 0.5 * score + 0.5 * float(1 / (1 + np.exp(-cls_logit)))
    return float(np.clip(score, 0.0, 1.0))


def main():
    ap = argparse.ArgumentParser(description="FOMO26 Task 1 -- infarct detection")
    ap.add_argument("--flair", required=True)
    ap.add_argument("--adc", required=True)
    # the wiki spells this --dwi; the FOMO25 baseline used --dwi_b1000. Accept both.
    ap.add_argument("--dwi", "--dwi_b1000", dest="dwi", required=True)
    ap.add_argument("--t2s", default=None)
    ap.add_argument("--swi", default=None)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model_dir", default=os.environ.get("FOMO_MODEL_DIR", "/app/model"))
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--overlap", type=float, default=0.25)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--n_candidates", type=int, default=None,
                    help="cascade only: override proposals per case (lower = faster)")
    args = ap.parse_args()

    susc = args.swi or args.t2s
    if susc is None:
        raise SystemExit("one of --swi / --t2s must be provided")

    modality_paths = {"dwi": args.dwi, "flair": args.flair,
                      "adc": args.adc, "swi_or_t2s": susc}

    mode = json.loads((Path(args.model_dir) / "meta.json").read_text()).get("mode", "sliding")
    if mode == "cascade":
        pred, meta = build_cascade(args.model_dir, args.device, args.n_candidates, args.tta)
    else:
        pred, meta = build_predictor(args.model_dir, args.device, overlap=args.overlap,
                                     tta_flips=args.tta)
    modality_paths = {k: modality_paths[k] for k in meta["modalities"]}
    prob = predict_one(pred, meta, modality_paths, args.device)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"{prob:.6f}\n")
    print(f"infarct probability: {prob:.6f} -> {out}")

    # `load_backbone` initializes a torch.distributed process group (single rank); tearing
    # it down keeps the container from exiting with a NCCL warning and, more importantly,
    # from stalling the evaluation harness on a lingering group.
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()
    except Exception:
        pass


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Assemble `container/build/model/` from a finished Task 4 cross-validation run.

Collects the fold decoders, the frozen backbone teacher checkpoint and its config,
the localizer's fitted anchor, and the `meta.json` that `predict.py` reads to
rebuild the exact inference configuration that was validated.

Two Task-4-specific things travel with the model and are not optional:

* **`decision_rule.json`** from `evaluate.py`. Dice and NSD need the threshold and
  post-processing chosen explicitly; shipping a container whose rule disagrees
  with the swept one throws the whole calibration away silently. Packaging refuses
  without it unless `--allow_default_rule`.
* **`anchor_mm`** from `localize.py --fit`. The ROI centres are the submission as
  much as the decoder is: a 48 mm window in the wrong place scores exactly zero no
  matter how good the segmentation head. Fitted on all 40 released cases here (as
  opposed to the fold-honest refit used for *evaluating* the anchor), because at
  submission time every case is training data.

Size warning: a fully fine-tuned fold carries its OWN 1.4 GB encoder. Five folds
is ~7 GB of weights before the base image. `--max_folds` exists for that; with 40
cases each case is held out by exactly one fold, so the marginal ensemble gain
from folds 4 and 5 is not measurable here.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

from fomo26.task4_trigeminal.model import slim_state_dict


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run_dir", required=True, help="CV output dir containing fold*.pth")
    ap.add_argument("--out", default=str(Path(__file__).parent / "build" / "model"))
    ap.add_argument("--max_folds", type=int, default=0)
    ap.add_argument("--tta", action="store_true",
                    help="2-way flip TTA on the non-canonicalization axes. MEASURED "
                         "HARMFUL: -0.21 mean Dice out-of-fold, because training gives "
                         "the model no flip invariance on any axis. Off unless you have "
                         "re-run the A/B and it says otherwise.")
    ap.add_argument("--norm", choices=("volume", "roi"), default=None,
                    help="override the training-time normalization (default: inherit)")
    ap.add_argument("--min_voxels", type=int, default=1,
                    help="floor on voxels emitted per foreground class. NSD returns 0.0 "
                         "even when prediction and ground truth are BOTH empty, so an "
                         "absent class can never gain and can only lose.")
    ap.add_argument("--anchor_from", default=None,
                    help="JSON with fitted anchor offsets; default refits from the data")
    ap.add_argument("--roi_mm", default="auto",
                    help="Physical ROI in mm, 'x,y,z'. 'auto' (default) derives it "
                         "from roi x the TRAINING spacing, so the window covers the "
                         "same anatomy on any acquisition grid. 'off' restores the "
                         "fixed-voxel-count crop that scored DSC 0.098 on the val "
                         "set (see tools/task4_geom_stress.py).")
    ap.add_argument("--allow_default_rule", action="store_true")
    ap.add_argument("--force_argmax", action="store_true",
                    help="ship plain argmax instead of the swept rule. MEASURED: the "
                         "swept rule won by +0.003 task score on ROI-space OOF maps but "
                         "LOST by 0.001 through the real inference path (0.6451 vs "
                         "0.6463) -- its margin was selection bias, chosen across all 40 "
                         "cases. Prefer the rule with nothing tuned on it.")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    folds = sorted(run_dir.glob("fold*.pth"))
    if not folds:
        raise SystemExit(f"no fold*.pth in {run_dir}")
    if args.max_folds and len(folds) > args.max_folds:
        print(f"shipping {args.max_folds} of {len(folds)} folds (--max_folds)")
        folds = folds[:args.max_folds]

    rule_path = run_dir / "decision_rule.json"
    if args.force_argmax:
        from fomo26.task4_trigeminal.evaluate import default_rule
        rule = default_rule()
        print("shipping plain argmax (--force_argmax); the swept rule did not "
              "replicate end-to-end")
    elif rule_path.is_file():
        rule = json.loads(rule_path.read_text())["best"]["rule"]
    elif args.allow_default_rule:
        from fomo26.task4_trigeminal.evaluate import default_rule
        rule = default_rule()
        print("WARNING: packaging with the DEFAULT decision rule; run evaluate.py")
    else:
        raise SystemExit(f"{rule_path} missing -- run "
                         f"`python -m fomo26.task4_trigeminal.evaluate --run_dir {run_dir}` "
                         f"first, or pass --allow_default_rule")

    a = torch.load(folds[0], map_location="cpu", weights_only=False)["args"]

    names = []
    for f in folds:
        ck = torch.load(f, map_location="cpu", weights_only=False)
        sd = ck["state_dict"]
        if not ck.get("slim"):
            before = len(sd)
            sd = slim_state_dict(sd, ck["args"].get("unfreeze_last", 0))
            print(f"  slimmed {f.name}: {before} -> {len(sd)} tensors")
        torch.save({"state_dict": sd, "args": ck["args"], "fold": ck.get("fold"),
                    "slim": True}, out / f.name)
        names.append(f.name)

    shutil.copy(a["ckpt"], out / "backbone.pth")
    shutil.copy(a["config"], out / "config.yaml")

    if args.anchor_from:
        loaded = json.loads(Path(args.anchor_from).read_text())
        # A saved anchor may carry its own convention. Older files are bare {"R":..,"L":..}
        # dicts from the voxel-frame fit, so absent metadata means voxel, not world.
        anchor = loaded.get("anchor_mm", loaded)
        anchor_world = bool(loaded.get("anchor_world", False))
    else:
        from fomo26.task4_trigeminal.localize import fit_anchor, scan_all
        from fomo26.task4_trigeminal.data import find_cases
        print("fitting the ROI anchor on all released cases ...", flush=True)
        off, sd_mm = fit_anchor(scan_all(find_cases(), verbose=True))
        anchor = {k: [float(x) for x in v] for k, v in off.items()}
        # `fit_anchor` defaults to world=True, so these ARE true RAS millimetres. Recording
        # that was missed, and `predict.locate()` reads `meta.get("anchor_world")` -- absent
        # meant falsy meant "divide by spacing", silently applying RAS offsets along voxel
        # axes. Harmless on an axis-aligned grid, but Task 4 val/test volumes arrive as
        # acquired with 1.5-5.1 deg of obliquity, and the A/B cost 0.171 Dice at 20 deg.
        anchor_world = True
        print(f"  anchor offsets (mm): {anchor}")
        print(f"  sd (mm): { {k: [round(float(x), 1) for x in v] for k, v in sd_mm.items()} }")

    # ---- physical ROI ---------------------------------------------------------- #
    # The released cases are all 0.5 x 0.488 x 0.488 mm, so a 96^3 crop is 48 mm and
    # nothing downstream ever had to know the difference. On a 0.8 mm acquisition the
    # same crop spans 77 mm; measured end-to-end that takes mean Dice from 0.836 to
    # 0.181 and is the whole of submission 9776402's DSC 0.098. Recording the ROI in
    # MILLIMETRES makes the window an anatomical quantity instead of a grid one.
    if args.roi_mm == "off":
        roi_mm = None
    elif args.roi_mm == "auto":
        from fomo26.task4_trigeminal.data import find_cases, load_native
        sp = load_native(find_cases()[0]).spacing
        roi_mm = [round(float(r) * float(s), 3) for r, s in zip(a["roi"], sp)]
        print(f"physical ROI (auto, from training spacing {tuple(round(v,3) for v in sp)}): "
              f"{roi_mm} mm")
    else:
        roi_mm = [float(v) for v in args.roi_mm.split(",")]
        print(f"physical ROI (explicit): {roi_mm} mm")

    meta = {
        "folds": names,
        "backbone": "backbone.pth",
        "config": "config.yaml",
        "roi": a["roi"],
        "context": a["context"],
        "stride": a["stride"],
        "norm": args.norm or a.get("norm", "volume"),
        # Whether training mirrored left ROIs onto the right. Inference MUST match:
        # the network only ever saw right-handed windows.
        "canonicalize": bool(a.get("canonicalize", True)),
        "tta": bool(args.tta),
        "min_voxels": int(args.min_voxels),
        "anchor_mm": anchor,
        "anchor_world": anchor_world,
        "roi_mm": roi_mm,
        "decision_rule": rule,
        "source_run": str(run_dir),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))

    # ---- stage a CLEAN app tree ------------------------------------------------ #
    # Apptainer's %files copies whole DIRECTORIES, so copying `fomo26/` wholesale drags
    # in every sibling task's staged model -- Task 1 hit this and silently turned a
    # 7.6 GB image into 12 GB. Copy only what inference imports, filtering artefacts.
    repo = Path(__file__).resolve().parents[3]
    app = out.parent / "app"
    if app.exists():
        shutil.rmtree(app)
    app.mkdir(parents=True)

    def drop(_dir, names):
        return {n for n in names
                if n in ("build", "__pycache__", ".git", "oof", "oof_maps", "exp")
                or n.endswith((".sif", ".pth", ".npz", ".npy", ".pyc"))}

    (app / "fomo26").mkdir()
    (app / "fomo26" / "__init__.py").write_text("")
    for sub in ("common", "task1_infarct", "task4_trigeminal"):
        shutil.copytree(repo / "fomo26" / sub, app / "fomo26" / sub, ignore=drop)
    shutil.copytree(repo / "dinov3", app / "dinov3", ignore=drop)

    total = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"\nstaged {len(names)} fold(s) + backbone -> {out}  ({total / 2**30:.2f} GiB)")
    print(f"staged app tree -> {app}")
    print(f"decision rule: {rule}")


if __name__ == "__main__":
    main()

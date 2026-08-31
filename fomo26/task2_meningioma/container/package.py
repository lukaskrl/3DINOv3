#!/usr/bin/env python
"""Assemble `container/build/model/` from a finished Task 2 cross-validation run.

Collects the fold decoders, the frozen backbone teacher checkpoint and its
config, and writes the `meta.json` that `predict.py` reads to rebuild the exact
inference configuration used during validation.

The one thing that differs from Task 1: `decision_rule.json`, written by
`evaluate.py`, travels with the model. The threshold and post-processing ARE the
submission for a Dice/NSD task in the way a pooling rule never was for AUROC, so
shipping a container whose rule disagrees with the swept one would silently
throw away the entire calibration step. If the sweep has not been run, this
refuses to package rather than quietly defaulting to 0.5.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

from fomo26.task2_meningioma.model import slim_state_dict


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run_dir", required=True, help="CV output dir containing fold*.pth")
    ap.add_argument("--out", default=str(Path(__file__).parent / "build" / "model"))
    ap.add_argument("--max_folds", type=int, default=0,
                    help="ship only the first N folds. A FULLY FINE-TUNED fold carries its "
                         "own 1.4 GB encoder, so 5 folds is ~7 GB of weights; 3 is 4.2 GB "
                         "and costs ~13 s of the 120 s budget instead of ~21 s. The "
                         "ensemble gain from the last two folds is not measurable on 23 "
                         "cases anyway (each case is held out by exactly one fold).")
    ap.add_argument("--overlap", type=float, default=0.5)
    ap.add_argument("--tta_flips", action="store_true",
                    help="3-way flip TTA. Measured 65 s/case on an A6000 for the "
                         "largest volume at overlap 0.25, so it fits the 120 s budget.")
    ap.add_argument("--allow_default_rule", action="store_true",
                    help="package without evaluate.py's decision_rule.json (NOT advised)")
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
    if rule_path.is_file():
        rule = json.loads(rule_path.read_text())
    elif args.allow_default_rule:
        from fomo26.task2_meningioma.postproc import default_rule
        rule = default_rule()
        print("WARNING: packaging with the DEFAULT decision rule; run evaluate.py")
    else:
        raise SystemExit(f"{rule_path} missing -- run "
                         f"`python -m fomo26.task2_meningioma.evaluate --run_dir {run_dir}` "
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
        torch.save({"state_dict": sd, "args": ck["args"],
                    "fold": ck.get("fold"), "slim": True}, out / f.name)
        names.append(f.name)

    shutil.copy(a["ckpt"], out / "backbone.pth")
    shutil.copy(a["config"], out / "config.yaml")

    meta = {
        "folds": names,
        "backbone": "backbone.pth",
        "config": "config.yaml",
        "modalities": a["modalities"],
        "spacing": a["spacing"],
        "roi": a["roi"],
        "stride": a["stride"],
        "use_prior": bool(a.get("use_prior", True)),
        "overlap": args.overlap,
        "tta_flips": bool(args.tta_flips),
        "decision_rule": rule,
        "source_run": str(run_dir),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))

    # ---- stage a CLEAN app tree ------------------------------------------------ #
    # Apptainer's %files copies whole DIRECTORIES. Copying `fomo26/` wholesale drags in
    # every sibling task's staged model -- Task 1 hit this and turned a 7.6 GB image
    # into 12 GB silently -- and would now also pull in task3_brainage/container/build.
    # Copy only what inference imports, filtering build artefacts.
    #
    # Note this stays under the TASK 2 container dir rather than the repo-root `build/`,
    # which belongs to Task 1 and is live: writing there would clobber a submitted model.
    repo = Path(__file__).resolve().parents[3]
    app = out.parent / "app"
    if app.exists():
        shutil.rmtree(app)
    app.mkdir(parents=True)

    def drop(_dir, names):
        return {n for n in names
                if n in ("build", "__pycache__", ".git", "oof_maps")
                or n.endswith((".sif", ".pth", ".npz", ".pyc"))}

    shutil.copytree(repo / "dinov3", app / "dinov3", ignore=drop)
    (app / "fomo26").mkdir()
    shutil.copy(repo / "fomo26" / "__init__.py", app / "fomo26" / "__init__.py")
    for sub in ("common", "task1_infarct", "task2_meningioma"):
        # task1_infarct is required, not incidental: task 2 imports its
        # MultiModalDenseLesionNet and EnsemblePredictor.
        shutil.copytree(repo / "fomo26" / sub, app / "fomo26" / sub, ignore=drop)

    app_mb = sum(f.stat().st_size for f in app.rglob("*") if f.is_file()) / 1e6
    size = sum(p.stat().st_size for p in out.rglob("*")) / 1e9
    print(json.dumps(meta, indent=2))
    print(f"\npackaged {len(names)} folds into {out}  ({size:.2f} GB)")
    print(f"staged clean app tree into {app}  ({app_mb:.0f} MB)")
    if any("unfreeze_last" in str(k) for k in [a]) and int(a.get("unfreeze_last", 0)) >= 24:
        print("NOTE: folds are FULLY fine-tuned, so each carries its own encoder and the "
              "usual slimming (drop the shared frozen backbone) does not apply. Size is "
              "reduced with --max_folds instead.")


if __name__ == "__main__":
    main()

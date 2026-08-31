#!/usr/bin/env python
"""Assemble `container/build/model/` from a finished cross-validation run.

Collects the fold decoders, the frozen backbone teacher checkpoint and its
config, and writes the `meta.json` that `predict.py` reads to rebuild the exact
inference configuration used during validation. Keeping this in one place is
what stops the container from silently disagreeing with the numbers we measured
(different spacing, ROI, modality order or pooling rule would all do it).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

from fomo26.task1_infarct.model import slim_state_dict


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run_dir", required=True, nargs="+",
                    help="one or more CV output dirs containing fold*.pth. Multiple dirs = "
                         "multi-seed ensemble; folds are renamed so names stay unique.")
    # Stage OUTSIDE fomo26/: Apptainer.def copies the whole fomo26 tree into the image,
    # so staging the 5.2 GB model inside it would ship two copies. Repo-root build/model
    # also matches the %files path, which is resolved relative to the build context.
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[3] / "build" / "model"))
    ap.add_argument("--use_cls_head", action="store_true",
                    help="average the classification head into the score (default: pool the map only)")
    ap.add_argument("--smooth_sigma", type=float, default=1.0)
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--n_candidates", type=int, default=0,
                    help="cascade: proposals per case at inference (0 = as trained)")
    ap.add_argument("--score_stat", default="cc0.5_conf",
                    choices=["cc0.5_conf", "cc0.5_mm3", "mass",
                             "top50", "top200", "top1000"])
    ap.add_argument("--folds_per_run", type=int, default=0,
                    help="ship only the first N folds of each run (0 = all). Inference cost "
                         "is M x (prefix + K x tail) block-evals, so K is the main runtime "
                         "lever: MEASURED on one A6000, K=15 is 86 s direct / 137 s inside "
                         "the container vs a 120 s/case budget, K=6 is 38 s / ~65 s. The "
                         "validated ensemble (oof_ensemble.py) is one model per seed, so "
                         "2 folds x 3 seeds stays close to the evidence.")
    ap.add_argument("--read_out", default="seg", choices=["seg", "cls"],
                    help="which head becomes the case score. MEASURED offline across all "
                         "15 trained runs (median AUROC over the cached per-ROI sweeps): "
                         "cls/mean5 0.971 vs the shipped seg cc0.5_conf/max 0.875, a ~+0.10 "
                         "margin holding on nearly every run individually. The logit falls "
                         "out of the SAME forward pass as the map, so this is free.")
    ap.add_argument("--case_agg", default="max",
                    help="how the per-proposal scores become one case score: 'max' or "
                         "'meanN' (e.g. mean5 = mean of the best 5). mean5 beat max by "
                         "0.971 vs 0.942 in median across the 15 runs -- variance "
                         "reduction, since one spurious proposal destroys a max.")
    ap.add_argument("--score_agg", default="score_avg", choices=["score_avg", "map_avg"],
                    help="how the fold ensemble is combined. MEASURED out-of-fold over "
                         "3 seeds x 5 folds (oof_ensemble.py): score_avg 1.000 vs map_avg "
                         "0.957, where map_avg loses to its own best member because "
                         "averaging maps before the 0.5 threshold deletes any lesion a "
                         "minority of members found. Only set map_avg to reproduce a "
                         "pre-2026-08-18 container.")
    args = ap.parse_args()

    run_dirs = [Path(r) for r in args.run_dir]
    run_dir = run_dirs[0]
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    folds = []
    for rd in run_dirs:
        f = sorted(rd.glob("fold*.pth"))
        if not f:
            raise SystemExit(f"no fold*.pth in {rd}")
        if args.folds_per_run:
            f = f[:args.folds_per_run]
        folds += [(rd, x) for x in f]
    print(f"collecting {len(folds)} fold models from {len(run_dirs)} run dir(s)")

    ck = torch.load(folds[0][1], map_location="cpu", weights_only=False)
    a = ck["args"]

    # Slim any checkpoint that still carries the frozen backbone (~1.4 GB each).
    # Runs made before slimming was added, or reloaded from an older process, are
    # trimmed here rather than shipped as K duplicate copies of the same ViT-L.
    names = []
    for rd, f in folds:
        # prefix with the run dir so seed-0/seed-1/seed-2 fold0 do not collide
        tag = f"{rd.name}__{f.name}" if len(run_dirs) > 1 else f.name
        ck = torch.load(f, map_location="cpu", weights_only=False)
        sd = ck["state_dict"]
        if not ck.get("slim"):
            before = len(sd)
            sd = slim_state_dict(sd, ck["args"].get("unfreeze_last", 0))
            print(f"  slimmed {f.name}: {before} -> {len(sd)} tensors")
        torch.save({"state_dict": sd, "args": ck["args"],
                    "fold": ck.get("fold"), "slim": True}, out / tag)
        names.append(tag)

    shutil.copy(a["ckpt"], out / "backbone.pth")
    shutil.copy(a["config"], out / "config.yaml")

    is_cascade = "n_candidates" in a
    meta = {
        # the container dispatches on this: "cascade" = propose/classify/aggregate,
        # anything else = the original 1 mm whole-brain sliding window
        "mode": "cascade" if is_cascade else "sliding",
        "folds": names,
        "backbone": "backbone.pth",
        "config": "config.yaml",
        "modalities": a["modalities"],
        "spacing": a["spacing"],
        "roi": a["roi"],
        "stride": a["stride"],
        "use_cls_head": bool(args.use_cls_head),
        "smooth_sigma": args.smooth_sigma,
        "top_k": args.top_k,
        "source_run": str(run_dir),
    }
    if is_cascade:
        meta.update({
            "n_unfrozen": int(a.get("unfreeze_last", 0)),
            "n_candidates": int(args.n_candidates or a["n_candidates"]),
            # scoring rule validated in sweep_cascade.py: a loose top-k mean scored
            # 0.538, cluster-based scoring 0.92 on the SAME weights
            "score_stat": args.score_stat,
            # ensemble combination, measured in oof_ensemble.py -- see --score_agg
            "score_agg": args.score_agg,
            # read-out + proposal aggregation -- see --read_out / --case_agg
            "read_out": args.read_out,
            "case_agg": args.case_agg,
            # physics prior channel (train_cascade --prior): the container must know
            # how many trailing channels are NOT modalities, or it would push the
            # z(DWI)-z(ADC) map through a backbone that has never seen one
            "n_prior": int(bool(a.get("prior", False))),
            "n_modalities": len(a["modalities"]),
            # proposer geometry: the container MUST propose exactly as training did,
            # or the ViT is scored on windows drawn from a different distribution
            **{f"prop_{k}": float(a.get(f"prop_{k}", v))
               for k, v in __import__("fomo26.task1_infarct.cascade",
                                      fromlist=["PROPOSER"]).PROPOSER.items()},
        })
    (out / "meta.json").write_text(json.dumps(meta, indent=2))

    # ---- stage a CLEAN app tree ------------------------------------------------ #
    # Apptainer's %files copies whole directories, so a sibling task's staged model
    # (fomo26/task2_meningioma/container/build/model) silently rode along and turned a
    # 7.6 GB image into 12 GB. Copy only what inference imports, filtering build
    # artefacts, so the image cannot pick up whatever else is in the tree.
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
    for sub in ("common", "task1_infarct"):
        shutil.copytree(repo / "fomo26" / sub, app / "fomo26" / sub, ignore=drop)

    app_gb = sum(f.stat().st_size for f in app.rglob("*") if f.is_file()) / 1e9
    size = sum(p.stat().st_size for p in out.rglob("*")) / 1e9
    print(json.dumps(meta, indent=2))
    print(f"\npackaged {len(names)} folds into {out}  ({size:.2f} GB)")
    print(f"staged clean app tree into {app}  ({app_gb * 1000:.0f} MB)")


if __name__ == "__main__":
    main()

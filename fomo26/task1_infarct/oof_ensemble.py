"""True out-of-fold score for the multi-seed ensemble, under the CONTAINER's rule.

Why this exists: nothing on disk can answer the question we actually care about.

* `report.json` stores each run's per-case score computed with `pool_score` (top-k
  mean), NOT the `cc0.5_conf` rule the container ships. Same models, different
  scale entirely -- sub-01 reads 1.0000 under one and 0.2776 under the other.
* Averaging those saved scalars is not what the container does either. The
  container averages the K probability MAPS of a proposal and scores the average
  (`CascadePredictor.score_case`), so a voxel only survives the 0.5 threshold if
  enough members fire there. Averaging first is a vote; averaging last is linear.
* The cascade never wrote its per-ROI maps, so no re-analysis can bridge the gap.

So this re-runs inference. For each case it loads the fold model that HELD THAT
CASE OUT from every run (the folds are independent per run: `train_cascade` splits
with `StratifiedKFold(random_state=args.seed)`), so a K-seed ensemble is scored by
K genuinely out-of-fold members -- which is the position the container is in on a
test case, where none of its members has seen the case.

It reports every aggregation rule side by side so the choice is measured, not
assumed, and it recomputes the low-variance lesion metrics (`max_in_gt`, component
detection, Dice) that the 21-case AUROC is too noisy to settle on its own.

Self-check: where a run has `sweep_stats_n50.json` (per-ROI stats dumped by
`sweep_cascade.py` from the same weights and the same proposals), the recomputed
per-case `cc0.5_conf` is compared against it. A match confirms the fold assignment,
the proposal set and the inference path all line up; a mismatch means this script
is measuring something other than what was validated, and its numbers are void.

Usage (needs ~5 GB of VRAM: one shared backbone + K tails at a time):

    PYTHONPATH=. ./env/bin/python -m fomo26.task1_infarct.oof_ensemble \\
        --runs work_dir/fomo26_task1/cascade_v11_synth \\
               work_dir/fomo26_task1/cascade_v11_seed1 \\
               work_dir/fomo26_task1/cascade_v11_seed2
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

from fomo26.common.backbone import load_backbone
from fomo26.common.metrics import auroc_ci, dice, lesion_detection
from fomo26.task1_infarct.cascade import extract, propose
from fomo26.task1_infarct.cascade_inference import CascadePredictor, roi_score
from fomo26.task1_infarct.data import MODALITIES, load_all, labels_of
from fomo26.task1_infarct.model import MultiModalDenseLesionNet, load_slim


def fold_of_case(run_dir, ck_args, n_cases, y):
    """case index -> the fold that held it out, for one run.

    `train_cascade` splits with StratifiedKFold(shuffle=True, random_state=args.seed)
    over the label vector, so the assignment is reproducible from the seed stored in
    the checkpoint. Different seeds give different splits, which is exactly why the
    seeds are ensemble-diverse rather than K copies of one model.
    """
    n_folds = int(ck_args.get("folds", 5))
    seed = int(ck_args.get("seed", 0))
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    out = np.full(n_cases, -1, dtype=int)
    for f, (_, va) in enumerate(skf.split(np.zeros(n_cases), y)):
        out[va] = f
    if (out < 0).any():
        raise RuntimeError(f"{run_dir}: {int((out < 0).sum())} cases never held out")
    return out


def stitch(full, prob, center, roi, shape):
    """Paste one ROI map back into the volume, max-combining overlaps."""
    src, dst = [], []
    for ax in range(3):
        lo = int(center[ax]) - roi[ax] // 2
        s0, s1 = max(0, lo), min(shape[ax], lo + roi[ax])
        dst.append(slice(s0, s1))
        src.append(slice(s0 - lo, s0 - lo + (s1 - s0)))
    full[tuple(dst)] = np.maximum(full[tuple(dst)], prob[tuple(src)])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="CV run dirs holding fold*.pth")
    ap.add_argument("--ckpt", default="", help="backbone checkpoint (default: from fold args)")
    ap.add_argument("--config", default="", help="backbone config (default: from fold args)")
    ap.add_argument("--n_candidates", type=int, default=0, help="0 = as trained")
    ap.add_argument("--score_stat", default="cc0.5_conf",
                    choices=["cc0.5_conf", "cc0.5_mm3", "mass"])
    ap.add_argument("--smooth_sigma", type=float, default=1.0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="work_dir/fomo26_task1/oof_ensemble.json")
    ap.add_argument("--save_maps", default="",
                    help="directory to write per-case ROI maps (fp16) so future rule "
                         "sweeps need no GPU. ~140 MB per case for 3 models x 50 ROIs.")
    args = ap.parse_args()

    runs = [Path(r) for r in args.runs]
    device = args.device

    # ---- fold checkpoints, kept in CPU RAM ----------------------------------- #
    # 15 slim folds are ~11 GB of host RAM but only K of them (one per run) are ever
    # resident on the GPU at once, which is what keeps this under ~5 GB of VRAM and
    # lets it share a card with a training run.
    ckpts, run_args = {}, {}
    for rd in runs:
        files = sorted(rd.glob("fold*.pth"))
        if not files:
            raise SystemExit(f"no fold*.pth in {rd}")
        for f in files:
            ck = torch.load(f, map_location="cpu", weights_only=False)
            ckpts[(rd.name, int(ck["fold"]))] = ck["state_dict"]
            run_args.setdefault(rd.name, ck["args"])
        print(f"loaded {len(files)} folds from {rd.name}", flush=True)

    a0 = run_args[runs[0].name]
    for rd in runs[1:]:
        a = run_args[rd.name]
        for k in ("modalities", "spacing", "roi", "stride", "unfreeze_last", "dec_ch"):
            if list(np.atleast_1d(a[k])) != list(np.atleast_1d(a0[k])):
                raise SystemExit(f"{rd.name} disagrees with {runs[0].name} on {k!r}: "
                                 f"{a[k]} vs {a0[k]} -- these cannot share a backbone prefix")

    spacing = tuple(a0["spacing"])
    roi = tuple(a0["roi"])
    n_cand = int(args.n_candidates or a0["n_candidates"])

    print(f"\nloading cases @ {spacing} mm ...", flush=True)
    recs, cases = load_all(target_spacing=spacing)
    y = labels_of(recs)
    keep = [MODALITIES.index(m) for m in a0["modalities"]]
    for c in cases:
        c.images = np.ascontiguousarray(c.images[keep])
        c.modalities = tuple(a0["modalities"])
    print(f"{len(cases)} cases | {int(y.sum())} pos / {int((1 - y).sum())} neg | "
          f"{n_cand} proposals/case | rule {args.score_stat}\n", flush=True)

    folds = {rd.name: fold_of_case(rd, run_args[rd.name], len(cases), y) for rd in runs}
    for rd in runs:
        print(f"  {rd.name}: fold assignment {list(folds[rd.name])}", flush=True)

    backbone, dtype = load_backbone(args.config or a0["config"],
                                    args.ckpt or a0["ckpt"], device)
    depth = len(backbone.blocks)
    n_unfrozen = int(a0.get("unfreeze_last", 0))
    split = max(0, depth - n_unfrozen)
    meta = {"roi": list(roi), "stride": int(a0["stride"]), "n_candidates": n_cand,
            "n_unfrozen": n_unfrozen, "score_stat": args.score_stat,
            "smooth_sigma": args.smooth_sigma, "spacing": list(spacing)}
    voxel_mm3 = float(np.prod(spacing))
    maps_dir = Path(args.save_maps) if args.save_maps else None
    if maps_dir:
        maps_dir.mkdir(parents=True, exist_ok=True)

    names = [rd.name for rd in runs]
    per_case, t_start = [], time.time()

    for i, case in enumerate(cases):
        t0 = time.time()

        # the K models that held THIS case out -- one per run
        nets, tails = [], []
        for name in names:
            sd = ckpts[(name, int(folds[name][i]))]
            net = MultiModalDenseLesionNet(
                backbone, n_modalities=len(a0["modalities"]), dec_ch=a0["dec_ch"],
                stride=a0["stride"], freeze_backbone=(n_unfrozen == 0),
                cls_head=a0["cls_head"], n_unfrozen=n_unfrozen,
                train_patch_embed=a0.get("train_patch_embed", False))
            load_slim(net, sd)
            # snapshot this fold's trained tail out of the shared backbone before the
            # next fold's load_slim overwrites those blocks (same trick as predict.py)
            if n_unfrozen > 0:
                tails.append(copy.deepcopy(torch.nn.ModuleList(
                    [backbone.blocks[b] for b in range(split, depth)])).to(device).eval())
            else:
                tails.append(None)
            nets.append(net.to(device).eval())

        pred = CascadePredictor([backbone], nets, meta, device, dtype, n_cand,
                                tails=tails if n_unfrozen > 0 else None)

        coords, _ = propose(case, n_cand)
        full = np.zeros(case.shape, dtype=np.float32)
        per_roi_single = []     # [n_roi][K] each member's own score for that ROI
        per_roi_mapavg = []     # [n_roi]    score of the averaged map (container rule)
        saved = []

        for c in coords:
            img, _ = extract(case, c, roi)
            probs = pred._roi_probs(img)                       # K maps, prefix shared
            per_roi_single.append([roi_score(p, voxel_mm3, args.score_stat,
                                             smooth_sigma=args.smooth_sigma) for p in probs])
            mean_prob = np.mean(probs, axis=0)
            per_roi_mapavg.append(roi_score(mean_prob, voxel_mm3, args.score_stat,
                                            smooth_sigma=args.smooth_sigma))
            stitch(full, mean_prob, c, roi, case.shape)
            if maps_dir:
                saved.append(np.stack(probs).astype(np.float16))

        full = np.where(case.mask, full, 0.0)
        S = np.asarray(per_roi_single, dtype=np.float64)       # (n_roi, K)
        M = np.asarray(per_roi_mapavg, dtype=np.float64)       # (n_roi,)

        row = {
            "subject": case.subject, "label": int(case.label), "n_proposals": len(coords),
            # each member alone, scored exactly as the container scores one model
            "single": {name: float(S[:, k].max()) for k, name in enumerate(names)},
            # average the MAPS, then score -- what the container actually ships
            "map_avg": float(M.max()),
            # average the K scores of each ROI, then take the best ROI
            "score_avg_roi": float(S.mean(axis=1).max()),
            # each member's own case score, averaged -- the proxy computed from report.json
            "score_avg_case": float(S.max(axis=0).mean()),
            "max_over_models": float(S.max()),
            "median_over_models_roi": float(np.median(S, axis=1).max()),
        }
        if case.seg is not None and case.seg.sum() > 0:
            gt = case.seg > 0
            row["max_in_gt"] = float(full[gt].max())
            row["global_max"] = float(full.max())
            pred_bin = (full > 0.5) & case.mask
            row["dice"] = dice(pred_bin, gt)
            d = lesion_detection(pred_bin, gt)
            row.update({k: d[k] for k in ("detected", "n_lesions")})
        per_case.append(row)

        if maps_dir:
            np.savez_compressed(maps_dir / f"{case.subject}.npz",
                                probs=np.stack(saved), coords=np.asarray(coords),
                                models=np.array(names))

        extra = (f" max_in_gt={row['max_in_gt']:.3f} dice={row['dice']:.3f} "
                 f"det={row['detected']}/{row['n_lesions']}") if "dice" in row else ""
        print(f"  {case.subject} label={case.label} map_avg={row['map_avg']:.4f} "
              f"score_avg={row['score_avg_roi']:.4f}{extra}  ({time.time() - t0:.0f}s)",
              flush=True)

        del pred, nets, tails
        torch.cuda.empty_cache()

    # ---- self-check against the validated sweep ------------------------------ #
    # sweep_cascade dumped per-ROI stats from these same weights over these same
    # proposals. If our recomputed per-case cc0.5_conf does not reproduce it, the fold
    # assignment or the inference path is wrong and every number below is void.
    print("\n=== self-check vs sweep_stats_n50.json ===")
    checked = False
    for rd in runs:
        f = rd / f"sweep_stats_n50.json"
        if not f.exists():
            print(f"  {rd.name}: no sweep stats, skipped")
            continue
        d = json.load(open(f))
        diffs = []
        for r in per_case:
            if r["subject"] not in d:
                continue
            want = max(x["cc0.5_conf"] for x in d[r["subject"]]["rois"])
            diffs.append(abs(r["single"][rd.name] - want))
        if diffs:
            checked = True
            bad = max(diffs)
            print(f"  {rd.name}: max |recomputed - saved| = {bad:.4f} over {len(diffs)} cases"
                  f"   {'OK' if bad < 0.02 else '*** MISMATCH -- numbers below are void ***'}")
    if not checked:
        print("  (no run had saved sweep stats; nothing verified)")

    # ---- aggregate ----------------------------------------------------------- #
    rules = ["map_avg", "score_avg_roi", "score_avg_case", "max_over_models",
             "median_over_models_roi"]
    label = {"map_avg": "ensemble: average MAPS (CONTAINER)",
             "score_avg_roi": "ensemble: average scores per ROI",
             "score_avg_case": "ensemble: average case scores",
             "max_over_models": "ensemble: max over models",
             "median_over_models_roi": "ensemble: median over models"}
    yy = np.array([r["label"] for r in per_case], dtype=float)

    print(f"\n=== pooled out-of-fold, {len(per_case)} cases, rule {args.score_stat} ===")
    print(f"{'aggregation':38s} {'AUROC':>7s}  {'95% CI':>16s}")
    results = {}
    for name in names:
        s = np.array([r["single"][name] for r in per_case])
        auc, lo, hi = auroc_ci(yy, s)
        results[f"single:{name}"] = {"auroc": auc, "ci": [lo, hi]}
        print(f"{'single: ' + name:38s} {auc:7.4f}  [{lo:.3f}, {hi:.3f}]")
    for rule in rules:
        s = np.array([r[rule] for r in per_case])
        auc, lo, hi = auroc_ci(yy, s)
        results[rule] = {"auroc": auc, "ci": [lo, hi]}
        print(f"{label[rule]:38s} {auc:7.4f}  [{lo:.3f}, {hi:.3f}]")

    seg = [r for r in per_case if "dice" in r]
    if seg:
        det = sum(r["detected"] for r in seg)
        tot = sum(r["n_lesions"] for r in seg)
        lesion = {"cases_with_detection": sum(1 for r in seg if r["detected"] > 0),
                  "n_positive": len(seg),
                  "cases_with_response_in_gt": sum(1 for r in seg if r["max_in_gt"] > 0.5),
                  "detected": det, "n_lesions": tot,
                  "mean_dice": float(np.mean([r["dice"] for r in seg])),
                  "mean_max_in_gt": float(np.mean([r["max_in_gt"] for r in seg]))}
        results["lesion_ensemble_map_avg"] = lesion
        print("\n--- lesion behaviour of the averaged map (the low-variance metrics) ---")
        print(f"  cases with a lesion detected      {lesion['cases_with_detection']}/{len(seg)}")
        print(f"  cases with p>0.5 inside the GT    {lesion['cases_with_response_in_gt']}/{len(seg)}")
        print(f"  mean max_in_gt                    {lesion['mean_max_in_gt']:.3f}")
        print(f"  component detection               {det}/{tot}   mean Dice {lesion['mean_dice']:.3f}")
        print("  (single-model reference, unfreeze-12 5-fold: 18/101 components, Dice 0.351,")
        print("   11/13 cases responding -- a DROP here means the 0.5 vote threshold is")
        print("   suppressing lesions that a minority of members found.)")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"runs": names, "meta": meta, "results": results,
                               "per_case": per_case}, indent=2))
    print(f"\nwrote {out}   ({(time.time() - t_start) / 60:.1f} min total)")


if __name__ == "__main__":
    main()

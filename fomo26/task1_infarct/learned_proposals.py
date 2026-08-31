"""Stage-1 proposals from the MODEL instead of the physics map.

Motivation. The cascade can only score what `physics.propose` hands it, and that is a
hard sensitivity ceiling: sub-09's lesion sits at physics rank 133, so no practical N
recovers it. Replacing the proposal source with the network removes that ceiling while
keeping the property that makes the cascade honest -- every score still comes from a
specific location we can inspect, unlike whole-image classification, which cannot miss
a lesion only because it never looks for one.

Design, and why it is cheap:

  stage 1  tile the brain with NON-OVERLAPPING windows (~36 for a 130x165x140 mm brain
           at our ROI), run the trained model on each, stitch a coarse probability map
  stage 2  take the top-N local maxima of that map as proposals and re-score those ROIs

Total ~36 + N windows, against 50 for the physics cascade, so the comparison is roughly
compute-matched rather than buying recall with brute force.

No retraining is needed: the fold models trained on physics proposals are reused as
their own proposal generator. That makes this a pure inference-time A/B -- any change
is attributable to the proposal source alone.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from fomo26.common.backbone import load_backbone
from fomo26.task1_infarct.candidates import local_maxima
from fomo26.task1_infarct.cascade import extract, propose
from fomo26.task1_infarct.data import MODALITIES, load_all, labels_of
from fomo26.task1_infarct.model import MultiModalDenseLesionNet, load_slim
from fomo26.task1_infarct.sweep_cascade import roi_stats


def tile_centers(shape, roi, overlap=0.0):
    """Non-overlapping (or lightly overlapping) tiling that covers the volume."""
    step = [max(1, int(round(r * (1 - overlap)))) for r in roi]
    axes = []
    for s, r, st in zip(shape, roi, step):
        last = max(r // 2, s - r // 2)
        cs = list(range(r // 2, last, st)) or [r // 2]
        if cs[-1] != last:
            cs.append(last)
        axes.append(cs)
    return [(a, b, c) for a in axes[0] for b in axes[1] for c in axes[2]]


@torch.no_grad()
def coarse_map(net, case, roi, device, zoom=1, overlap=0.0):
    """Stage 1: tile the brain and stitch the model's probability map (max-combine)."""
    full = np.zeros(case.shape, dtype=np.float32)
    for c in tile_centers(case.shape, roi, overlap):
        img, _ = extract(case, c, roi, zoom)
        x = torch.from_numpy(img)[None].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(x)
        s = out["seg"]
        s = s[0] if isinstance(s, list) else s
        p = torch.sigmoid(s.float())[0, 0].cpu().numpy()
        if zoom > 1:      # bring the zoomed patch back to base-grid coordinates
            p = ndimage.zoom(p, (1 / zoom, 1 / zoom, 1.0), order=1)
        src, dst = [], []
        for ax in range(3):
            lo = int(c[ax]) - roi[ax] // 2
            s0, s1 = max(0, lo), min(case.shape[ax], lo + roi[ax])
            dst.append(slice(s0, s1)); src.append(slice(s0 - lo, s0 - lo + (s1 - s0)))
        full[tuple(dst)] = np.maximum(full[tuple(dst)], p[tuple(src)])
    return np.where(case.mask, full, 0.0), len(tile_centers(case.shape, roi, overlap))


def learned_propose(prob, mask, spacing, n=20, min_sep_mm=8.0):
    coords, vals = local_maxima(prob, mask, spacing, min_sep_mm)
    return coords[:n], vals[:n]


def hit_rank(coords, gt, spacing, tol_mm=5.0):
    """1-based rank of the first proposal within tol of the lesion; None if never."""
    if not len(coords) or not gt.any():
        return None
    sp = np.broadcast_to(np.asarray(spacing, float).ravel(), (3,))
    d = ndimage.distance_transform_edt(~gt, sampling=sp)
    for r, c in enumerate(coords, 1):
        if d[tuple(c)] <= tol_mm:
            return r
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run_dir", default="work_dir/fomo26_task1/cascade_v11_synth")
    ap.add_argument("--n", type=int, default=20, help="stage-2 proposals to keep")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    ta = torch.load(run_dir / "fold0.pth", map_location="cpu", weights_only=False)["args"]
    roi, zoom = tuple(ta["roi"]), int(ta.get("zoom", 1))
    vox = float(np.prod(ta["spacing"])) / (zoom ** 2)

    recs, cases = load_all(target_spacing=tuple(ta["spacing"]))
    y = labels_of(recs)
    keep = [MODALITIES.index(m) for m in ta["modalities"]]
    for c in cases:
        c.images = np.ascontiguousarray(c.images[keep]); c.modalities = tuple(ta["modalities"])

    backbone, _ = load_backbone(ta["config"], ta["ckpt"], args.device)
    skf = StratifiedKFold(n_splits=ta["folds"], shuffle=True, random_state=ta["seed"])
    rows = {}
    for fold, (_, va) in enumerate(skf.split(np.zeros(len(y)), y)):
        ck = torch.load(run_dir / f"fold{fold}.pth", map_location="cpu", weights_only=False)
        net = MultiModalDenseLesionNet(
            backbone, n_modalities=len(ta["modalities"]), dec_ch=ta["dec_ch"],
            stride=ta["stride"], freeze_backbone=True, cls_head=ta["cls_head"],
            n_unfrozen=ta.get("unfreeze_last", 0))
        load_slim(net, ck["state_dict"]); net = net.to(args.device).eval()

        for i in va:
            c = cases[i]
            cmap, ntiles = coarse_map(net, c, roi, args.device, zoom)
            lc, _ = learned_propose(cmap, c.mask, c.spacing, args.n)
            pc, _ = propose(c, args.n)
            gt = (c.seg > 0) if c.seg is not None else np.zeros(c.shape, bool)

            # stage 2: re-score the learned proposals exactly as the container would
            stats = []
            for cc in lc:
                img, _ = extract(c, cc, roi, zoom)
                x = torch.from_numpy(img)[None].to(args.device)
                # no_grad: the fold models have trainable blocks, so without it autograd
                # tracks the graph and .numpy() refuses on a grad-requiring tensor
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    out = net(x)
                sg = out["seg"]; sg = sg[0] if isinstance(sg, list) else sg
                stats.append(roi_stats(torch.sigmoid(sg.float())[0, 0].cpu().numpy(), vox))

            rows[c.subject] = {
                "label": int(c.label), "n_tiles": ntiles,
                "rank_learned": hit_rank(lc, gt, c.spacing),
                "rank_physics": hit_rank(pc, gt, c.spacing),
                "stats": stats,
            }
            print(f"  {c.subject} label={c.label} tiles={ntiles} "
                  f"rank(learned)={rows[c.subject]['rank_learned']} "
                  f"rank(physics)={rows[c.subject]['rank_physics']}", flush=True)
        del net; torch.cuda.empty_cache()

    subs = sorted(rows); yv = np.array([rows[s]["label"] for s in subs])
    pos = [s for s in subs if rows[s]["label"] == 1]
    for src in ("learned", "physics"):
        hit = [rows[s][f"rank_{src}"] for s in pos]
        for N in (5, 10, 20):
            k = sum(1 for r in hit if r is not None and r <= N)
            print(f"recall@{N:<3} {src:8}: {k}/{len(pos)}", end="   ")
        print()
    S = np.array([max((x["cc0.5_conf"] for x in rows[s]["stats"]), default=0.0) for s in subs])
    print(f"\nAUROC with LEARNED proposals (cc0.5_conf/max): {roc_auc_score(yv, S):.3f}")
    print("  (physics proposals, same models, same rule: 0.928)")
    if args.out:
        Path(args.out).write_text(json.dumps(rows))


if __name__ == "__main__":
    main()

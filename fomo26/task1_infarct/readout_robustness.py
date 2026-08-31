#!/usr/bin/env python
"""Which case-scoring rule survives a DOMAIN SHIFT, measured offline.

Motivation. Our estimator behaves as `AUROC ~= 0.5 + 0.5*p_detect` because the
shipped rule (`cc0.5_conf`) is a THRESHOLDED statistic: a case with no cluster
above p=0.5 anywhere scores exactly 0.0, and every such case lands in one big
tied block (locally: all 8 negatives + sub-09). Inverting the leaderboard's
0.721 gives p_detect ~= 0.44 on the Denmark cases vs 0.77 locally on India.

The obvious mechanism for that drop is not that the network stops responding,
but that it responds LESS CONFIDENTLY on an unseen scanner/population -- which
a fixed 0.5 threshold converts into an outright zero. This script simulates
exactly that and asks which read-out degrades slowest.

Simulation: p' = sigmoid(logit(p) - delta), applied per voxel BEFORE smoothing,
for delta in a sweep. A uniform logit shift is the simplest form of
"the same ranking, less confident"; it leaves any threshold-FREE rule's ordering
untouched by construction and progressively empties any thresholded one.

Reads the cached out-of-fold per-ROI maps (`oof_ens_maps/`, 3 members x 50
proposals x 21 cases) so it needs no GPU and no re-inference.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from fomo26.task1_infarct.data import find_cases

MAPS = Path("work_dir/fomo26_task1/oof_ens_maps")
VOXEL_MM3 = 0.5 * 0.5 * 1.0
CAP = 2000.0
DELTAS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
THRS = [0.5, 0.25, 0.1]


def auroc(y, s):
    y = np.asarray(y, float)
    s = np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    d = pos[:, None] - neg[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)


def shift(p, delta):
    """p -> sigmoid(logit(p) - delta), numerically safe at the float16 rails."""
    if delta == 0.0:
        return p
    q = np.clip(p.astype(np.float32), 1e-6, 1 - 1e-6)
    return 1.0 / (1.0 + np.exp(-(np.log(q / (1 - q)) - delta)))


def roi_stats(prob, smooth=1.0):
    """All read-outs for one ROI map, computed from one smoothing pass."""
    ps = ndimage.gaussian_filter(prob.astype(np.float32), sigma=smooth) if smooth else prob
    out = {}
    for thr in THRS:
        hot = ps >= thr
        lab, n = ndimage.label(hot)
        if n == 0:
            out[f"cc{thr}_conf"] = 0.0
            out[f"cc{thr}_mm3"] = 0.0
            continue
        sizes = np.bincount(lab.ravel())[1:]
        j = int(np.argmax(sizes))
        mm3 = float(sizes[j] * VOXEL_MM3)
        out[f"cc{thr}_conf"] = float(ps[lab == (j + 1)].mean() * min(mm3, CAP) / CAP)
        out[f"cc{thr}_mm3"] = mm3
    # threshold-FREE rules: no cliff, nothing can collapse to a tied zero
    flat = np.sort(ps.ravel())
    out["softmass"] = float(ps.sum() * VOXEL_MM3)          # total expected lesion volume
    out["p999"] = float(flat[int(0.999 * flat.size)])       # high quantile of the map
    out["top500"] = float(flat[-500:].mean())               # ~coherent peak, no threshold
    return out


def case_scores(name, delta, smooth=1.0):
    z = np.load(MAPS / f"{name}.npz")
    probs = z["probs"]                                      # (N, K, *roi)
    per_roi = {}
    for i in range(probs.shape[0]):
        for k in range(probs.shape[1]):
            st = roi_stats(shift(probs[i, k], delta), smooth)
            for key, v in st.items():
                per_roi.setdefault(key, np.zeros((probs.shape[0], probs.shape[1])))
                per_roi[key][i, k] = v
    # score_avg: average the members' scores per ROI, then aggregate over proposals
    out = {}
    for key, arr in per_roi.items():
        roi = arr.mean(axis=1)
        out[f"{key}|max"] = float(roi.max())
        out[f"{key}|mean5"] = float(np.sort(roi)[-5:].mean())
    return out


def main():
    cases = {r["subject"]: r for r in find_cases()}
    names = sorted(n for n in cases if (MAPS / f"{n}.npz").is_file())
    y = [int(cases[n]["label"]) for n in names]
    print(f"{len(names)} cases, {sum(y)} positive")

    rows = {}
    for delta in DELTAS:
        sc = {n: case_scores(n, delta) for n in names}
        keys = sorted(next(iter(sc.values())).keys())
        for key in keys:
            v = [sc[n][key] for n in names]
            a = auroc(y, v)
            nz = sum(1 for x in v if x <= 0.0)               # size of the tied-at-zero block
            posz = sum(1 for x, yy in zip(v, y) if x <= 0.0 and yy == 1)
            rows.setdefault(key, []).append((delta, a, nz, posz))
        print(f"  delta={delta} done", flush=True)

    print(f"\n{'rule':28s} " + " ".join(f"d={d:<4g}" for d in DELTAS) + "   zeros@d=0/1/2  posZ@2")
    order = sorted(rows, key=lambda k: -np.mean([r[1] for r in rows[k]]))
    for key in order:
        r = rows[key]
        aur = " ".join(f"{x[1]:.3f}" for x in r)
        z0, z1, z2 = r[0][2], r[2][2], r[4][2]
        print(f"{key:28s} {aur}   {z0:2d}/{z1:2d}/{z2:2d}       {r[4][3]}")

    Path("work_dir/fomo26_task1/readout_robustness.json").write_text(
        json.dumps({k: [{"delta": d, "auroc": a, "zeros": z, "pos_zeros": p}
                        for d, a, z, p in v] for k, v in rows.items()}, indent=2))


if __name__ == "__main__":
    main()

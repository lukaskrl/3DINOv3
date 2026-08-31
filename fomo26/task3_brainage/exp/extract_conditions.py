"""One extractor for every augmentation condition, any backbone, any stride, many taps.

Replaces five near-duplicate scripts (extract_blur_aug / blur_axis / rot / appearance /
strip) that each hard-coded `extract.CONFIG`/`CKPT` and a single tap. The open-track
entry needs a DIFFERENT backbone and the same 13 conditions, so the choice was to
duplicate them a sixth time or to parameterise once. This is the parameterised one, and
the condition bodies are copied verbatim from the originals so the shipped conditions
reproduce exactly.

Two things worth knowing:

* **Multiple taps are FREE.** A tap is a read-out of the residual stream at block i;
  reading blocks 5, 9 and 11 costs one forward to block 11, not three forwards. The
  only cost is disk. So always ask for the taps you might want.
* **Conditions have two SOURCES.** blur/rot operate on the cached, already-normalised
  [-1,1] volumes (`load_all`); appearance/strip/artefact operate on the raw
  `load_standardized` output because the corruption models something that happens
  BEFORE intensity normalisation, and normalising first would rescale it away.

    extract_conditions.py --backbone alldata --stride 6 --taps 5,9,11 \
                          --conditions blur_t1.0,app_noise --prefix t3o
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

sys.path.insert(0, "/home/lukas/projects/3Ddinov3")
from fomo26.common.backbone import load_backbone                              # noqa: E402
from fomo26.task3_brainage.data import (AIR, background_threshold, center_in_box,  # noqa: E402
                                        cohort_of, find_cases, load_all,
                                        load_standardized, percentile_norm, LR_AXIS)
from fomo26.task3_brainage.exp.appearance import corrupt                      # noqa: E402
from fomo26.task3_brainage.exp import artifacts                               # noqa: E402

OUT = "/tmp/claude-1000/-home-lukas-projects-3Ddinov3/f9326fa6-18c3-4cb8-9537-9c5c15df9497/scratchpad"

BACKBONES = {
    "fomo300k": ("/home/lukas/projects/3Ddinov3/work_dir/fomo300k/config.yaml",
                 "/home/lukas/projects/3Ddinov3/work_dir/fomo300k/teacher_213799.pth"),
    "alldata":  ("/home/lukas/projects/3Ddinov3/work_dir/alldata_ssl_v2/config.yaml",
                 "/home/lukas/projects/3Ddinov3/work_dir/alldata_ssl_v2/eval/"
                 "training_299999/teacher_checkpoint.pth"),
}

# The 13 conditions the methods-track model shipped, plus the three k-space artefacts.
SHIPPED = ["blur_t1.0", "blur_t2.0", "blur_t4.0", "blur_ax0_t4.0", "blur_ax1_t4.0",
           "rot_ax0_d10.0", "rot_ax0_d-15.0", "app_noise", "app_gamma0.7",
           "app_bias30", "app_clinical", "strip_e1", "strip_e2"]


def thick(a, spz, axis):
    """Acquire at `spz` mm along `axis`, then resample to 1 mm -- what inference does."""
    if spz <= 1.0:
        return a
    t = torch.from_numpy(np.ascontiguousarray(a))[None, None]
    low = list(a.shape)
    low[axis] = max(1, int(round(a.shape[axis] / spz)))
    lo = F.interpolate(t, size=tuple(low), mode="trilinear", align_corners=False)
    return F.interpolate(lo, size=tuple(a.shape), mode="trilinear",
                         align_corners=False)[0, 0].numpy()


def source_of(cond):
    return "vol" if cond.startswith(("blur_", "rot_")) else "raw"


def build(cond, i, vols, recs):
    """-> the preprocessed (D,H,W) volume for case `i` under condition `cond`."""
    if source_of(cond) == "vol":
        a = np.asarray(vols[i], dtype=np.float32)          # already 1 mm, [-1,1], boxed
        if cond.startswith("blur_"):
            p = cond[len("blur_"):]
            axis = 2
            if p.startswith("ax"):
                axis, p = int(p[2]), p.split("_", 1)[1]
            spz = float(p[1:])
            return a if spz <= 1.0 else center_in_box(percentile_norm(thick(a, spz, axis)))
        p = cond[len("rot_"):]                             # rot_ax0_d10.0
        axis = int(p[2]); deg = float(p.split("_d")[1])
        plane = tuple(x for x in range(3) if x != axis)
        r = ndimage.rotate(a, deg, axes=plane, reshape=False, order=1,
                           mode="constant", cval=AIR)
        return center_in_box(r)

    arr, _ = load_standardized(recs[i]["path"])
    rng = np.random.default_rng(2000 + i)                  # per-case, reproducible
    if cond.startswith("app_"):
        a = corrupt(arr, cond[len("app_"):], rng)
    elif cond.startswith("strip_e"):
        m = arr > background_threshold(arr)
        m = ndimage.binary_erosion(m, iterations=int(cond[len("strip_e"):]))
        a = np.where(m, arr, 0.0).astype(np.float32)
    elif cond.startswith("art_"):
        a = artifacts.apply(arr, cond[len("art_"):], rng)
    else:
        raise ValueError(cond)
    thr = background_threshold(a)
    return center_in_box(percentile_norm(a), mask=a > thr)


@torch.no_grad()
def tokens_multi(bb, x, stride, taps, pool=3):
    """Pooled tokens at several blocks from ONE forward. Mirrors extract._tokens."""
    w, b = bb.patch_embed.proj.weight, bb.patch_embed.proj.bias
    ns = bb.n_storage_tokens
    ac = w.dtype if w.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
    out = {}
    with torch.autocast("cuda", dtype=ac, enabled=x.is_cuda):
        f = F.conv3d(x, w, b, stride=stride)
        B, C, D, H, W = f.shape
        tok = f.permute(0, 2, 3, 4, 1).reshape(B, D * H * W, C)
        seq = [(bb.cls_token + 0 * bb.mask_token).expand(B, -1, -1)]
        if ns > 0:
            seq.append(bb.storage_tokens.expand(B, -1, -1))
        xx = torch.cat(seq + [tok], dim=1)
        for i in range(max(taps) + 1):
            rope = bb.rope_embed(D=D, H=H, W=W) if bb.rope_embed is not None else None
            xx = bb.blocks[i](xx, rope)
            if i in taps:
                p = bb.norm(xx)[:, ns + 1:, :].reshape(B, D, H, W, -1)
                p = p.permute(0, 4, 1, 2, 3).float()
                out[i] = F.adaptive_avg_pool3d(p, pool).flatten(1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="fomo300k", choices=sorted(BACKBONES))
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--taps", default="19")
    ap.add_argument("--conditions", default=",".join(SHIPPED))
    ap.add_argument("--prefix", default="t3c")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--pool", type=int, default=3)
    a = ap.parse_args()

    taps = [int(t) for t in a.taps.split(",")]
    conds = [c.strip() for c in a.conditions.split(",") if c.strip()]
    cfg, ckpt = BACKBONES[a.backbone]

    recs = find_cases()
    ages = np.array([r["age"] for r in recs], dtype=np.float32)
    coh = cohort_of(recs)
    need_vol = any(source_of(c) == "vol" for c in conds)
    vols = load_all()[1] if need_vol else None

    bb, _ = load_backbone(cfg, ckpt, a.device)
    bb.eval()
    print(f"backbone {a.backbone}: dim {bb.embed_dim}, {len(bb.blocks)} blocks, "
          f"patch {bb.patch_embed.proj.kernel_size[0]}, stride {a.stride}, taps {taps}",
          flush=True)
    if max(taps) >= len(bb.blocks):
        raise SystemExit(f"tap {max(taps)} >= depth {len(bb.blocks)}")

    for cond in conds:
        acc = {t: None for t in taps}
        t0 = time.time()
        for i in range(len(recs)):
            v = build(cond, i, vols, recs)
            x = torch.from_numpy(np.ascontiguousarray(v))[None, None].to(a.device)
            f = tokens_multi(bb, x, a.stride, taps, a.pool)
            g = tokens_multi(bb, torch.flip(x, dims=[2 + LR_AXIS]), a.stride, taps, a.pool)
            for t in taps:
                h = (0.5 * (f[t] + g[t]))[0].float().cpu().numpy()
                if acc[t] is None:
                    acc[t] = np.empty((len(recs), h.size), dtype=np.float32)
                acc[t][i] = h
            if i % 100 == 0:
                print(f"   {cond} {i}/{len(recs)} {time.time()-t0:.0f}s", flush=True)
        for t in taps:
            # One file per tap with key 'tta', so fit.py --features consumes it directly;
            # the stride is in the name because fit.check_stride reads it from there.
            np.savez(f"{OUT}/{a.prefix}_t{t}_s{a.stride}_{cond}.npz",
                     tta=acc[t], ages=ages, coh=coh)
        print(f"  saved {cond} ({len(taps)} taps) in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

"""Dense patch-feature clouds for the label-free correspondence probe.

WHY A CLOUD AND NOT A GRID
--------------------------
The metric is "nearest-neighbour match lands within `tol` mm of the reference
point". All that requires is, for every patch token, its feature vector and the
PHYSICAL CENTRE of what it looks at. Stitching windows into a regular feature
volume and then trilinearly resampling onto a 1 mm lattice (as the paper's table
caption describes) adds bookkeeping without adding localization information: the
argmax of an interpolated field still cannot resolve finer than the spacing
between token centres. So we keep a flat cloud of (feature, mm-centre) and search
it directly. Interpolation is a later refinement, not a prerequisite.

THE RESOLUTION CEILING -- READ THIS BEFORE TRUSTING ANY NUMBER
-------------------------------------------------------------
Token centres are `embed_stride * spacing` mm apart. With the pretrained stock
geometry (patch 16, stride 16) at 1 mm spacing that is **16 mm**, so a 5 mm
tolerance is unreachable no matter how good the features are -- the quantization
error alone is +-8 mm. `embed_stride` re-runs the pretrained patch-embed conv at
a shorter stride (the trick from seg/model_dense.py, zero new parameters), which
buys back localization:

    embed_stride 16 @ 1.0 mm -> 16 mm between token centres   (stock)
    embed_stride  8 @ 1.0 mm ->  8 mm
    embed_stride  4 @ 1.0 mm ->  4 mm   <- first setting where 5 mm is meaningful

`ceiling_mm()` reports this bound so a run cannot silently report a recall that
its own geometry made impossible. Always read it next to the recall.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from dinov3.eval.medical.seg.model_dense import dense_intermediate_layers


def ceiling_mm(embed_stride, spacing):
    """Half the distance between adjacent token centres: the smallest localization
    error achievable even with perfect features, since the match is snapped to a
    token centre. A tolerance below this cannot be met except by luck."""
    return 0.5 * embed_stride * spacing


def normalize_ct_window(vol, window=(-1000.0, 400.0)):
    """Pretraining's normalization: fixed HU window -> [0,1], unclamped.

    Matches seg/data.py CTWindowd and transforms_3d.ct_window_and_normalize. Use for
    CT. Deliberately NOT the probe's percentile scheme (see probe/core.py's
    correction note) -- correspondence is a fresh readout, so it starts matched to
    pretraining rather than inheriting that deviation.
    """
    lo, hi = float(window[0]), float(window[1])
    return (vol.float() - lo) / (hi - lo)


def normalize_percentile(vol, lo_p=0.05, hi_p=99.95):
    """Per-volume percentile -> [-1,1], clipped. For MRI/PET, where a fixed HU
    window is meaningless."""
    v = vol.float()
    lo, hi = np.percentile(v.numpy(), [lo_p, hi_p])
    return torch.clamp((v - lo) / (hi - lo + 1e-6) * 2 - 1, -1, 1)


def _window_starts(length, win, overlap):
    """Tile [0, length) with windows of `win`, stepping win-overlap, last window
    flush to the end (so the final voxels are covered, at the cost of re-seeing a
    little). Always returns at least one start."""
    if length <= win:
        return [0]
    step = max(1, win - overlap)
    starts = list(range(0, length - win + 1, step))
    if starts[-1] != length - win:
        starts.append(length - win)
    return starts


@torch.no_grad()
def token_cloud(backbone, vol, spacing, *, embed_stride=8, window=96, overlap=16,
                tap=None, device="cuda:0", fg_min=None, max_tokens=400_000):
    """Patch-feature cloud for one volume.

    Args:
        vol: (1, D, H, W) ALREADY normalized and already at isotropic `spacing`.
        spacing: isotropic voxel size in mm (used only to convert to physical units).
        embed_stride: patch-embed conv stride. 16 = stock pretrained geometry;
            8 / 4 give finer token centres at more compute. See ceiling_mm().
        window: cubic ViT input side in voxels. Attention is O(tokens^2) and tokens
            grow with the cube of this, so it stays small and the volume is tiled.
        overlap: voxel overlap between adjacent windows.
        tap: block index to read features from; None -> last block.
        fg_min: if set, drop tokens whose receptive field's mean intensity is below
            this (air). Cuts the cloud hard on background-dominated volumes and
            removes candidates that can only ever be false matches.

    Returns:
        feats: (N, C) float32, L2-NORMALIZED (so a dot product is cosine).
        coords: (N, 3) float32, physical mm centre of each token, in the volume's
            own voxel frame scaled by `spacing` (axis order = vol's D,H,W).
    """
    assert vol.ndim == 4 and vol.shape[0] == 1, f"expected (1,D,H,W), got {tuple(vol.shape)}"
    D, H, W = vol.shape[1:]
    kernel = backbone.patch_embed.proj.weight.shape[-1]
    taps = [len(backbone.blocks) - 1 if tap is None else tap]

    feats_all, coords_all = [], []
    for od in _window_starts(D, window, overlap):
        for oh in _window_starts(H, window, overlap):
            for ow in _window_starts(W, window, overlap):
                patch = vol[:, od:od + window, oh:oh + window, ow:ow + window]
                # a flush-to-end window is full size by construction; a volume smaller
                # than `window` on some axis is padded with air so the conv still tiles
                pad = [0, 0, 0, 0, 0, 0]
                for ax, L in enumerate(patch.shape[1:]):
                    if L < window:
                        pad[(2 - ax) * 2 + 1] = window - L
                if any(pad):
                    patch = F.pad(patch[None], pad, value=-1.0)[0]
                x = patch[None].to(device)                      # (1,1,w,w,w)
                fmap = dense_intermediate_layers(backbone, x, taps, stride=embed_stride)[0]
                f = fmap[0]                                     # (C, d, h, w)
                C, d, h, w = f.shape
                f = f.permute(1, 2, 3, 0).reshape(-1, C)         # (n, C)

                # token (i,j,k) sees voxels [i*s, i*s+kernel) -> centre i*s + (kernel-1)/2
                half = (kernel - 1) / 2.0
                gi = torch.arange(d, dtype=torch.float32) * embed_stride + half + od
                gj = torch.arange(h, dtype=torch.float32) * embed_stride + half + oh
                gk = torch.arange(w, dtype=torch.float32) * embed_stride + half + ow
                cc = torch.stack(torch.meshgrid(gi, gj, gk, indexing="ij"), dim=-1)
                cc = cc.reshape(-1, 3) * spacing                 # -> mm

                keep = torch.ones(cc.shape[0], dtype=torch.bool)
                # drop tokens whose centre fell in the air padding of a short axis
                for ax, L in enumerate((D, H, W)):
                    keep &= cc[:, ax] <= (L - 1) * spacing
                if fg_min is not None:
                    pooled = F.avg_pool3d(patch[None], kernel_size=kernel,
                                          stride=embed_stride, ceil_mode=True)[0, 0]
                    pooled = pooled[:d, :h, :w].reshape(-1).cpu()
                    keep &= pooled >= fg_min
                if keep.any():
                    feats_all.append(F.normalize(f[keep.to(f.device)], dim=-1).cpu())
                    coords_all.append(cc[keep])

    if not feats_all:
        return torch.zeros(0, 1), torch.zeros(0, 3)
    feats = torch.cat(feats_all).float()
    coords = torch.cat(coords_all).float()
    if feats.shape[0] > max_tokens:                              # guard the O(N) search
        sel = torch.randperm(feats.shape[0])[:max_tokens]
        feats, coords = feats[sel], coords[sel]
    return feats, coords


def nn_match(query_feats, target_feats, target_coords, chunk=4096):
    """Cosine nearest neighbour of each query among the target cloud.

    Both feature sets must already be L2-normalized (token_cloud does this), so a
    matmul IS cosine similarity.

    Returns (matched_coords (Q,3) mm, similarity (Q,)).
    """
    out_c, out_s = [], []
    for i in range(0, query_feats.shape[0], chunk):
        sim = query_feats[i:i + chunk] @ target_feats.T           # (q, N)
        s, j = sim.max(dim=1)
        out_c.append(target_coords[j])
        out_s.append(s)
    return torch.cat(out_c), torch.cat(out_s)


def nearest_token(coords, point_mm):
    """Index of the token centre closest to `point_mm` -- how a landmark given in mm
    becomes a query. The residual distance is the unavoidable snapping error and is
    bounded by ceiling_mm()."""
    p = torch.as_tensor(point_mm, dtype=torch.float32)
    return int(torch.linalg.norm(coords - p, dim=1).argmin())

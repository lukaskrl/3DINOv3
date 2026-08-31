"""Frozen dense features for Task 5, with cortex-restricted pooling.

The ONE definition of the deep feature vector, imported by both `fit.py` and
`predict.py`. Keeping it in a single module is deliberate: fitted coefficients
are only meaningful against the exact feature construction they were fitted on,
and a silent drift between training and container inference produces a model
that loads cleanly and predicts nonsense (task 3 paid for this lesson once).

The spec, and why:

    stride 8/4   re-runs the pretrained 16^3 patch-embed conv at reduced stride,
                 zero new parameters, RoPE-3D regenerates positions natively.
                 Task 3 measured this as the single biggest lever and found it
                 had not saturated by stride 4; task 1 found resolution beats
                 capacity for small targets. Polymicrogyria lives at 2-5 mm --
                 a native stride-16 token spans 4096 mm^3 at 1 mm, so the entire
                 signal is sub-token before the transformer sees it.
    layer 19     of 24, inherited from task 3 where depth was nearly flat over
                 layers 11-23. Swept here rather than assumed.
    ribbon pool  the departure from task 3. Tokens are weighted by how much
                 cortical grey matter falls in their receptive field, instead of
                 being averaged over the whole box. A global pool is exactly what
                 a shortcut-hunting model wants -- it can read skull, scalp, neck
                 and box occupancy. Ribbon pooling makes everything outside the
                 cortex invisible, which is the point of a task whose confound
                 was field of view.
    flip-TTA     average the features of the volume and its left-right mirror.
                 Free here: polymicrogyria is not a lateralized target, and the
                 canonical box is symmetric about the mirror axis by construction.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from fomo26.task5.spec import (CKPT_METHODS, CONFIG_METHODS, EMBED_DIM,  # noqa: F401
                               LR_AXIS, PATCH, POOL, STRIDE, TAP)


@torch.no_grad()
def _token_grids(bb, x, stride=STRIDE, taps=(TAP,)):
    """(1, 1, D, H, W) -> {tap: (C, d, h, w)} token features, one forward for all taps.

    Sweeping depth is otherwise a separate forward per layer, and the forward is
    the expensive part -- the blocks are a prefix chain, so every tap is a
    by-product of running to the deepest one. `_token_grid` is the single-tap
    wrapper; both go through this so the sweep and the shipped path cannot drift.
    """
    taps = sorted(set(int(t) for t in taps))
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
                out[i] = p.permute(0, 4, 1, 2, 3).float()[0]   # (C, d, h, w)
    return out


def _token_grid(bb, x, stride=STRIDE, tap=TAP):
    """(1, 1, D, H, W) -> (C, d, h, w) token features from transformer block `tap`."""
    return _token_grids(bb, x, stride, (tap,))[int(tap)]


def backbone_patch(bb):
    """Patch-embed kernel of `bb`, in voxels.

    A property of the checkpoint, never a constant: fomo300k is 16^3, the
    open-track alldata_ssl_v2 is 8^3. `token_weights` needs the true kernel --
    with the wrong one the avg-pool grid does not match the token grid, the
    interpolate fallback silently papers over it, and every token's ribbon weight
    is then smeared over the wrong receptive field.
    """
    return int(bb.patch_embed.proj.weight.shape[-1])


def token_weights(mask, grid_shape, stride=STRIDE, patch=PATCH):
    """Fraction of each token's receptive field covered by `mask` -> (d, h, w).

    Average-pooling the mask with kernel `patch` and stride `stride` is exactly
    the receptive field of the patch-embed conv, so the weight of a token is the
    literal share of cortex it looks at.
    """
    m = torch.as_tensor(np.ascontiguousarray(mask), dtype=torch.float32)[None, None]
    w = F.avg_pool3d(m, kernel_size=patch, stride=stride)[0, 0]
    if tuple(w.shape) != tuple(grid_shape):
        w = F.interpolate(w[None, None], size=tuple(grid_shape),
                          mode="trilinear", align_corners=False)[0, 0]
    return w


def _weighted_pool(tok, wts, pool=POOL):
    """(C, d, h, w) tokens + (d, h, w) weights -> (C * (pool^3 + 1),) vector.

    A whole-ribbon mean, then a `pool`^3 grid of ribbon-weighted regional means.
    The grid is kept because polymicrogyria is focal: a whole-brain mean dilutes
    a lesion occupying a few percent of the cortex, while a regional mean does
    not. The grid cells are anatomically comparable across subjects only because
    `canon.py` already put every brain in the same box.
    """
    C = tok.shape[0]
    w = wts[None]
    num = (tok * w).flatten(1).sum(1)
    den = w.flatten(1).sum(1).clamp_min(1e-6)
    glob = num / den
    num_g = F.adaptive_avg_pool3d(tok * w, pool)
    den_g = F.adaptive_avg_pool3d(w.expand_as(tok), pool).clamp_min(1e-6)
    grid = (num_g / den_g).flatten()
    return torch.cat([glob, grid]).double().cpu().numpy()


@torch.no_grad()
def features_from_volume(bb, vol, mask, device, stride=STRIDE, tap=TAP,
                         pool=POOL, tta=True, patch=None):
    """Canonical volume + cortex mask -> feature vector.

    `vol` is the `canon.canonicalize` output; `mask` selects the tokens that
    count -- pass the cortical ribbon for the ribbon pool, or the whole brain
    mask for the ablation arm.

    `tap` may be a sequence, in which case a {tap: vector} dict comes back and the
    whole depth sweep costs one forward instead of one per layer.
    """
    multi = not np.isscalar(tap)
    taps = [int(t) for t in (tap if multi else [tap])]
    patch = patch or backbone_patch(bb)
    x = torch.as_tensor(np.ascontiguousarray(vol), dtype=torch.float32)[None, None].to(device)
    grids = _token_grids(bb, x, stride, taps)
    feats = {}
    for t, tok in grids.items():
        wts = token_weights(mask, tok.shape[1:], stride, patch).to(tok.device)
        feats[t] = _weighted_pool(tok, wts, pool)
    if tta:
        xf = torch.flip(x, dims=[2 + LR_AXIS])
        mf = np.flip(np.ascontiguousarray(mask), axis=LR_AXIS).copy()
        for t, tok_f in _token_grids(bb, xf, stride, taps).items():
            wts_f = token_weights(mf, tok_f.shape[1:], stride, patch).to(tok_f.device)
            feats[t] = 0.5 * (feats[t] + _weighted_pool(tok_f, wts_f, pool))
    return feats if multi else feats[taps[0]]


def cortex_mask(vol, brain):
    """Cortical-ribbon mask from intensity thresholds inside the brain mask.

    Reuses `morphometry.tissue_classes`, so the ribbon the deep features pool
    over is the same object the anchor measures. Threshold-derived, never from a
    pretrained segmenter -- see the rules note in `morphometry.py`.
    """
    from fomo26.task5.morphometry import debias, tissue_classes
    v = debias(np.asarray(vol, np.float32), brain)
    _, gm, _ = tissue_classes(v, brain)
    return gm


def load_backbone_for_eval(device="cuda:0", config=CONFIG_METHODS, ckpt=CKPT_METHODS):
    from fomo26.common.backbone import load_backbone
    bb, _ = load_backbone(config, ckpt, device)
    return bb.eval()

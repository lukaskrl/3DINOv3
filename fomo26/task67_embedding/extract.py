"""Backbone readout for tasks 6 + 7.

One forward pass produces a SUPERSET of every candidate embedding, so the whole
sweep (layer tap x pooling grid x +/-CLS x conditioning x output dim) is derived
offline by pooling and linear algebra instead of by re-running the GPU. Only the
patch-embed stride requires a second pass.

    stride 8   re-runs the pretrained 16^3 patch-embed conv at half stride with
               ZERO new parameters. On task 3 this was the single biggest lever
               and it did not saturate (A->B MAE 9.73 at s16 -> 7.44 at s8 ->
               6.59 at s4).
    6^3 pool   6 is divisible by 3, 2 and 1, so 3^3 / 2^3 / global pooling are all
               exact averages of the stored grid -- no re-extraction to compare them.
    4 taps     depth was flat on tasks 3 and 5, but that was for age and for a
               cortical malformation; this task's targets are undisclosed, so the
               depth question is re-opened rather than assumed.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from fomo26.task67_embedding.spec import EMBED_DIM, LR_AXIS, POOL, STRIDE, TAP, TAPS

CONFIG = "/home/lukas/projects/3Ddinov3/work_dir/fomo300k/config.yaml"
CKPT = "/home/lukas/projects/3Ddinov3/work_dir/fomo300k/teacher_213799.pth"
OPEN_CONFIG = "/home/lukas/projects/3Ddinov3/work_dir/alldata_ssl_v2/config.yaml"
OPEN_CKPT = ("/home/lukas/projects/3Ddinov3/work_dir/alldata_ssl_v2/eval/"
             "training_299999/teacher_checkpoint.pth")


@torch.no_grad()
def _forward_taps(bb, x, stride=STRIDE, taps=TAPS, pool=POOL):
    """(1, 1, D, H, W) -> (n_taps, 1 + pool^3, C) float32 on CPU.

    Row 0 of each tap is the CLS token; the rest is the pool^3 grid flattened in
    (d, h, w) order.
    """
    w, b = bb.patch_embed.proj.weight, bb.patch_embed.proj.bias
    ns = bb.n_storage_tokens
    ac = w.dtype if w.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
    taps = tuple(sorted(taps))
    out = []
    with torch.autocast("cuda", dtype=ac, enabled=x.is_cuda):
        f = F.conv3d(x, w, b, stride=stride)
        B, C, D, H, W = f.shape
        tok = f.permute(0, 2, 3, 4, 1).reshape(B, D * H * W, C)
        seq = [(bb.cls_token + 0 * bb.mask_token).expand(B, -1, -1)]
        if ns > 0:
            seq.append(bb.storage_tokens.expand(B, -1, -1))
        xx = torch.cat(seq + [tok], dim=1)
        rope = bb.rope_embed(D=D, H=H, W=W) if bb.rope_embed is not None else None
        for i in range(max(taps) + 1):
            xx = bb.blocks[i](xx, rope)
            if i in taps:
                n = bb.norm(xx)
                cls = n[:, 0, :].float()
                p = (n[:, ns + 1:, :].reshape(B, D, H, W, -1)
                     .permute(0, 4, 1, 2, 3).float())
                g = F.adaptive_avg_pool3d(p, pool).reshape(B, -1, pool ** 3).transpose(1, 2)
                out.append(torch.cat([cls[:, None, :], g], dim=1))
    return torch.stack(out, dim=1)[0].cpu()


@torch.no_grad()
def superset_from_volume(bb, vol, device, stride=STRIDE, taps=TAPS, pool=POOL,
                         both=True):
    """Preprocessed (D, H, W) array in [-1, 1] -> (2, n_taps, 1 + pool^3, C) float32.

    Plane 0 is the volume as given; plane 1 is its left-right mirror, with the pooled
    grid mirrored BACK so left and right regions correspond. Storing both planes makes
    flip-TTA a free offline sweep axis (`derive(..., tta=True)` averages them) at the
    cost of disk only -- the flipped forward has to be computed either way.

    Flip-TTA is anatomically free for a whole-brain readout and it is variance
    reduction, which is what both the linear probe (80 SGD steps, 240 samples) and the
    fairness metric (max group disparity, dominated by small-group noise) reward.
    """
    x = torch.as_tensor(np.ascontiguousarray(vol), dtype=torch.float32)[None, None].to(device)
    f = _forward_taps(bb, x, stride, taps, pool)
    if not both:
        return f.numpy().astype(np.float32)[None]
    g = _forward_taps(bb, torch.flip(x, dims=[2 + LR_AXIS]), stride, taps, pool)
    n = g.shape[-1]
    grid = g[:, 1:, :].reshape(-1, pool, pool, pool, n).flip(1 + LR_AXIS)
    g = torch.cat([g[:, :1, :], grid.reshape(g.shape[0], pool ** 3, n)], dim=1)
    return torch.stack([f, g], dim=0).numpy().astype(np.float32)


def load_backbone_for_eval(device="cuda:0", config=CONFIG, ckpt=CKPT):
    from fomo26.common.backbone import load_backbone
    bb, _ = load_backbone(config, ckpt, device)
    return bb.eval()


# -------------------------------------------------------------------------
# deriving a candidate embedding from the stored superset
# -------------------------------------------------------------------------

def derive(sup, tap_index=0, pool_out=3, use_cls=True, use_grid=True, tta=True):
    """(2, n_taps, 1 + POOL^3, C) -> flat 1-D feature vector for one candidate.

    `pool_out` must divide POOL (6 -> 3, 2, 1 are exact averages of the stored grid).
    """
    sup = np.asarray(sup)
    a = sup.mean(axis=0) if (tta and sup.shape[0] > 1) else sup[0]
    a = a[tap_index]
    cls, grid = a[0], a[1:]
    parts = []
    if use_grid:
        p = grid.reshape(POOL, POOL, POOL, -1)
        if pool_out != POOL:
            assert POOL % pool_out == 0, f"{pool_out} must divide {POOL}"
            k = POOL // pool_out
            p = p.reshape(pool_out, k, pool_out, k, pool_out, k, -1).mean(axis=(1, 3, 5))
        parts.append(p.reshape(-1))
    if use_cls:
        parts.append(cls)
    return np.concatenate(parts).astype(np.float32)

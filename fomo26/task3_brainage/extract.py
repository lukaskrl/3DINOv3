"""The ONE definition of the deep feature vector. Used by both `fit.py` and `predict.py`.

Keeping this in a single module is deliberate: the fitted ridge coefficients are
only meaningful against the exact feature construction they were fitted on, and a
silent drift between training and container inference would produce a model that
loads cleanly and predicts nonsense.

The spec, and why each part is what it is (all measured, see README):

    stride 4      re-runs the pretrained 16^3 patch-embed conv at quarter stride,
                  1320 -> 68,265 tokens, ZERO new parameters. The single biggest
                  lever found: A->B MAE 9.73 (s16) -> 7.44 (s8) -> 6.86 (s6) ->
                  6.59 (s4). Gains decelerate but had not saturated. Costs
                  10.4 s/forward and 4.3 GiB -- SDPA keeps memory ~flat, so this
                  is compute-bound, and ~21 s/case with TTA fits the 120 s budget.
    layer 19      of 24. Depth is nearly flat (layers 11-23 within 0.15 MAE);
                  19 is marginally best on the shift-predictive protocol.
    3^3 pooling   beats global mean-pooling (age is regionally heterogeneous)
                  and edges out 2^3; 4^3 is no better on transfer.
    flip-TTA      average the features of the volume and its left-right mirror.
                  Worth ~0.3 MAE and +0.01 r. Anatomically free: age has no
                  lateralised target.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

# Constants live in spec.py, which has no third-party imports, so the container
# packaging step can verify them without needing torch (it runs on a different
# machine, under stock python3).
from fomo26.task3_brainage.spec import (FEATURE_DIM, LR_AXIS,  # noqa: F401
                                        POOL, STRIDE, TAP)

CONFIG = "/home/lukas/projects/3Ddinov3/work_dir/fomo300k/config.yaml"
CKPT = "/home/lukas/projects/3Ddinov3/work_dir/fomo300k/teacher_213799.pth"


@torch.no_grad()
def _tokens(bb, x, stride=STRIDE, tap=TAP, pool=POOL):
    """(B, 1, D, H, W) -> (B, C * pool^3) pooled tokens from block `tap`."""
    w, b = bb.patch_embed.proj.weight, bb.patch_embed.proj.bias
    ns = bb.n_storage_tokens
    ac = w.dtype if w.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
    with torch.autocast("cuda", dtype=ac, enabled=x.is_cuda):
        f = F.conv3d(x, w, b, stride=stride)
        B, C, D, H, W = f.shape
        tok = f.permute(0, 2, 3, 4, 1).reshape(B, D * H * W, C)
        seq = [(bb.cls_token + 0 * bb.mask_token).expand(B, -1, -1)]
        if ns > 0:
            seq.append(bb.storage_tokens.expand(B, -1, -1))
        xx = torch.cat(seq + [tok], dim=1)
        for i in range(tap + 1):
            rope = bb.rope_embed(D=D, H=H, W=W) if bb.rope_embed is not None else None
            xx = bb.blocks[i](xx, rope)
        p = bb.norm(xx)[:, ns + 1:, :].reshape(B, D, H, W, -1).permute(0, 4, 1, 2, 3).float()
        return F.adaptive_avg_pool3d(p, pool).flatten(1)


@torch.no_grad()
def features_from_volume(bb, vol, device, tta=True, spec=None):
    """Preprocessed (D, H, W) array in [-1, 1] -> float64 feature vector.

    `spec` is the {stride, tap, pool} dict recorded in model.json. Pass it. The
    module constants are only a default for callers that have no fitted model in
    hand (the extraction scripts); INFERENCE must take the spec from the model it
    is running, because the ridge coefficients are meaningless against any other
    feature construction. The two tracks ship different specs -- methods is
    stride 4 / tap 19 on a 24-block ViT-L, open is stride 6 / tap 3 on a 12-block
    ViT-B -- and spec.py resolves from the environment, which is NOT set inside
    the container. Reading it from model.json makes that impossible to get wrong:
    tap 19 on a 12-block backbone raises IndexError, but a stride mismatch alone
    would load cleanly and predict nonsense, which is the failure mode this whole
    package is built to prevent.
    """
    kw = {} if spec is None else {k: spec[k] for k in ("stride", "tap", "pool") if k in spec}
    x = torch.as_tensor(np.ascontiguousarray(vol), dtype=torch.float32)[None, None].to(device)
    f = _tokens(bb, x, **kw)
    if tta:
        f = 0.5 * (f + _tokens(bb, torch.flip(x, dims=[2 + LR_AXIS]), **kw))
    return f[0].double().cpu().numpy()


def load_backbone_for_eval(device="cuda:0", config=CONFIG, ckpt=CKPT):
    from fomo26.common.backbone import load_backbone
    bb, _ = load_backbone(config, ckpt, device)
    return bb.eval()


def extract_deep(paths, device="cuda:0", backbone=None, verbose=True):
    """NIfTI paths -> (N, FEATURE_DIM) feature matrix, using the production preprocessing."""
    from fomo26.task3_brainage.data import prepare_volume

    bb = backbone or load_backbone_for_eval(device)
    out = np.empty((len(paths), FEATURE_DIM), dtype=np.float64)
    for i, p in enumerate(paths):
        out[i] = features_from_volume(bb, prepare_volume(p), device)
        if verbose and i % 100 == 0:
            print(f"    deep features {i}/{len(paths)}", flush=True)
    return out

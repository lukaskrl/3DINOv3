"""Brain-age regressor over a partially-frozen 3D DINOv3 backbone.

Three design choices, each backed by a measurement on the 494 finetuning cases
(see README, "Measured baselines"):

* **Full-brain input at native 1 mm, not a downscaled cube.** Input resolution
  is the dominant knob: frozen mean-pooled tokens go 7.39 -> 6.42 MAE moving
  from 96^3 to 192^3. At 96^3 the whole brain is 6^3 = 216 tokens at ~1.7 mm,
  and the sulcal widening and ventricular margins that carry the age signal are
  simply not representable on that grid. Here the input is 160x192x176 at 1 mm
  (10x12x11 = 1320 tokens) and no resampling happens at all.

* **Spatially pooled tokens, never CLS alone.** Octant-pooled patch tokens beat
  both mean-pooling and CLS at every resolution tested, because atrophy is
  regionally heterogeneous and a single global vector discards where it is
  happening. `pool="octant"` is parameter-free and was the best frozen readout;
  `pool="attn"` learns the weighting instead.

* **Label-distribution learning, not a scalar regression head.** The failure
  mode of this task is shrinkage: a plain L1/MSE head trained on 494 cases
  predicts sd 9.0 against a true sd of 13.6 under cohort shift, i.e. it hedges
  toward the training mean, which costs both MAE and the correlation metric.
  Predicting a distribution over 1-year age bins and reading out its expectation
  keeps the head honest about spread -- it is a principled version of the
  variance penalties the FOMO25 runners-up bolted onto MSE. The auxiliary L1 on
  the expectation is what actually aligns training with the reported metric.
"""
from __future__ import annotations

import contextlib

import torch
import torch.nn as nn
import torch.nn.functional as F

AGE_MIN, AGE_MAX = 10.0, 95.0     # bin support, deliberately wider than the 19-80 labels


def forward_tokens(bb, x, n_unfrozen=0, stride=None, grad_ckpt=False):
    """(B, 1, D, H, W) -> (B, C, d, h, w) patch-token grid.

    Blocks [0, depth - n_unfrozen) run under `no_grad` and are detached; the rest
    carry gradients. Same prefix/tail split as `task1_infarct.model.dense_taps_partial`,
    for the same two reasons: activation memory is only retained for the trainable
    tail, and at inference the frozen prefix is identical across a fold ensemble so
    it can be computed once and shared.

    `stride` < 16 re-runs the pretrained 16^3 patch-embed conv at a finer stride,
    which raises token resolution with ZERO new parameters (RoPE-3D regenerates
    positions for the denser grid natively) -- the same trick Task 1 uses to make
    12-voxel lesions representable. Here it addresses the fact that a stride-16
    token at 1 mm spans 4096 mm^3, which is coarse relative to the sulcal and
    ventricular detail that carries the age signal. Cost is quadratic in token
    count: at 160x192x176, stride 16 gives 1320 tokens and stride 8 gives 9177.
    """
    pe = bb.patch_embed
    w, b = pe.proj.weight, pe.proj.bias
    stride = int(stride or w.shape[-1])
    depth = len(bb.blocks)
    split = max(0, depth - int(n_unfrozen))
    ns = bb.n_storage_tokens

    ac_dtype = w.dtype if w.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
    with torch.autocast("cuda", dtype=ac_dtype):
        # nullcontext, not enable_grad: inherit the ambient grad mode so inference
        # under torch.no_grad() still builds no graph.
        with torch.no_grad() if split > 0 else contextlib.nullcontext():
            feat = F.conv3d(x, w, b, stride=stride)
            B, C, D, H, W = feat.shape
            tok = feat.permute(0, 2, 3, 4, 1).reshape(B, D * H * W, C)
            seq = [(bb.cls_token + 0 * bb.mask_token).expand(B, -1, -1)]
            if ns > 0:
                seq.append(bb.storage_tokens.expand(B, -1, -1))
            seq.append(tok)
            xx = torch.cat(seq, dim=1)
            for i in range(split):
                rope = bb.rope_embed(D=D, H=H, W=W) if bb.rope_embed is not None else None
                xx = bb.blocks[i](xx, rope)
        if split > 0:
            xx = xx.detach()
        for i in range(split, depth):
            rope = bb.rope_embed(D=D, H=H, W=W) if bb.rope_embed is not None else None
            if grad_ckpt and xx.requires_grad:
                xx = torch.utils.checkpoint.checkpoint(bb.blocks[i], xx, rope, use_reentrant=False)
            else:
                xx = bb.blocks[i](xx, rope)
        xx = bb.norm(xx)

    p = xx[:, ns + 1:, :].reshape(B, D, H, W, -1).permute(0, 4, 1, 2, 3)
    return p.float()


class AttnPool(nn.Module):
    """Single-query attention pooling over the token grid."""

    def __init__(self, dim, heads=4):
        super().__init__()
        self.q = nn.Parameter(torch.randn(1, 1, dim) * dim ** -0.5)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)

    def forward(self, tok):                      # (B, N, C)
        out, _ = self.attn(self.q.expand(tok.shape[0], -1, -1), tok, tok)
        return out[:, 0]


class BrainAgeNet(nn.Module):
    """(B, 1, D, H, W) -> (bin logits (B, K), expected age (B,))."""

    def __init__(self, backbone, embed_dim=1080, pool="octant", n_unfrozen=0,
                 hidden=512, dropout=0.2, bin_width=1.0, sigma=2.0,
                 stride=None, grad_ckpt=False):
        super().__init__()
        self.backbone = backbone
        self.n_unfrozen = int(n_unfrozen)
        self.pool = pool
        self.sigma = float(sigma)
        self.stride = stride
        self.grad_ckpt = bool(grad_ckpt)

        centers = torch.arange(AGE_MIN + bin_width / 2, AGE_MAX, bin_width)
        self.register_buffer("centers", centers)
        K = centers.numel()

        if pool == "octant":
            feat_dim = embed_dim * 8
        elif pool == "attn":
            self.attnpool = AttnPool(embed_dim)
            feat_dim = embed_dim * 2          # attention-pooled + global mean
        else:
            raise ValueError(f"unknown pool {pool!r}")

        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, K),
        )

        for p in self.backbone.parameters():
            p.requires_grad = False
        if self.n_unfrozen > 0:
            for blk in self.backbone.blocks[len(self.backbone.blocks) - self.n_unfrozen:]:
                for p in blk.parameters():
                    p.requires_grad = True

    def features(self, x):
        g = forward_tokens(self.backbone, x, self.n_unfrozen,
                           stride=self.stride, grad_ckpt=self.grad_ckpt)   # (B, C, d, h, w)
        if self.pool == "octant":
            return F.adaptive_avg_pool3d(g, 2).flatten(1)
        tok = g.flatten(2).transpose(1, 2)                          # (B, N, C)
        return torch.cat([self.attnpool(tok), tok.mean(1)], dim=1)

    def forward(self, x):
        logits = self.head(self.features(x))
        age = (logits.softmax(-1) * self.centers).sum(-1)
        return logits, age

    def soft_targets(self, y):
        """Gaussian-smoothed label distribution over the age bins."""
        d = (self.centers[None] - y[:, None]) / self.sigma
        t = torch.exp(-0.5 * d ** 2)
        return t / t.sum(-1, keepdim=True).clamp_min(1e-12)

    def loss(self, logits, age, y, l1_weight=1.0):
        """KL(target || predicted) + L1 on the expectation.

        The KL term supplies dense gradient over the whole age axis (each case
        teaches every bin something), which is what keeps the predicted
        distribution from collapsing onto the training mean. The L1 term is what
        makes the objective agree with the reported metric.
        """
        logp = logits.log_softmax(-1)
        kl = F.kl_div(logp, self.soft_targets(y), reduction="batchmean")
        return kl + l1_weight * F.l1_loss(age, y), kl.detach()

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

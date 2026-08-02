"""PURE DINOv3-feature segmentation decoder. `run_seg.py`'s DEFAULT head.

It is the default because it is the head the FROZEN protocol is meant to report:
no part of it is a second network trained alongside the backbone, so a frozen Dice
here measures the representation. `model_vitadapter.py` scores higher but trains a
from-scratch multi-scale CNN fused into the ViT -- keep that for the fine-tuned
ceiling and for explicit head A/Bs.

Contrast with model.py (DinoUNETRSeg), which decodes a 6^3 token grid and gets its
only genuine high-res signal from a 2-conv stem on the raw image. This head instead
raises the ViT's OWN feature resolution and uses NO raw-image encoder:

  * Dense features via OVERLAPPING PATCHES: re-run the pretrained patch-embed conv at
    stride 8 (kernel stays 16) -> a 12^3 token grid from a 96^3 input (2x finer than
    the stock 6^3), reusing the exact pretrained weights (zero new params in the
    backbone). RoPE 3D regenerates position for the denser grid natively -- no
    learned pos-embed to interpolate.
  * A light residual + trilinear-upsample decoder over the dense taps. Every input
    the decoder sees is a DINOv3 feature; the "detail" comes from denser DINO
    sampling, not a second network.

Same trainable_parameters()/deep-supervision interface as DinoUNETRSeg so the two are
drop-in swappable in an A/B.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _grid_pad(L, k, s):
    """Smallest token count n and total padding so a stride-s, kernel-k conv tiles a
    length-L axis exactly (covers the whole axis, output size n). n=ceil((L-k)/s)+1."""
    import math
    n = max(1, math.ceil((L - k) / s) + 1)
    return n, (n - 1) * s + k - L


def dense_intermediate_layers(bb, x, taps, stride=8, target=None, grad=False):
    """Replicate the 3D ViT forward but with a stride-`stride` (overlapping) patch
    embed so the token grid is ~2x finer than the stock stride-16 6^3. The grid size
    is derived PER-AXIS from the input shape (pad each axis minimally so the conv
    tiles it exactly) -> supports ANISOTROPIC ROIs (e.g. [96,160,160]); RoPE-3D
    regenerates position for the exact (D,H,W). `target` is accepted for API
    back-compat but ignored (grid follows the ROI). Returns a list of
    (B, embed_dim, D, H, W) feature maps for the requested block idxs."""
    pe = bb.patch_embed
    w, b = pe.proj.weight, pe.proj.bias
    k = w.shape[-1]                                   # cubic kernel (=16)
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx, torch.autocast("cuda", dtype=bb.patch_embed.proj.weight.dtype
                             if bb.patch_embed.proj.weight.dtype in (torch.float16, torch.bfloat16)
                             else torch.bfloat16):
        # pad each spatial axis (with air=-1) so the strided conv covers it exactly
        pads = []
        for L in x.shape[2:]:                         # (D, H, W)
            _, pad = _grid_pad(L, k, stride)
            p0 = pad // 2; pads.append((p0, pad - p0))
        if any(p0 or p1 for p0, p1 in pads):
            # F.pad wants last-axis-first: (W0,W1, H0,H1, D0,D1)
            flat = [v for pair in reversed(pads) for v in pair]
            x = F.pad(x, flat, value=-1.0)
        feat = F.conv3d(x, w, b, stride=stride)       # (B, C, D, H, W)
        B, C, D, H, W = feat.shape
        tok = feat.permute(0, 2, 3, 4, 1).reshape(B, D * H * W, C)   # match prepare_tokens order
        cls = bb.cls_token + 0 * bb.mask_token
        seq = [cls.expand(B, -1, -1)]
        ns = bb.n_storage_tokens
        if ns > 0:
            seq.append(bb.storage_tokens.expand(B, -1, -1))
        seq.append(tok)
        xx = torch.cat(seq, dim=1)
        outs = []
        for i, blk in enumerate(bb.blocks):
            rope = bb.rope_embed(D=D, H=H, W=W) if bb.rope_embed is not None else None
            xx = blk(xx, rope)
            if i in taps:
                outs.append(bb.norm(xx))
    res = []
    for o in outs:
        p = o[:, ns + 1:, :].reshape(B, D, H, W, -1).permute(0, 4, 1, 2, 3).contiguous()
        res.append(p.float())
    return res


class ResBlock(nn.Module):
    """2x (conv-IN-GELU) with a projected residual."""
    def __init__(self, cin, cout):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv3d(cin, cout, 3, padding=1, bias=False), nn.InstanceNorm3d(cout, affine=True), nn.GELU(),
            nn.Conv3d(cout, cout, 3, padding=1, bias=False), nn.InstanceNorm3d(cout, affine=True),
        )
        self.skip = nn.Conv3d(cin, cout, 1) if cin != cout else nn.Identity()
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.body(x) + self.skip(x))


def _up(x, size):
    return F.interpolate(x, size=size, mode="trilinear", align_corners=False)


class DinoDenseSeg(nn.Module):
    def __init__(self, backbone, n_classes, dec_ch=64, autocast_dtype=torch.bfloat16,
                 freeze_backbone=True, stride=8, target=12, deep_supervision=True):
        super().__init__()
        self.backbone = backbone
        self.freeze_backbone = freeze_backbone
        self.stride, self.target = stride, target
        self.deep_supervision = deep_supervision
        E = int(backbone.embed_dim)
        depth = int(getattr(backbone, "n_blocks", len(getattr(backbone, "blocks", [1] * 24))))
        self.taps = [max(0, depth // 4 - 1), depth // 2 - 1, 3 * depth // 4 - 1, depth - 1]
        for p in self.backbone.parameters():
            p.requires_grad = not freeze_backbone

        C = dec_ch
        self.p3 = nn.Conv3d(E, 8 * C, 1)     # bottleneck (deepest tap)
        self.p2 = nn.Conv3d(E, 4 * C, 1)
        self.p1 = nn.Conv3d(E, 2 * C, 1)
        self.p0 = nn.Conv3d(E, C, 1)
        self.bott = ResBlock(8 * C, 8 * C)
        self.r24 = ResBlock(8 * C + 4 * C, 4 * C)     # bottleneck up + tap2
        self.r48 = ResBlock(4 * C + 2 * C, 2 * C)     # + tap1
        self.r96 = ResBlock(2 * C + C, C)             # + tap0
        self.head = nn.Conv3d(C, n_classes, 1)
        self.aux48 = nn.Conv3d(2 * C, n_classes, 1)   # deep supervision
        self.aux24 = nn.Conv3d(4 * C, n_classes, 1)

    def forward(self, x):
        d, h, wdt = x.shape[2] // 2, x.shape[3] // 2, x.shape[4] // 2      # 48^3
        q = (x.shape[2] // 4, x.shape[3] // 4, x.shape[4] // 4)           # 24^3
        full = x.shape[2:]                                                # 96^3
        t0, t1, t2, t3 = dense_intermediate_layers(
            self.backbone, x, self.taps, self.stride, self.target, grad=not self.freeze_backbone)
        b = self.bott(self.p3(t3))
        d24 = self.r24(torch.cat([_up(b, q), _up(self.p2(t2), q)], 1))
        d48 = self.r48(torch.cat([_up(d24, (d, h, wdt)), _up(self.p1(t1), (d, h, wdt))], 1))
        d96 = self.r96(torch.cat([_up(d48, full), _up(self.p0(t0), full)], 1))
        out = self.head(d96)
        if self.deep_supervision and self.training:
            return [out, self.aux48(d48), self.aux24(d24)]
        return out

    def trainable_parameters(self):
        dec, bb = [], []
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            (bb if n.startswith("backbone.") else dec).append(p)
        return dec, bb

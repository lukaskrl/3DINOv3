"""UNETR-style 3D segmentation decoder over a frozen/finetuned DINOv3-3D backbone.

The ViT gives patch-token feature maps at a single coarse grid (96³ input, patch
16 -> 6³). UNETR taps several transformer layers (all 6³) and up-projects them to
different resolutions to act as encoder skips, then decodes 6³ -> 96³ with
transposed-conv blocks. This is a real learnable decoder (vs the old single-Conv
+ trilinear head) and supports multi-class output.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _norm(c):
    return nn.InstanceNorm3d(c, affine=True)


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(cin, cout, 3, padding=1, bias=False), _norm(cout), nn.GELU(),
            nn.Conv3d(cout, cout, 3, padding=1, bias=False), _norm(cout), nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class Deconv(nn.Module):
    """Upsample ×2 then ConvBlock."""
    def __init__(self, cin, cout):
        super().__init__()
        self.up = nn.ConvTranspose3d(cin, cout, 2, stride=2)
        self.conv = ConvBlock(cout, cout)

    def forward(self, x):
        return self.conv(self.up(x))


class UpProj(nn.Module):
    """Bring a 6³ tapped feature up `nups` doublings to act as a skip."""
    def __init__(self, cin, cout, nups):
        super().__init__()
        layers, c = [], cin
        for _ in range(nups):
            layers += [nn.ConvTranspose3d(c, cout, 2, stride=2), _norm(cout), nn.GELU()]
            c = cout
        if nups == 0:
            layers = [nn.Conv3d(cin, cout, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class DinoUNETRSeg(nn.Module):
    def __init__(self, backbone: nn.Module, n_classes: int, freeze_backbone: bool = True,
                 dec_ch: int = 64, autocast_dtype=torch.bfloat16, deep_supervision: bool = True):
        super().__init__()
        self.backbone = backbone
        self.freeze_backbone = freeze_backbone
        self.autocast_dtype = autocast_dtype
        self.deep_supervision = deep_supervision
        embed_dim = int(backbone.embed_dim)
        depth = int(getattr(backbone, "n_blocks", len(getattr(backbone, "blocks", [1] * 24))))
        # four spread-out layers -> encoder skips at 48³ / 24³ / 12³ / 6³
        self.taps = [max(0, depth // 4 - 1), depth // 2 - 1, 3 * depth // 4 - 1, depth - 1]

        for p in self.backbone.parameters():
            p.requires_grad = not freeze_backbone

        C = dec_ch
        self.stem = ConvBlock(1, C)                       # 96³ skip from the raw image
        self.skip0 = UpProj(embed_dim, C, nups=3)          # tap0 6³ -> 48³
        self.skip1 = UpProj(embed_dim, 2 * C, nups=2)      # tap1 6³ -> 24³
        self.skip2 = UpProj(embed_dim, 4 * C, nups=1)      # tap2 6³ -> 12³
        self.bottleneck = nn.Conv3d(embed_dim, 8 * C, 1)   # tap3 6³ (deepest)

        self.up3 = Deconv(8 * C, 4 * C)                    # 6 -> 12
        self.fuse2 = ConvBlock(4 * C + 4 * C, 4 * C)
        self.up2 = Deconv(4 * C, 2 * C)                    # 12 -> 24
        self.fuse1 = ConvBlock(2 * C + 2 * C, 2 * C)
        self.up1 = Deconv(2 * C, C)                        # 24 -> 48
        self.fuse0 = ConvBlock(C + C, C)
        self.up0 = Deconv(C, C)                            # 48 -> 96
        self.fuse_stem = ConvBlock(C + C, C)
        self.head = nn.Conv3d(C, n_classes, 1)             # main output @96³
        # deep-supervision auxiliary heads (nnU-Net style) at 48³ and 24³
        self.aux0 = nn.Conv3d(C, n_classes, 1)             # from fuse0 @48³
        self.aux1 = nn.Conv3d(2 * C, n_classes, 1)         # from fuse1 @24³

    def _features(self, x):
        ctx = torch.no_grad() if self.freeze_backbone else torch.enable_grad()
        with ctx, torch.autocast("cuda", dtype=self.autocast_dtype):
            feats = self.backbone.get_intermediate_layers(
                x, n=self.taps, reshape=True, norm=True)
        return [f.float() for f in feats]                 # -> fp32 for the decoder

    def forward(self, x):
        t0, t1, t2, t3 = self._features(x)
        s_stem = self.stem(x)
        s0, s1, s2 = self.skip0(t0), self.skip1(t1), self.skip2(t2)
        b = self.bottleneck(t3)
        d = self.fuse2(torch.cat([self.up3(b), s2], 1))
        d24 = self.fuse1(torch.cat([self.up2(d), s1], 1))     # 24³, 2C
        d48 = self.fuse0(torch.cat([self.up1(d24), s0], 1))   # 48³, C
        d96 = self.fuse_stem(torch.cat([self.up0(d48), s_stem], 1))
        out = self.head(d96)
        if self.deep_supervision and self.training:
            # highest-res first; run_seg weights them and downsamples the label
            return [out, self.aux0(d48), self.aux1(d24)]
        return out

    def trainable_parameters(self):
        """(decoder_params, backbone_params) for per-group LRs."""
        dec, bb = [], []
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            (bb if n.startswith("backbone.") else dec).append(p)
        return dec, bb

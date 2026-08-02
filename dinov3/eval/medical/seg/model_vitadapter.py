"""ViT-Adapter + UNETR head for our RoPE 3D DINOv3 backbone.

Port of 3Dinov2's ViTAdapterUNETRHead (Tony Xu's 3D ViT-Adapter). The adapter runs
a from-scratch CNN SpatialPriorModule (multi-scale pyramid on the raw image) and
fuses it into the ViT via deformable-attention injector/extractor blocks, yielding
genuine features at 1/2, 1/4, 1/8, 1/16 -> UNETR decoder.

v3 adaptations vs the dinov2 original:
  * RoPE: no learned pos_embed; rope_sincos is computed for the token grid and
    threaded into the ViT block calls (blk(x, rope)).
  * PatchEmbed3D returns a (B,Dp,Hp,Wp,C) grid -> flattened to (B,N,C).
  * deform_ratio=1.0 (embed_dim=1080 -> 1080/8heads=135 divides cleanly; the
    default 0.25 would give 270, indivisible by 8).
  * n_storage_tokens handled generically (0 for this run -> prefix = cls only).
"""
from __future__ import annotations
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import normal_
from monai.networks.blocks.dynunet_block import UnetOutBlock
from monai.networks.blocks.unetr_block import UnetrBasicBlock, UnetrUpBlock

from .vitadapter.adapter_modules import (
    SpatialPriorModule, InteractionBlockWithCls, MSDeformAttn, deform_inputs)


class ViTAdapter(nn.Module):
    def __init__(self, vit_model, input_channels=1, conv_inplane=32, n_points=4,
                 deform_num_heads=8, init_values=1e-6, with_cffn=True, cffn_ratio=0.25,
                 deform_ratio=1.0, add_vit_feature=True, use_extra_extractor=True,
                 with_cp=False, drop_path_rate=0.2):
        super().__init__()
        self.vit_model = vit_model
        self.input_channels = input_channels
        self.add_vit_feature = add_vit_feature
        self.n_storage = int(getattr(vit_model, "n_storage_tokens", 0))
        self.n_prefix = 1 + self.n_storage
        self.norm_layer = partial(nn.LayerNorm, eps=1e-6)
        embed_dim = vit_model.embed_dim
        depth = len(vit_model.blocks)
        # 4 evenly-spaced ViT block groups
        self.indexes = [[0, depth // 4 - 1], [depth // 4, depth // 2 - 1],
                        [depth // 2, 3 * depth // 4 - 1], [3 * depth // 4, depth - 1]]
        n_idx = 4

        self.level_embed = nn.Parameter(torch.zeros(3, embed_dim))
        self.spm = SpatialPriorModule(in_channels=input_channels, inplanes=conv_inplane,
                                      embed_dim=embed_dim, with_cp=with_cp)
        self.interactions = nn.Sequential(*[
            InteractionBlockWithCls(
                dim=embed_dim, num_heads=deform_num_heads, n_points=n_points,
                init_values=init_values, drop_path=drop_path_rate, norm_layer=self.norm_layer,
                with_cffn=with_cffn, cffn_ratio=cffn_ratio, deform_ratio=deform_ratio,
                extra_extractor=((i == n_idx - 1) and use_extra_extractor), with_cp=with_cp)
            for i in range(n_idx)])
        self.up = nn.ConvTranspose3d(embed_dim, embed_dim, 2, 2)
        self.channel_merge = nn.ModuleList([nn.Conv3d(embed_dim * input_channels, embed_dim, 1) for _ in range(4)])
        self.norms = nn.ModuleList([nn.BatchNorm3d(embed_dim) for _ in range(4)])
        normal_(self.level_embed)
        for m in self.modules():
            if isinstance(m, MSDeformAttn):
                m._reset_parameters()

    def _add_level_embed(self, c2, c3, c4):
        return c2 + self.level_embed[0], c3 + self.level_embed[1], c4 + self.level_embed[2]

    def forward(self, x):
        di1, di2 = deform_inputs(x)
        c1, c2, c3, c4 = self.spm(x)
        c2, c3, c4 = self._add_level_embed(c2, c3, c4)
        c = torch.cat([c2, c3, c4], dim=1)
        n2, n3 = c2.size(1), c3.size(1)

        bs = x.shape[0]
        H, W, D = x.shape[2] // 16, x.shape[3] // 16, x.shape[4] // 16
        x = x.reshape(bs * self.input_channels, 1, *x.shape[2:])

        autocast_dt = self.vit_model.patch_embed.proj.weight.dtype
        if autocast_dt not in (torch.float16, torch.bfloat16):
            autocast_dt = torch.bfloat16
        with torch.autocast("cuda", dtype=autocast_dt):
            pe = self.vit_model.patch_embed(x)                       # (B, Dp, Hp, Wp, C)
            Bx, Dp, Hp, Wp, dim = pe.shape
            xt = pe.reshape(Bx, Dp * Hp * Wp, dim)                   # (B, N, C); no pos_embed (RoPE)
            rope = self.vit_model.rope_embed(D=Dp, H=Hp, W=Wp) if self.vit_model.rope_embed is not None else None
            cls = (self.vit_model.cls_token + 0 * self.vit_model.mask_token).expand(Bx, -1, -1)
            if self.n_storage > 0:
                cls = torch.cat([cls, self.vit_model.storage_tokens.expand(Bx, -1, -1)], dim=1)
            outs = []
            for i, layer in enumerate(self.interactions):
                st, ed = self.indexes[i]
                xt, c, cls = layer(xt, c, cls, self.vit_model.blocks[st:ed + 1], di1, di2,
                                   H, W, D, self.input_channels, rope, self.n_prefix)
                outs.append(xt.transpose(1, 2).view(bs * self.input_channels, dim, H, W, D).contiguous())

        c2 = c[:, 0:n2, :].transpose(1, 2).view(bs, dim, H * 4, W * 4, D * 4).contiguous()
        c3 = c[:, n2:n2 + n3, :].transpose(1, 2).view(bs, dim, H * 2, W * 2, D * 2).contiguous()
        c4 = c[:, n2 + n3:, :].transpose(1, 2).view(bs, dim, H, W, D).contiguous()
        c1 = self.up(c2) + c1

        if self.add_vit_feature:
            x1, x2, x3, x4 = [o.view(bs, self.input_channels * o.shape[1], H, W, D) for o in outs]
            x1 = F.interpolate(self.channel_merge[0](x1).float(), scale_factor=8, mode='trilinear', align_corners=False)
            x2 = F.interpolate(self.channel_merge[1](x2).float(), scale_factor=4, mode='trilinear', align_corners=False)
            x3 = F.interpolate(self.channel_merge[2](x3).float(), scale_factor=2, mode='trilinear', align_corners=False)
            x4 = self.channel_merge[3](x4).float()
            c1, c2, c3, c4 = c1 + x1, c2 + x2, c3 + x3, c4 + x4

        f1 = self.norms[0](c1).float()
        f2 = self.norms[1](c2).float()
        f3 = self.norms[2](c3).float()
        f4 = self.norms[3](c4).float()
        return [f1, f2, f3, f4]


class ViTAdapterUNETRHead(nn.Module):
    def __init__(self, backbone, n_classes, image_size=96, input_channels=1,
                 freeze_backbone=True, autocast_dtype=torch.bfloat16, feature_size=32,
                 with_cp=False):
        """`with_cp` gradient-checkpoints the deformable-attention interaction blocks and
        the SpatialPriorModule (inert under no_grad / when query.requires_grad is False, so
        it costs nothing at eval). Needed at large ROIs: at roi (192,160,64) with GPU batch
        2 the un-checkpointed graph wants ~45 GiB of a 47.4 GiB card and OOMs in the first
        forward -- `ms_deform_attn_core_pytorch` materialises every sampling point, and
        there is no custom CUDA op to fall back on."""
        super().__init__()
        self.freeze_backbone = freeze_backbone
        self.feature_model = ViTAdapter(backbone, input_channels=input_channels,
                                        with_cp=with_cp)
        for p in self.feature_model.vit_model.parameters():
            p.requires_grad = not freeze_backbone
        hs = backbone.embed_dim
        F_ = feature_size
        self.encoder1 = UnetrBasicBlock(3, input_channels, F_, 3, 1, norm_name='instance', res_block=True)
        self.encoder2 = UnetrBasicBlock(3, hs, F_, 3, 1, norm_name='instance', res_block=True)
        self.encoder3 = UnetrBasicBlock(3, hs, 2 * F_, 3, 1, norm_name='instance', res_block=True)
        self.encoder4 = UnetrBasicBlock(3, hs, 4 * F_, 3, 1, norm_name='instance', res_block=True)
        self.encoder5 = UnetrBasicBlock(3, hs, 8 * F_, 3, 1, norm_name='instance', res_block=True)
        self.decoder4 = UnetrUpBlock(3, 8 * F_, 4 * F_, 3, 2, norm_name='instance', res_block=True)
        self.decoder3 = UnetrUpBlock(3, 4 * F_, 2 * F_, 3, 2, norm_name='instance', res_block=True)
        self.decoder2 = UnetrUpBlock(3, 2 * F_, F_, 3, 2, norm_name='instance', res_block=True)
        self.decoder1 = UnetrUpBlock(3, F_, F_, 3, 2, norm_name='instance', res_block=True)
        self.out = UnetOutBlock(3, F_, n_classes)

    def forward(self, x_in):
        f1, f2, f3, f4 = self.feature_model(x_in)
        enc0 = self.encoder1(x_in)
        enc1 = self.encoder2(f1)
        enc2 = self.encoder3(f2)
        enc3 = self.encoder4(f3)
        enc4 = self.encoder5(f4)
        dec2 = self.decoder4(enc4, enc3)
        dec1 = self.decoder3(dec2, enc2)
        dec0 = self.decoder2(dec1, enc1)
        out = self.decoder1(dec0, enc0)
        return self.out(out)

    def trainable_parameters(self):
        dec, bb = [], []
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            (bb if ".vit_model." in n else dec).append(p)
        return dec, bb

"""Non-DINO segmentation baselines, wrapped to be DROP-IN inside run_seg.py.

Purpose: compare MODELS under the IDENTICAL pipeline (same split, spacing, ROI,
augmentation, normalization, cosine schedule, native+TTA sliding-window eval) — so
any Dice difference is the network, not the pipeline. Each wrapper exposes the same
contract as DinoDenseSeg / DinoUNETRSeg:
  * forward(x): single logits tensor in eval; a list [main, aux...] in train when
    the net does deep supervision (run_seg.compute_loss weights the list).
  * trainable_parameters() -> (all_params, []) so run_seg's single-LR-group path is used.

Two baselines:
  * SwinUNETRSeg  — MONAI SwinUNETR (Swin-transformer encoder + CNN decoder). The
    standard 3D transformer seg reference. Trained from scratch here (optionally load
    the public self-supervised weights as a "foundation" arm via `pretrained`).
  * DynUNetSeg    — MONAI DynUNet == the nnU-Net ARCHITECTURE (auto per-ROI encoder
    depth), the CNN/nnU-Net-grade reference. Deep supervision on by default.

Both run their forward under bf16 autocast (like the DINO finetune) for speed/VRAM.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from monai.networks.nets import SwinUNETR, DynUNet


class SwinUNETRSeg(nn.Module):
    def __init__(self, n_classes, roi=None, in_channels=1, feature_size=48,
                 use_v2=True, pretrained=None, autocast_dtype=torch.bfloat16):
        super().__init__()
        self.autocast_dtype = autocast_dtype
        # MONAI 1.5 SwinUNETR takes no img_size (shape-agnostic); spatial dims must be
        # divisible by 32. use_v2=True = the improved residual Swin blocks.
        self.net = SwinUNETR(in_channels=in_channels, out_channels=n_classes,
                             feature_size=feature_size, use_checkpoint=True, use_v2=use_v2)
        if pretrained:
            self._load_ssl(pretrained)

    def _load_ssl(self, path):
        sd = torch.load(path, map_location="cpu")
        sd = sd.get("state_dict", sd.get("model", sd))
        sd = {k.replace("module.", "").replace("swinViT.", "swinViT."): v for k, v in sd.items()}
        missing, unexpected = self.net.load_state_dict(sd, strict=False)
        print(f"SwinUNETR SSL load: {len(missing)} missing, {len(unexpected)} unexpected keys")

    def forward(self, x):
        with torch.autocast("cuda", dtype=self.autocast_dtype, enabled=x.is_cuda):
            y = self.net(x)
        return y.float()

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad], []


def _dynunet_config(roi, min_size=4, max_stages=6):
    """nnU-Net-style per-axis downsampling: stride-2 on each axis until it would drop
    below `min_size`. Returns (kernels, strides, upsample) for MONAI DynUNet."""
    cur = list(roi)
    strides = [[1, 1, 1]]                       # stem: stride 1
    kernels = [[3, 3, 3]]
    while len(strides) < max_stages:
        s = [2 if c // 2 >= min_size else 1 for c in cur]
        if all(v == 1 for v in s):
            break
        cur = [c // v for c, v in zip(cur, s)]
        strides.append(s)
        kernels.append([3, 3, 3])
    return kernels, strides, strides[1:]


class DynUNetSeg(nn.Module):
    def __init__(self, n_classes, roi, in_channels=1, deep_supervision=True,
                 autocast_dtype=torch.bfloat16):
        super().__init__()
        self.autocast_dtype = autocast_dtype
        kernels, strides, upsample = _dynunet_config(roi)
        # deep_supr_num heads (each upsampled to full res); cap at 2 to match
        # run_seg's [1,.5,.25] deep-supervision weights (main + 2 aux = 3 outputs).
        deep_supr_num = min(2, len(strides) - 2)
        self.deep_supervision = deep_supervision and deep_supr_num > 0
        self.net = DynUNet(spatial_dims=3, in_channels=in_channels, out_channels=n_classes,
                           kernel_size=kernels, strides=strides, upsample_kernel_size=upsample,
                           deep_supervision=self.deep_supervision, deep_supr_num=deep_supr_num,
                           res_block=True)

    def forward(self, x):
        with torch.autocast("cuda", dtype=self.autocast_dtype, enabled=x.is_cuda):
            y = self.net(x)
        if self.training and self.deep_supervision and y.dim() == x.dim() + 1:
            # DynUNet stacks DS heads at dim=1 (B, n_heads, C, ...), all at full res
            return [y[:, i].float() for i in range(y.shape[1])]
        return y.float()

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad], []

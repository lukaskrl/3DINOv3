"""Sliding-window inference with a backbone shared across the fold ensemble.

MONAI's `sliding_window_inference` would re-run the ViT once per ensemble member.
Since the backbone is frozen, every fold-decoder consumes the SAME dense token
pyramid, so this module computes tokens once per window and fans them out to all
K decoders. A 5-fold ensemble then costs ~1x the backbone rather than 5x, which
is what keeps the container inside the challenge's 120 s/case budget.

Windows are blended with a Gaussian weight map (MONAI's default `mode="gaussian"`),
which suppresses the seam artefacts a flat average leaves at window borders --
seams matter here because the pooled score is an extreme-value statistic and a
seam artefact would be read as a lesion.
"""
from __future__ import annotations

import numpy as np
import torch


def window_centers(shape, roi, overlap=0.25):
    """Window centres covering `shape`, clamped so the last window ends at the edge."""
    step = [max(1, int(round(r * (1 - overlap)))) for r in roi]
    axes = []
    for s, r, st in zip(shape, roi, step):
        last = max(r // 2, s - r // 2)
        cs = list(range(r // 2, last, st)) or [r // 2]
        if cs[-1] != last:
            cs.append(last)
        axes.append(cs)
    return [(a, b, c) for a in axes[0] for b in axes[1] for c in axes[2]]


def gaussian_weight(roi, sigma_scale=0.125, device="cpu"):
    ws = []
    for r in roi:
        x = torch.arange(r, dtype=torch.float32, device=device) - (r - 1) / 2
        ws.append(torch.exp(-(x ** 2) / (2 * (sigma_scale * r) ** 2)))
    w = ws[0][:, None, None] * ws[1][None, :, None] * ws[2][None, None, :]
    return (w / w.max()).clamp_min(1e-3)


def _crop_pad(arr, center, roi):
    """(C, X, Y, Z) center crop with zero padding; returns crop and its destination slices."""
    out = np.zeros((arr.shape[0], *roi), dtype=arr.dtype)
    src, dst, box = [], [], []
    for ax in range(3):
        lo = int(center[ax]) - roi[ax] // 2
        s0, s1 = max(0, lo), min(arr.shape[ax + 1], lo + roi[ax])
        src.append(slice(s0, s1))
        dst.append(slice(s0 - lo, s0 - lo + (s1 - s0)))
        box.append((s0, s1, s0 - lo))
    out[(slice(None), *dst)] = arr[(slice(None), *src)]
    return out, box


class EnsemblePredictor:
    """Frozen backbone + K fold decoders -> averaged lesion probability map."""

    def __init__(self, backbone, nets, roi=(96, 96, 96), overlap=0.25,
                 device="cuda:0", dtype=torch.bfloat16, tta_flips=False):
        self.backbone = backbone
        self.nets = nets
        self.roi = tuple(roi)
        self.overlap = overlap
        self.device = device
        self.dtype = dtype
        self.tta_flips = tta_flips
        for n in self.nets:
            n.eval()
        # Sharing one token pyramid across the ensemble is only valid when every
        # member literally wraps the SAME backbone module -- i.e. the backbone is
        # frozen. A fully fine-tuned ensemble has one encoder PER FOLD, and reusing
        # fold 0's tokens would run every fold's decoder on fold 0's features:
        # silently wrong, and it looks like a working ensemble.
        self.shared_backbone = all(n.backbone is self.nets[0].backbone for n in self.nets)

    @torch.no_grad()
    def _window_prob(self, patch):
        """(1, M, *roi) tensor -> (mean probability map, mean image-level logit)."""
        variants = [patch]
        if self.tta_flips:
            variants += [torch.flip(patch, dims=[2]), torch.flip(patch, dims=[3])]

        probs, logits = [], []
        for vi, v in enumerate(variants):
            # the prior channels (if any) ride along in `v` so they are flipped and
            # cropped with the images; they must not reach the ViT.
            img, prior = self.nets[0].split_inputs(v)
            # frozen backbone -> run it ONCE and fan out; fine-tuned -> once per fold
            tokens = self.nets[0]._tokens(img) if self.shared_backbone else None
            for net in self.nets:
                out = net.decode(tokens if tokens is not None else net._tokens(img),
                                 img.shape[2:], prior)
                seg = out["seg"]
                seg = seg[0] if isinstance(seg, list) else seg
                p = torch.sigmoid(seg.float())
                if vi == 1:
                    p = torch.flip(p, dims=[2])
                elif vi == 2:
                    p = torch.flip(p, dims=[3])
                probs.append(p)
                if out["logit"] is not None:
                    logits.append(float(out["logit"].float().mean().item()))
        mean_logit = float(np.mean(logits)) if logits else None
        return torch.stack(probs).mean(0), mean_logit

    @torch.no_grad()
    def predict(self, images, mask=None):
        """images: (M, X, Y, Z) float32 in [-1,1] -> (probability map, max image logit)."""
        shape = images.shape[1:]
        roi = tuple(min(r, s) for r, s in zip(self.roi, shape))
        acc = torch.zeros(shape, dtype=torch.float32, device=self.device)
        wsum = torch.zeros(shape, dtype=torch.float32, device=self.device)
        gw = gaussian_weight(roi, device=self.device)

        logits = []
        for c in window_centers(shape, roi, self.overlap):
            patch, box = _crop_pad(images, c, roi)
            x = torch.from_numpy(patch)[None].to(self.device)
            with torch.autocast("cuda", dtype=self.dtype):
                p, lg = self._window_prob(x)
            if lg is not None:
                logits.append(lg)
            p = p[0, 0]
            dst = tuple(slice(s0, s1) for s0, s1, _ in box)
            src = tuple(slice(o, o + (s1 - s0)) for s0, s1, o in box)
            acc[dst] += p[src] * gw[src]
            wsum[dst] += gw[src]

        prob = (acc / wsum.clamp_min(1e-6)).cpu().numpy()
        if mask is not None:
            prob = np.where(mask, prob, 0.0)
        return prob, (max(logits) if logits else None)

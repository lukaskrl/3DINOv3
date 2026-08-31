"""Multi-modal dense-token lesion head over a frozen 3D DINOv3 backbone.

Segmentation is a TRAINING SIGNAL here, never an input. At inference the
container receives only the four images; the lesion probability map is an
internal representation that gets pooled to the single scalar the challenge
scores. The point of supervising it is arithmetic: 21 image labels is far too
little to learn a 12-voxel needle detector, whereas the same 21 volumes carry
~113k labelled lesion voxels plus millions of labelled background voxels, and
the 8 negatives supervise "no lesion anywhere" densely rather than once.

Two design choices worth stating:

* **Per-modality streams, fused at the decoder.** The backbone is `in_chans: 1`,
  so inflating the patch-embed to 4 channels would perturb the pretrained input
  statistics. Instead each modality goes through the (shared, frozen) ViT
  separately and the token grids are concatenated channel-wise. Because the
  FOMO modalities are co-registered within a session and we resample them on a
  common grid, token (i,j,k) refers to the same anatomy in every stream -- so
  the decoder sees DWI and ADC features in register and can learn the
  bright-DWI/dark-ADC mismatch that defines an acute infarct.

* **Stride-8 patch embed.** Reuses `model_dense.dense_intermediate_layers`: the
  pretrained 16^3 patch-embed conv is re-run at stride 8, doubling token
  resolution with zero new backbone parameters (RoPE-3D regenerates positions
  for the denser grid natively). At 1 mm this puts a token at ~512 mm^3, so the
  smallest lesion in the training set occupies ~11% of a token instead of 0.4%.
"""
from __future__ import annotations

import contextlib

import torch
import torch.nn as nn
import torch.nn.functional as F

from dinov3.eval.medical.seg.model_dense import ResBlock, _grid_pad, _up, dense_intermediate_layers


def _reshape_tap(o, B, D, H, W, ns):
    """(B, 1+ns+N, C) sequence -> (B, C, D, H, W) patch-token map."""
    p = o[:, ns + 1:, :].reshape(B, D, H, W, -1).permute(0, 4, 1, 2, 3).contiguous()
    return p.float()


def dense_taps_partial(bb, x, taps, stride=8, n_unfrozen=0, train_patch_embed=False):
    """`dense_intermediate_layers` with a frozen PREFIX and a trainable TAIL.

    Blocks [0, depth - n_unfrozen) run under `no_grad` and their output is detached;
    the remaining `n_unfrozen` blocks run with gradients. Two payoffs:

      * memory -- activations are only retained for the trainable tail, which is what
        makes partial fine-tuning fit alongside an already-loaded SSL job;
      * inference -- the frozen prefix is IDENTICAL across a fold ensemble, so it can
        be computed once and shared (see `split_forward`), keeping a K-fold ensemble
        at ~1x the backbone instead of Kx and preserving the 120 s/case budget.

    `n_unfrozen=0` reproduces the fully frozen behaviour.
    """
    pe = bb.patch_embed
    w, b = pe.proj.weight, pe.proj.bias
    k = w.shape[-1]
    depth = len(bb.blocks)
    split = max(0, depth - int(n_unfrozen))
    ns = bb.n_storage_tokens

    # `train_patch_embed` only makes sense when the whole transformer is already
    # trainable -- otherwise gradients would have to flow back THROUGH the frozen
    # prefix to reach the conv, which throws away the activation-memory saving that
    # is the entire point of the prefix/tail split.
    full_grad = bool(train_patch_embed) and int(n_unfrozen) >= depth
    # nullcontext, not enable_grad: inherit the ambient grad mode so inference under
    # `torch.no_grad()` still builds no graph.
    head_ctx = contextlib.nullcontext() if full_grad else torch.no_grad()

    ac_dtype = (w.dtype if w.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16)
    with torch.autocast("cuda", dtype=ac_dtype):
        with head_ctx:
            pads = []
            for L in x.shape[2:]:
                _, pad = _grid_pad(L, k, stride)
                p0 = pad // 2
                pads.append((p0, pad - p0))
            if any(p0 or p1 for p0, p1 in pads):
                flat = [v for pair in reversed(pads) for v in pair]
                x = F.pad(x, flat, value=-1.0)
            feat = F.conv3d(x, w, b, stride=stride)
            B, C, D, H, W = feat.shape
            tok = feat.permute(0, 2, 3, 4, 1).reshape(B, D * H * W, C)
            cls = bb.cls_token + 0 * bb.mask_token
            seq = [cls.expand(B, -1, -1)]
            if ns > 0:
                seq.append(bb.storage_tokens.expand(B, -1, -1))
            seq.append(tok)
            xx = torch.cat(seq, dim=1)

            outs = {}
            for i in range(split):
                rope = bb.rope_embed(D=D, H=H, W=W) if bb.rope_embed is not None else None
                xx = bb.blocks[i](xx, rope)
                if i in taps:
                    outs[i] = _reshape_tap(bb.norm(xx), B, D, H, W, ns)
        if not full_grad:
            xx = xx.detach()

        for i in range(split, depth):
            rope = bb.rope_embed(D=D, H=H, W=W) if bb.rope_embed is not None else None
            xx = bb.blocks[i](xx, rope)
            if i in taps:
                outs[i] = _reshape_tap(bb.norm(xx), B, D, H, W, ns)

    return [outs[t] for t in taps]


class MultiModalDenseLesionNet(nn.Module):
    """(B, M, D, H, W) -> lesion logits (B, 1, D, H, W), plus an optional image-level logit.

    `cls_head=True` adds an attention-pooled classification logit over the deepest
    tokens, trained jointly on all 21 image labels. It is an alternative to pooling
    the segmentation map with a fixed rule -- train both and let held-out lesion
    detection decide, rather than 21-case AUROC.
    """

    def __init__(self, backbone, n_modalities=3, dec_ch=48, stride=8,
                 freeze_backbone=True, deep_supervision=True, cls_head=True,
                 n_classes=1, n_unfrozen=0, train_patch_embed=False, n_prior=0,
                 prior_ch=16):
        super().__init__()
        self.backbone = backbone
        self.n_modalities = n_modalities
        self.stride = stride
        self.deep_supervision = deep_supervision
        # `n_prior` extra input channels that carry GEOMETRY rather than an MRI
        # contrast (Task 2's signed distance to the parenchymal surface). They are
        # deliberately NOT tokenized: the backbone is `in_chans: 1` and was
        # pretrained on MR intensity statistics, so pushing a synthetic distance
        # map through it would ask the ViT to interpret a distribution it has
        # never seen. Instead a small conv stem injects them at full resolution,
        # right before the head, where the decoder can use them to veto a
        # correctly-shaped blob that sits in the wrong place. Default 0 leaves
        # Task 1 unchanged.
        self.n_prior = int(n_prior)

        E = int(backbone.embed_dim)
        depth = int(getattr(backbone, "n_blocks", len(backbone.blocks)))
        self.taps = [max(0, depth // 4 - 1), depth // 2 - 1, 3 * depth // 4 - 1, depth - 1]

        # `n_unfrozen` blocks of the tail train; everything earlier stays frozen.
        # freeze_backbone=False without an explicit count means "all of it".
        self.n_unfrozen = depth if (not freeze_backbone and n_unfrozen == 0) else int(n_unfrozen)
        self.freeze_backbone = self.n_unfrozen == 0
        for p in self.backbone.parameters():
            p.requires_grad = False
        if self.n_unfrozen > 0:
            for blk in self.backbone.blocks[depth - self.n_unfrozen:]:
                for p in blk.parameters():
                    p.requires_grad = True
        # the patch-embed conv is the only layer that touches raw voxels, so it is the
        # one most affected by our 1 mm -> 0.5 mm resolution change: its filters were
        # pretrained on ~0.8-1.9 mm/voxel data. Only meaningful with the full stack open.
        self.train_patch_embed = bool(train_patch_embed) and self.n_unfrozen >= depth
        if self.train_patch_embed:
            for p in self.backbone.patch_embed.parameters():
                p.requires_grad = True

        F_in = E * n_modalities          # tokens concatenated across modality streams
        C = dec_ch
        self.p3 = nn.Conv3d(F_in, 8 * C, 1)
        self.p2 = nn.Conv3d(F_in, 4 * C, 1)
        self.p1 = nn.Conv3d(F_in, 2 * C, 1)
        self.p0 = nn.Conv3d(F_in, C, 1)
        self.bott = ResBlock(8 * C, 8 * C)
        self.r24 = ResBlock(8 * C + 4 * C, 4 * C)
        self.r48 = ResBlock(4 * C + 2 * C, 2 * C)
        self.r96 = ResBlock(2 * C + C, C)
        if self.n_prior > 0:
            self.prior_stem = nn.Sequential(
                nn.Conv3d(self.n_prior, prior_ch, 3, padding=1), nn.GELU(),
                nn.Conv3d(prior_ch, prior_ch, 3, padding=1), nn.GELU())
            self.head = nn.Conv3d(C + prior_ch, n_classes, 1)
        else:
            self.head = nn.Conv3d(C, n_classes, 1)
        self.aux48 = nn.Conv3d(2 * C, n_classes, 1)
        self.aux24 = nn.Conv3d(4 * C, n_classes, 1)

        self.cls_head = cls_head
        if cls_head:
            self.cls_attn = nn.Sequential(nn.Conv3d(8 * C, 128, 1), nn.GELU(),
                                          nn.Conv3d(128, 1, 1))
            self.cls_proj = nn.Sequential(nn.Linear(8 * C, 256), nn.GELU(),
                                          nn.Linear(256, 1))

    def _tokens(self, x):
        """Per-modality dense taps -> list of (B, E*M, d, h, w), one per tap."""
        if self.n_unfrozen == 0:
            per_mod = [
                dense_intermediate_layers(self.backbone, x[:, m:m + 1], self.taps,
                                          self.stride, None, grad=False)
                for m in range(self.n_modalities)
            ]
        else:
            per_mod = [
                dense_taps_partial(self.backbone, x[:, m:m + 1], self.taps,
                                   self.stride, self.n_unfrozen,
                                   getattr(self, "train_patch_embed", False))
                for m in range(self.n_modalities)
            ]
        return [torch.cat([mod[t] for mod in per_mod], dim=1) for t in range(len(self.taps))]

    def decode(self, tokens, full, prior=None):
        """Run ONLY the decoder over precomputed dense tokens.

        Split out from `forward` because the backbone is frozen and therefore
        shared across a fold ensemble: the container computes the token pyramid
        once per window and runs all K fold-decoders on it, so a 5-model
        ensemble costs ~1x the backbone instead of 5x. That is the difference
        between fitting and blowing the challenge's 120 s/case budget.
        """
        half = tuple(s // 2 for s in full)
        quarter = tuple(s // 4 for s in full)
        t0, t1, t2, t3 = tokens
        b = self.bott(self.p3(t3))
        d24 = self.r24(torch.cat([_up(b, quarter), _up(self.p2(t2), quarter)], 1))
        d48 = self.r48(torch.cat([_up(d24, half), _up(self.p1(t1), half)], 1))
        d96 = self.r96(torch.cat([_up(d48, full), _up(self.p0(t0), full)], 1))
        if self.n_prior > 0:
            if prior is None:
                raise ValueError(f"model was built with n_prior={self.n_prior} but "
                                 "decode() got no prior tensor")
            d96 = torch.cat([d96, self.prior_stem(prior.to(d96.dtype))], 1)
        seg = self.head(d96)

        logit = None
        if self.cls_head:
            w = torch.softmax(self.cls_attn(b).flatten(2), dim=-1)      # (B, 1, N)
            pooled = torch.einsum("bcn,bkn->bc", b.flatten(2), w)        # (B, 8C)
            logit = self.cls_proj(pooled).squeeze(-1)                    # (B,)

        if self.deep_supervision and self.training:
            return {"seg": [seg, self.aux48(d48), self.aux24(d24)], "logit": logit}
        return {"seg": seg, "logit": logit}

    def split_inputs(self, x):
        """(B, M + P, ...) -> (image channels, prior channels or None).

        The prior travels in the same tensor as the images so that cropping,
        flipping and sliding-window logic stay in one place and cannot drift out
        of register with the anatomy they describe.
        """
        m = self.n_modalities
        return (x[:, :m], x[:, m:m + self.n_prior] if self.n_prior > 0 else None)

    def forward(self, x):
        img, prior = self.split_inputs(x)
        return self.decode(self._tokens(img), img.shape[2:], prior)

    def trainable_parameters(self):
        dec, bb = [], []
        for n, p in self.named_parameters():
            if p.requires_grad:
                (bb if n.startswith("backbone.") else dec).append(p)
        return dec, bb


class SegOnlyWrapper(nn.Module):
    """Expose `seg` logits alone, so MONAI's sliding-window inferer can drive the net."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        out = self.net(x)
        seg = out["seg"]
        return seg[0] if isinstance(seg, list) else seg


def slim_state_dict(state_dict, n_unfrozen, depth=None, train_patch_embed=False):
    """Drop backbone tensors that are byte-identical to the shared checkpoint.

    A fold's `state_dict()` carries the whole ViT-L (~1.4 GB), but the frozen part
    is the same in every fold and is already shipped once as `backbone.pth`. Keeping
    K copies would make an ~8.7 GB container out of duplicated weights. Only the
    decoder -- plus the last `n_unfrozen` blocks, which genuinely differ per fold --
    need to travel.
    """
    # Depth MUST come from the state dict, not a default. A hardcoded depth=24 (ViT-L)
    # computed block indices 12..23 for a 12-block ViT-B and therefore kept NOTHING --
    # every alldata checkpoint silently shipped with zero trained backbone weights, and
    # reloading gave the pretrained backbone under a decoder trained for other features.
    if depth is None:
        idx = [int(k.split(".")[2]) for k in state_dict if k.startswith("backbone.blocks.")]
        depth = max(idx) + 1 if idx else 0
    n_unfrozen = min(int(n_unfrozen), depth)
    keep_blocks = {f"backbone.blocks.{i}." for i in range(depth - n_unfrozen, depth)}
    # `backbone.patch_embed.*` starts with "backbone." but matches no block prefix, so it
    # was dropped even when it was TRAINED -- the same silent-loss bug as the hardcoded
    # depth above, one tensor further on. It cost open_v5_hardtrain (train_patch_embed=True,
    # zero patch_embed tensors saved) and cascade_v9_full_pe, whose local 1.000 was
    # therefore never reproducible from disk. Keep it whenever it trained.
    keep_extra = ("backbone.patch_embed.",) if train_patch_embed else ()
    out = {}
    for k, v in state_dict.items():
        if not k.startswith("backbone."):
            out[k] = v
        elif any(k.startswith(p) for p in keep_blocks) or k.startswith(keep_extra or ("\0",)):
            out[k] = v
    return out


def load_slim(net, state_dict):
    """Load a slim state dict onto a net whose backbone is already populated.

    Asserts that everything missing is a backbone tensor -- so a genuine typo or a
    decoder-shape mismatch still fails loudly instead of silently loading a
    randomly-initialized head.
    """
    missing, unexpected = net.load_state_dict(state_dict, strict=False)
    bad = [k for k in missing if not k.startswith("backbone.")]
    if bad or unexpected:
        raise RuntimeError(f"unexpected checkpoint keys: missing={bad} unexpected={list(unexpected)}")
    # A slim dict for a model with trainable blocks MUST carry them. Without this check
    # a depth mismatch silently loads the pretrained backbone under a fine-tuned decoder
    # and the model looks merely mediocre rather than broken.
    # Clamp to the net's ACTUAL depth, exactly as slim_state_dict does when writing.
    # `unfreeze_last 24` on a 12-block ViT-B means "all of them": the save path stores 12
    # and this guard, comparing against the raw 24, rejected every alldata_ssl_v2 fold as
    # corrupt. The asymmetry, not the checkpoint, was the bug.
    depth = len(getattr(net.backbone, "blocks", []))
    n_unf = min(int(getattr(net, "n_unfrozen", 0)), depth) if depth else int(getattr(net, "n_unfrozen", 0))
    if n_unf > 0:
        got = len({k.split(".")[2] for k in state_dict if k.startswith("backbone.blocks.")})
        if got < n_unf:
            raise RuntimeError(
                f"checkpoint has trained blocks for only {got} of {n_unf} unfrozen blocks -- "
                "it was slimmed with the wrong depth and the fine-tuned backbone is missing")
    # Same class of failure for the patch embed: the net expects a TRAINED one but the
    # checkpoint carries none, so the SSL patch embed is silently paired with a decoder
    # and blocks that adapted to a different one. Warn rather than raise, because
    # checkpoints written before the slim_state_dict fix are still worth evaluating.
    if getattr(net, "train_patch_embed", False) and not any(
            k.startswith("backbone.patch_embed.") for k in state_dict):
        import sys
        print("[load_slim] WARNING: net.train_patch_embed=True but the checkpoint has NO "
              "backbone.patch_embed tensors -- falling back to the SSL patch embed. This "
              "checkpoint predates the slim_state_dict fix; results will UNDERSTATE it.",
              file=sys.stderr, flush=True)
    return net


def pool_score(prob, mask=None, smooth_sigma=0.0, top_k=50):
    """Pool a lesion probability map to one scalar ranking score.

    AUROC is rank-only, so no calibration is needed and no second model has to be
    fitted: the pooled value is the submission. `top_k` mean rather than a bare
    max, because a single hot voxel is noise while a small cluster is a lesion.
    """
    import numpy as np
    from scipy import ndimage

    p = np.asarray(prob, dtype=np.float32)
    if smooth_sigma > 0:
        p = ndimage.gaussian_filter(p, sigma=smooth_sigma)
    if mask is not None:
        p = np.where(mask, p, 0.0)
    flat = np.sort(p.ravel())
    k = min(top_k, flat.size)
    return float(flat[-k:].mean())

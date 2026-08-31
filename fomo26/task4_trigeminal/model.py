"""Task 4 model: Task 1's dense head, single-channel input, three-class output.

There is no new architecture here, deliberately. `MultiModalDenseLesionNet` is
already a dense segmentation network over the frozen 3D DINOv3 backbone, with the
two properties this task needs and that were paid for in Tasks 1 and 2:

  * a **stride-8 patch embed** (`dense_intermediate_layers`), doubling the token
    grid with zero new backbone parameters -- RoPE-3D regenerates positions for
    the denser grid natively;
  * a **frozen prefix / trainable tail** split (`dense_taps_partial`), which is
    what makes partial fine-tuning fit in memory and lets a K-fold ensemble share
    one backbone at inference instead of paying Kx.

What changes for Task 4 is only the input/output contract: `n_modalities=1`
(there is one sequence), `n_classes=3` (background / nerve / vessel), `cls_head=
False` (the map is the submission, and there is no image-level label), and
`n_prior=0`.

Two things that are genuinely different from Tasks 1 and 2, and are implemented
here rather than inherited:

  * **The loss is multiclass.** Dice excludes the background channel -- with a
    target that occupies ~0.02% of the ROI, a background Dice term would sit at
    0.999 and contribute no gradient while dominating the average.
  * **Deep-supervision targets are MAX-pooled, not point-sampled.** nnU-Net
    downsamples its deep-supervision labels by nearest-neighbour, which is fine
    for organs. Here the nerve is 2-4 voxels thick, so nearest sampling at 1/2 and
    1/4 scale deletes most of it and the auxiliary heads would be supervised
    against a nearly empty target. Max-pooling the one-hot instead asks the coarse
    heads "is there any nerve in this block?", which is the question a coarse head
    can actually answer.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from monai.losses import DiceCELoss

from dinov3.eval.medical.seg.model_dense import ResBlock, _up
from fomo26.task1_infarct.model import (MultiModalDenseLesionNet, SegOnlyWrapper,  # noqa: F401
                                        load_slim, slim_state_dict)
from fomo26.task4_trigeminal.data import N_CLASSES


def build_net(backbone, args, device="cuda:0"):
    """Construct the Task 4 net from a parsed-args namespace or plain dict."""
    a = args if isinstance(args, dict) else vars(args)
    cls = HybridDenseNet if a.get("hybrid", False) else MultiModalDenseLesionNet
    extra = {"cnn_ch": tuple(a.get("cnn_ch", (16, 32, 48)))} if a.get("hybrid", False) else {}
    net = cls(
        backbone,
        n_modalities=1,
        dec_ch=a.get("dec_ch", 48),
        stride=a.get("stride", 8),
        freeze_backbone=a.get("freeze", True),
        deep_supervision=a.get("deep_supervision", True),
        cls_head=False,
        n_classes=a.get("n_classes", N_CLASSES),
        n_unfrozen=a.get("unfreeze_last", 0),
        train_patch_embed=a.get("train_patch_embed", False),
        n_prior=1 if a.get("image_prior", False) else 0,
        **extra,
    )
    return net.to(device)


def build_inputs(img, args):
    """(1, *ROI) image -> the tensor the net consumes, (1 [+1], *ROI).

    With `--image_prior`, the raw image is passed a SECOND time through the
    `n_prior` channel. That is not redundancy: the two copies take different paths.
    The first is tokenized by the patch embed and reaches the decoder only as
    features on a 4 mm token grid (stride 8 at 0.5 mm); the second goes through
    `prior_stem`, two full-resolution convolutions concatenated with the decoder's
    finest feature map immediately before the head.

    `model_dense.py` deliberately removed the UNETR variant's raw-image stem, on
    the reasoning that detail should come from denser DINO sampling rather than a
    second network. That leaves this decoder with NO path to full-resolution image
    detail while it is asked to place the boundary of a tube ~3 voxels across.

    Status of the hypothesis, stated honestly: the out-of-fold error is NOT the
    sub-voxel displacement this was first written to fix (mean signed offset is
    under half a voxel, and dilating the ground truth by 1-2 voxels does not
    rescue Dice). It is a diffuse 1-3 mm halo -- 70% of predicted nerve voxels lie
    within 3 mm of the target but outside it. A full-resolution path is still a
    plausible way to sharpen a diffuse prediction, but it is now the SECOND
    hypothesis behind feature-grid resolution (`tools/run_task4_stride.sh`), not
    the first. Untested as of writing; not yet wired into `train.py`.
    """
    a = args if isinstance(args, dict) else vars(args)
    if not a.get("image_prior", False):
        return img
    return np.concatenate([img, img], axis=0).astype(np.float32)


def make_loss(args, device="cuda:0"):
    """Dice(no background) + cross-entropy, per sample.

    `batch=False` is not a detail. With `batch=True` (MONAI's and nnU-Net's usual
    setting) intersection and union are pooled across the batch before the ratio is
    taken, so each sample is weighted by its own foreground volume. Task 2 measured
    what that does with a wide size range: sub-600 mm^3 tumours scored exactly 0.000
    on cases the model had TRAINED on. Here *every* structure is small (nerve 9-122
    mm^3 over both sides) and, worse, the two classes differ ~3x in volume, so
    `batch=True` would additionally let vessel voxels outvote nerve voxels inside
    the shared denominator.
    """
    a = args if isinstance(args, dict) else vars(args)
    weight = None
    if a.get("ce_weight"):
        weight = torch.tensor([float(v) for v in a["ce_weight"]], device=device)
    return DiceCELoss(
        include_background=False,      # background Dice is ~0.999 and carries no signal
        to_onehot_y=True,
        softmax=True,
        batch=False,
        smooth_nr=1e-5,
        smooth_dr=1e-5,
        lambda_dice=a.get("lambda_dice", 1.0),
        lambda_ce=a.get("lambda_ce", 1.0),
        weight=weight,
    )


def _downsample_target(y, size, n_classes=N_CLASSES):
    """(B, 1, *full) integer labels -> (B, 1, *size) via one-hot MAX pooling.

    Point sampling (`interpolate(mode="nearest")`) is what nnU-Net does and what
    Task 1's `deep_supervision_loss` does; on a 2-voxel-thick nerve it deletes most
    of the target. Pooling the one-hot with `adaptive_max_pool3d` keeps a block
    labelled foreground if ANY voxel in it was, and the higher class wins ties so
    the rarer structure is never absorbed into the commoner one.
    """
    if tuple(y.shape[2:]) == tuple(size):
        return y
    oh = F.one_hot(y[:, 0].long(), n_classes).permute(0, 4, 1, 2, 3).float()
    pooled = F.adaptive_max_pool3d(oh, tuple(size))
    # argmax over channels would pick background wherever nothing is present, and
    # the last foreground class wherever several are; flip the priority explicitly.
    out = torch.zeros_like(pooled[:, :1])
    for c in range(1, n_classes):
        out = torch.where(pooled[:, c:c + 1] > 0.5, torch.full_like(out, float(c)), out)
    return out


def deep_supervision_loss(outs, target, loss_fn, weights=(1.0, 0.5, 0.25),
                          n_classes=N_CLASSES):
    """Weighted loss over the full-resolution head and its auxiliary heads."""
    if not isinstance(outs, (list, tuple)):
        outs, weights = [outs], (1.0,)
    total = 0.0
    for w, o in zip(weights, outs):
        total = total + w * loss_fn(o, _downsample_target(target, o.shape[2:], n_classes))
    return total / sum(weights[:len(outs)])


# --------------------------------------------------------------------------- #
# hybrid dense: the token decoder plus a small full-resolution CNN branch
# --------------------------------------------------------------------------- #
class HybridDenseNet(MultiModalDenseLesionNet):
    """`MultiModalDenseLesionNet` with a parallel CNN supplying the detail it lacks.

    THE PROBLEM THIS FIXES. `decode()` builds every one of its feature maps from
    the SAME 11^3 token grid: `b`, `t0`, `t1`, `t2` are four taps off one stride-8
    patch embed, and "quarter / half / full" are output sizes produced by
    `_up()` -- trilinear interpolation -- not encoder stages. So the network holds
    exactly one spatial resolution of information, 4.4 mm at ROI 96^3 and 0.5 mm
    spacing, and the head is a 1x1x1 conv. Two voxels 0.5 mm apart are interpolated
    from the same eight grid points and receive near-identical features. Against a
    trigeminal nerve 1.6-2 mm thick that is not a tuning deficit, it is the reason
    the out-of-fold error is a diffuse 1-3 mm halo (70% of predicted nerve voxels
    within 3 mm of the target but outside it) and the reason an oracle threshold
    buys 0.01 Dice: there is no sharp structure in the probability field to cut.

    WHY THIS SHAPE AND NOT ViT-Adapter. `model_vitadapter.py` already implements
    the heavyweight answer -- a from-scratch CNN pyramid fused into the ViT by
    deformable-attention injector/extractor blocks -- and it was A/B'd on this
    backbone. It tied the UNETR baseline on bcv (0.193 vs the dense decoder's
    0.399), and on kits it won when frozen (0.452 vs 0.427) but gained *nothing*
    from fine-tuning (0.451) while the dense decoder gained +0.09 (0.517). Its
    63.7 M random parameters are a liability on small data and short schedules,
    and Task 4 is the extreme of that regime: 40 cases, 80 side ROIs. The AMOS
    root-cause analysis that found the same missing-skip problem ranked the fix as
    "a raw-image conv stem + shallow conv skips ... NOT the heavyweight
    bidirectional-deformable-attn ViT-Adapter". This is that recommendation.

    WHAT IT ADDS. A three-stage conv encoder on the raw ROI at 1/1, 1/2 and 1/4 of
    input resolution, concatenated into `r96`, `r48` and `r24` at matching scales.
    Every decoder level therefore sees real image structure at its own resolution
    instead of only interpolated tokens, and the full-resolution stage gives the
    head a 2.5 mm receptive field on actual voxels -- the scale at which a dark
    nerve against bright CSF is an edge. ~0.5 M parameters, so the pretrained ViT
    stays the source of *identification* (the diagnostics say it is already good
    at that: only 2% of predicted nerve lies >3 mm from the true nerve) and the
    CNN only decides which voxels inside that neighbourhood are foreground.
    """

    def __init__(self, backbone, cnn_ch=(16, 32, 48), **kw):
        super().__init__(backbone, **kw)
        C = self.p0.out_channels
        M = self.n_modalities
        c1, c2, c4 = (int(v) for v in cnn_ch)
        self.cnn_ch = (c1, c2, c4)
        self.cnn1 = _conv_stage(M, c1, stride=1)     # full resolution
        self.cnn2 = _conv_stage(c1, c2, stride=2)    # 1/2
        self.cnn4 = _conv_stage(c2, c4, stride=2)    # 1/4
        # The fusion blocks are rebuilt rather than wrapped: each now takes the
        # token features it always took, plus the CNN features at the same scale.
        self.r24 = ResBlock(8 * C + 4 * C + c4, 4 * C)
        self.r48 = ResBlock(4 * C + 2 * C + c2, 2 * C)
        self.r96 = ResBlock(2 * C + C + c1, C)

    def decode(self, tokens, full, prior=None, img=None):
        if img is None:
            raise ValueError("HybridDenseNet.decode needs the raw image: the CNN branch "
                             "runs on voxels, not tokens. Call forward(), or pass img=.")
        half = tuple(s // 2 for s in full)
        quarter = tuple(s // 4 for s in full)
        t0, t1, t2, t3 = tokens

        x1 = self.cnn1(img.to(t0.dtype))    # (B, c1, *full)
        x2 = self.cnn2(x1)                  # (B, c2, *half)
        x4 = self.cnn4(x2)                  # (B, c4, *quarter)

        b = self.bott(self.p3(t3))
        d24 = self.r24(torch.cat([_up(b, quarter), _up(self.p2(t2), quarter),
                                  _match(x4, quarter)], 1))
        d48 = self.r48(torch.cat([_up(d24, half), _up(self.p1(t1), half),
                                  _match(x2, half)], 1))
        d96 = self.r96(torch.cat([_up(d48, full), _up(self.p0(t0), full),
                                  _match(x1, full)], 1))
        if self.n_prior > 0:
            if prior is None:
                raise ValueError("model built with n_prior>0 but decode() got no prior")
            d96 = torch.cat([d96, self.prior_stem(prior.to(d96.dtype))], 1)
        seg = self.head(d96)

        logit = None
        if self.cls_head:
            w = torch.softmax(self.cls_attn(b).flatten(2), dim=-1)
            pooled = torch.einsum("bcn,bkn->bc", b.flatten(2), w)
            logit = self.cls_proj(pooled).squeeze(-1)

        if self.deep_supervision and self.training:
            return {"seg": [seg, self.aux48(d48), self.aux24(d24)], "logit": logit}
        return {"seg": seg, "logit": logit}

    def forward(self, x):
        img, prior = self.split_inputs(x)
        return self.decode(self._tokens(img), img.shape[2:], prior, img=img)


def _conv_stage(cin, cout, stride=1):
    """Two 3^3 convolutions, the second always at stride 1 so the pair sees 5 voxels."""
    return torch.nn.Sequential(
        torch.nn.Conv3d(cin, cout, 3, stride=stride, padding=1, bias=False),
        torch.nn.InstanceNorm3d(cout, affine=True), torch.nn.GELU(),
        torch.nn.Conv3d(cout, cout, 3, padding=1, bias=False),
        torch.nn.InstanceNorm3d(cout, affine=True), torch.nn.GELU())


def _match(x, size):
    """CNN stages land on exactly the decoder's sizes for even ROIs; guard odd ones."""
    return x if tuple(x.shape[2:]) == tuple(size) else _up(x, size)

#!/usr/bin/env python
"""Fine-tuning the 3Dinov3 backbone for Task 5 (polymicrogyria).

This is the arm the project's premise demands: the method should be the
architecture we pretrained, not a hand-built feature bank. It is also the arm
with the worst prior odds on this particular task, and the code is arranged so
that the difference between "it worked" and "it found the shortcut" is visible
rather than inferred.

Three facts set the difficulty:

* **84 subjects, 24 positive, one scalar label each.** Task 3 has 494 cases for
  a scalar target and full unfreezing still lost to a frozen ridge -- it peaked
  around epoch 20 and then rotted. Nothing here is bigger.
* **There is a shortcut worth 0.954.** Acquisition-only features predicted the
  label at that level on the raw build, and still reach 0.665 after
  canonicalization. A 341M-parameter network is enormously better at finding a
  shortcut than a 77-feature logistic regression is, so a raw cross-validated
  number is not evidence of anything on its own.
* **The public board says so.** 22 teams on the methods track: top 0.755,
  median 0.585, six below chance. Below-chance entries on a balanced test set
  are the fingerprint of a confound that inverted between cohorts.

So every run reports the same three numbers the anchor was judged on -- as
fitted, residualized against acquisition covariates, and under simulated domain
shift -- and the selection rule is the last two.

The knobs that exist because a sibling task measured them:

    n_unfrozen   task 1 swept depth and found the turnover at 8-12 blocks of 24
                 with 21 subjects; task 2 needed FULL unfreeze; task 3 needed
                 none. This task is closest to task 3 in shape, so the sweep
                 starts at 0 and the curve is the finding.
    stride       re-runs the pretrained 16^3 patch-embed conv at reduced stride
                 for zero new parameters. Polymicrogyria is a 2-5 mm cortical
                 texture; a stride-16 token spans 4096 mm^3 at 1 mm, so the
                 signal is sub-token before the transformer sees it.
    strip        zero everything outside the brain mask. The cached canonical
                 volume is NOT stripped -- skull, scalp and neck are all present
                 and bright -- and unlike the frozen probe, which could suppress
                 them by pooling only over the cortical ribbon, a fine-tuned
                 transformer attends over every token. Stripping removes the
                 channel structurally instead of hoping the model ignores it.

Usage:
    python -m fomo26.task5.finetune --n-unfrozen 0 --epochs 30
    python -m fomo26.task5.finetune --n-unfrozen 4 --stride 8 --strip --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import contextlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage
from torch.utils.data import DataLoader, Dataset

from fomo26.task5.spec import (CKPT_METHODS, CKPT_OPEN, CONFIG_METHODS, CONFIG_OPEN,
                               EMBED_DIM, LR_AXIS, PATCH)

OUT = Path("work_dir/fomo26_task5/finetune")


# --------------------------------------------------------------------------- data

def _rot(axis, a):
    c, s = float(np.cos(a)), float(np.sin(a))
    R = np.eye(3)
    i, j = [k for k in range(3) if k != axis]
    R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
    return R


def _rand_affine(shape, rng, max_deg, max_scale, max_shift):
    """Matrix + offset for `ndimage.affine_transform`, about the volume centre."""
    M = np.eye(3)
    for ax in range(3):
        M = M @ _rot(ax, np.deg2rad(rng.uniform(-max_deg, max_deg)))
    M = M / (1.0 + rng.uniform(-max_scale, max_scale))
    c = (np.array(shape) - 1) / 2.0
    return M, c - M @ c + rng.uniform(-max_shift, max_shift, 3)


def _bias_field(shape, rng, strength, ctrl=4):
    """Smooth multiplicative field from a `ctrl`^3 random control grid.

    Upsampled with torch trilinear rather than `ndimage.zoom(order=3)`: the
    cubic spline costs 451 ms on this volume and was two thirds of the total
    augmentation budget, which left the GPU idle. A bias field is a
    low-frequency modulation and the interpolation order is not what makes it
    one.
    """
    lo = torch.from_numpy(rng.normal(size=(1, 1, ctrl, ctrl, ctrl)).astype(np.float32))
    f = F.interpolate(lo, size=tuple(shape), mode="trilinear",
                      align_corners=True)[0, 0].numpy()
    return (1.0 + strength * f / (np.abs(f).max() + 1e-6)).astype(np.float32)


def augment(vol, masks, rng, cfg):
    """Randomize exactly the channels the confound audit flagged.

    The intensity half of this (gamma, bias, blur, noise) is not generic
    regularization -- it is the acquisition covariate set from `audit.py`,
    resampled per epoch so that no fixed value of it can carry label
    information. The geometric half is deliberately mild: the canonical box is
    the reason regional pooling is comparable across subjects, and a large
    warp would dissolve it.
    """
    v, ms = vol, list(masks)
    if cfg["flip"] and rng.random() < 0.5:
        v = np.flip(v, LR_AXIS).copy()
        ms = [np.flip(m, LR_AXIS).copy() for m in ms]
    if cfg["affine"] > 0 and rng.random() < 0.8:
        M, off = _rand_affine(v.shape, rng, cfg["affine"], cfg["scale"], cfg["shift"])
        v = ndimage.affine_transform(v, M, offset=off, order=1, mode="nearest")
        ms = [ndimage.affine_transform(m.astype(np.float32), M, offset=off,
                                       order=0, mode="constant") > 0.5 for m in ms]
    if cfg["blur"] > 0 and rng.random() < 0.5:
        sig = np.full(3, rng.uniform(0, cfg["blur"]))
        if rng.random() < 0.4:                       # anisotropic: thick-slice mimic
            sig[rng.integers(3)] += rng.uniform(0, cfg["blur_aniso"])
        v = ndimage.gaussian_filter(v, sig)
    if cfg["bias"] > 0 and rng.random() < 0.5:
        v = v * _bias_field(v.shape, rng, rng.uniform(0, cfg["bias"]))
    if cfg["gamma"] > 0 and rng.random() < 0.5:
        lo, hi = float(v.min()), float(v.max())
        g = float(np.exp(rng.uniform(-cfg["gamma"], cfg["gamma"])))
        v = lo + (hi - lo) * np.clip((v - lo) / (hi - lo + 1e-6), 0, 1) ** g
    if cfg["noise"] > 0:
        v = v + rng.normal(0, rng.uniform(0, cfg["noise"]), v.shape)
    return v.astype(np.float32), ms


AUG = dict(flip=True, affine=7.0, scale=0.05, shift=4.0, blur=1.0, blur_aniso=1.5,
           bias=0.30, gamma=0.35, noise=0.04)
AUG_OFF = dict(flip=True, affine=0.0, scale=0.0, shift=0.0, blur=0.0, blur_aniso=0.0,
               bias=0.0, gamma=0.0, noise=0.0)


class PMGSet(Dataset):
    """Two masks per subject, and they do different jobs.

    `brains` gates what the network is allowed to SEE (`--strip`); `cortices`
    gates which tokens COUNT in the pool. They are not interchangeable -- the
    cortical ribbon is 47% of the brain mask here -- and the ribbon is the one
    the frozen probe used, for the reason that made it work: a pool over
    everything is what a shortcut-hunting model wants, since it can read skull,
    scalp and neck through it.
    """

    def __init__(self, vols, brains, cortices, y, idx, aug, strip, seed=0, acq=None):
        self.vols, self.brains, self.cortices = vols, brains, cortices
        self.acq = acq
        self.y, self.idx = y, list(idx)
        self.aug, self.strip, self.seed = aug, strip, seed
        self.epoch = 0

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        v, b, c = self.vols[j], self.brains[j], self.cortices[j]
        if self.aug is not None:
            rng = np.random.default_rng((self.seed, self.epoch, j))
            v, (b, c) = augment(v, (b, c), rng, self.aug)
        if self.strip:
            v = v * b
        a = torch.from_numpy(self.acq[j]).float() if self.acq is not None \
            else torch.zeros(0)
        return (torch.from_numpy(np.ascontiguousarray(v))[None],
                torch.from_numpy(np.ascontiguousarray(c))[None].float(),
                torch.tensor(float(self.y[j])), a)


# -------------------------------------------------------------------------- model

def forward_tokens(bb, x, n_unfrozen=0, stride=None, tap=None, grad_ckpt=False):
    """(B,1,D,H,W) -> (B,C,d,h,w) tokens from block `tap`, last `n_unfrozen` trainable.

    Same prefix/tail split as `task1_infarct.model` and `task3_brainage.model`:
    the frozen prefix runs under `no_grad` and is detached, so activation memory
    is only retained for the trainable tail. Blocks past `tap` are never run at
    all -- the frozen probe read layer 19 of 24, and carrying the last four
    blocks would cost memory for a representation the head does not consume.
    """
    w, b = bb.patch_embed.proj.weight, bb.patch_embed.proj.bias
    stride = int(stride or w.shape[-1])
    depth = len(bb.blocks) if tap is None else int(tap) + 1
    split = max(0, depth - int(n_unfrozen))
    ns = bb.n_storage_tokens
    ac = w.dtype if w.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
    with torch.autocast("cuda", dtype=ac, enabled=x.is_cuda):
        with torch.no_grad() if split > 0 else contextlib.nullcontext():
            f = F.conv3d(x, w, b, stride=stride)
            B, C, D, H, W = f.shape
            tok = f.permute(0, 2, 3, 4, 1).reshape(B, D * H * W, C)
            seq = [(bb.cls_token + 0 * bb.mask_token).expand(B, -1, -1)]
            if ns > 0:
                seq.append(bb.storage_tokens.expand(B, -1, -1))
            xx = torch.cat(seq + [tok], dim=1)
            for i in range(split):
                rope = bb.rope_embed(D=D, H=H, W=W) if bb.rope_embed is not None else None
                xx = bb.blocks[i](xx, rope)
        if split > 0:
            xx = xx.detach()
        for i in range(split, depth):
            rope = bb.rope_embed(D=D, H=H, W=W) if bb.rope_embed is not None else None
            if grad_ckpt and xx.requires_grad:
                xx = torch.utils.checkpoint.checkpoint(bb.blocks[i], xx, rope,
                                                       use_reentrant=False)
            else:
                xx = bb.blocks[i](xx, rope)
        xx = bb.norm(xx)
    p = xx[:, ns + 1:, :].reshape(B, D, H, W, -1).permute(0, 4, 1, 2, 3)
    return p.float()


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = float(lam)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lam * grad, None


def grad_reverse(x, lam):
    return _GradReverse.apply(x, lam)


class PMGNet(nn.Module):
    """Canonical volume -> one logit.

    `pool="ribbon"` reproduces the frozen probe's readout (a cortex-weighted
    global mean plus a `grid`^3 of cortex-weighted regional means) so the
    finetuned and frozen arms differ only in whether gradients reach the
    backbone. `pool="topk"` scores every token and averages the top k instead,
    which is the task 1 lesion-head shape: polymicrogyria is focal, and a mean
    over the whole cortex dilutes a malformation occupying a few percent of it.
    """

    def __init__(self, backbone, embed_dim=EMBED_DIM, pool="ribbon", grid=2,
                 n_unfrozen=0, stride=None, tap=None, dropout=0.3, topk=0.05,
                 hidden=256, grad_ckpt=False, adv_dim=0):
        super().__init__()
        self.backbone, self.pool, self.grid = backbone, pool, int(grid)
        self.n_unfrozen, self.stride, self.tap = int(n_unfrozen), stride, tap
        self.topk, self.grad_ckpt = float(topk), bool(grad_ckpt)

        if pool == "topk":
            self.tok_head = nn.Sequential(nn.LayerNorm(embed_dim), nn.Dropout(dropout),
                                          nn.Linear(embed_dim, hidden), nn.GELU(),
                                          nn.Linear(hidden, 1))
            dim = embed_dim
        else:
            dim = embed_dim * (self.grid ** 3 + 1)
            self.head = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(dropout),
                                      nn.Linear(dim, 1))
        # Adversary: predict the acquisition covariates from the same pooled
        # representation, behind a gradient reversal. See `adv_loss`.
        self.adv = (nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(),
                                  nn.Linear(hidden, adv_dim))
                    if adv_dim else None)

        for p in self.backbone.parameters():
            p.requires_grad = False
        if self.n_unfrozen > 0:
            depth = len(self.backbone.blocks) if tap is None else int(tap) + 1
            for blk in self.backbone.blocks[depth - self.n_unfrozen:depth]:
                for p in blk.parameters():
                    p.requires_grad = True

    def token_weights(self, mask, grid_shape):
        w = F.avg_pool3d(mask, kernel_size=PATCH, stride=self.stride or PATCH)
        if tuple(w.shape[2:]) != tuple(grid_shape):
            w = F.interpolate(w, size=tuple(grid_shape), mode="trilinear",
                              align_corners=False)
        return w                                              # (B,1,d,h,w)

    def forward(self, x, mask, lam=0.0):
        """-> logit, or (logit, acquisition prediction) when the adversary is on."""
        g = forward_tokens(self.backbone, x, self.n_unfrozen, self.stride, self.tap,
                           self.grad_ckpt)                    # (B,C,d,h,w)
        w = self.token_weights(mask, g.shape[2:]).to(g.dtype)
        num, den = (g * w).flatten(2).sum(2), w.flatten(2).sum(2).clamp_min(1e-6)
        glob = num / den
        if self.pool == "topk":
            tok = g.flatten(2).transpose(1, 2)                # (B,N,C)
            s = self.tok_head(tok)[..., 0]                    # (B,N)
            wf = w.flatten(1)
            s = s.masked_fill(wf < 0.05, -1e4)                # outside cortex: ignore
            k = max(1, int(self.topk * s.shape[1]))
            logit, pooled = s.topk(k, dim=1).values.mean(1), glob
        else:
            ng = F.adaptive_avg_pool3d(g * w, self.grid)
            dg = F.adaptive_avg_pool3d(w.expand_as(g), self.grid).clamp_min(1e-6)
            pooled = torch.cat([glob, (ng / dg).flatten(1)], dim=1)
            logit = self.head(pooled)[:, 0]
        if self.adv is None:
            return logit
        return logit, self.adv(grad_reverse(pooled, lam))

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]


# ----------------------------------------------------------------------- training

def randomize_backbone(bb):
    """Re-initialize every weight, keeping the architecture.

    The pretrained-vs-scratch A/B is the only measurement that isolates what the
    SSL pretraining contributed, as opposed to what the ViT architecture and the
    head contribute. It is the same control that supplied the real pretraining
    evidence in the segmentation benchmark (+6.2 Dice on AMOS); without it, a
    respectable finetuning score is equally consistent with "the features
    transfer" and "any 341M-parameter encoder would do this".

    RoPE periods are REGENERATED rather than reset: they are a deterministic
    function of the head dimension, not a learned quantity, and zeroing them
    makes every forward silently NaN (see `fomo26.common.backbone`).
    """
    for m in bb.modules():
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()
    for name in ("cls_token", "mask_token", "storage_tokens"):
        t = getattr(bb, name, None)
        if isinstance(t, torch.nn.Parameter):
            torch.nn.init.trunc_normal_(t, std=0.02)
    rope = getattr(bb, "rope_embed", None)
    if rope is not None and hasattr(rope, "_init_weights"):
        rope._init_weights()
    return bb


def make_backbone(track, device):
    from fomo26.common.backbone import load_backbone
    cfg, ckpt = ((CONFIG_OPEN, CKPT_OPEN) if track == "open"
                 else (CONFIG_METHODS, CKPT_METHODS))
    bb, _ = load_backbone(cfg, ckpt, device)
    return bb


@torch.no_grad()
def predict(model, vols, brains, cortices, idx, strip, device, tta=True):
    """Scores for `idx`, optionally averaged with the left-right mirror.

    Flip TTA is free here for the same reason it was free for the frozen probe:
    polymicrogyria is not a lateralized target and the canonical box is
    symmetric about the mirror axis by construction.
    """
    model.eval()
    out = []
    for j in idx:
        v, b, c = vols[j], brains[j], cortices[j]
        x = torch.from_numpy(np.ascontiguousarray(v * b if strip else v))[None, None].to(device)
        mm = torch.from_numpy(np.ascontiguousarray(c.astype(np.float32)))[None, None].to(device)
        def _logit(xx, m):
            o = model(xx, m)
            return float(o[0] if isinstance(o, tuple) else o)
        s = _logit(x, mm)
        if tta:
            ax = 2 + LR_AXIS
            s = 0.5 * (s + _logit(torch.flip(x, dims=[ax]), torch.flip(mm, dims=[ax])))
        out.append(s)
    return np.array(out)


def cortex_masks(vols, brains, cache_key=None):
    """Cortical-ribbon masks, memoized on disk (~580 ms per volume to derive)."""
    from fomo26.task5.extract import cortex_mask
    f = OUT / f"cortex_{cache_key}.npy" if cache_key else None
    if f is not None and f.exists():
        got = np.load(f, mmap_mode="r")
        # The key is only the preset name, so a cache written under a different
        # subject filter would otherwise load silently and misalign every label.
        if len(got) == len(vols):
            return list(np.load(f))
        print(f"  [warn] {f.name} holds {len(got)} masks, need {len(vols)} -- recomputing")
    out = [cortex_mask(v, b) for v, b in zip(vols, brains)]
    if f is not None:
        f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f, np.array(out))
    return out


def shifted_volumes(presets, vols, brains, seed=0, pool_mask="cortex"):
    """Pre-degrade every volume once per preset, with its own cortex masks.

    Held in RAM rather than recomputed per fold: the degradations are
    deterministic given the seed, and a fold-varying degradation would confound
    the robustness measurement with fold noise.

    The cortex mask is re-derived from the DEGRADED volume, not carried over
    from the clean one. It is threshold-derived, so blurring or a bias field
    moves it -- and the container will only ever see the degraded volume, so
    reusing the clean ribbon would hand the model a mask it cannot have.
    """
    from fomo26.task5.shift import apply_preset, restandardize
    out = {}
    for pre in presets:
        rng = np.random.default_rng(seed)
        dv = [restandardize(apply_preset(v.astype(np.float32), b, pre, rng=rng), b)
              for v, b in zip(vols, brains)]
        out[pre] = (dv, brains if pool_mask == "brain"
                    else cortex_masks(dv, brains, cache_key=f"shift_{pre}"))
        print(f"  pre-degraded '{pre}' (+ cortex masks)", flush=True)
    return out


def save_fold(model, args, tag, fi, seed, te):
    """Persist only what the fold actually changed.

    With `--n-unfrozen 0` this is a single linear head (9720 parameters), because
    every fold then shares one frozen backbone -- which is why the frozen member
    is the one worth shipping: 8 unfrozen ViT-L blocks would be ~450 MB per fold,
    2.7 GB for the ensemble, for a score the depth sweep showed is identical.
    """
    d = {k: v.detach().cpu() for k, v in model.state_dict().items()
         if not k.startswith("backbone.") or model.n_unfrozen > 0
         and any(f"blocks.{b}." in k for b in _unfrozen_ids(model))}
    out = OUT / f"folds_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=d, fold=fi, seed=seed, test_idx=np.asarray(te),
                    n_unfrozen=model.n_unfrozen, stride=model.stride, tap=model.tap,
                    pool=model.pool, grid=model.grid),
               out / f"fold{fi}_seed{seed}.pt")


def _unfrozen_ids(model):
    depth = len(model.backbone.blocks) if model.tap is None else int(model.tap) + 1
    return range(depth - model.n_unfrozen, depth) if model.n_unfrozen > 0 else []


def run_fold(bb, orig_state, tr, te, vols, brains, cortices, y, args, device, seed,
             shifted=None, acq=None, fold_idx=0, tag=None):
    """Train one fold; -> (n_epochs, len(te)) test-fold scores after every epoch.

    Scores are recorded at every epoch rather than at a chosen stopping point.
    With 24 positives there is no held-out set left to early-stop on, and
    stopping on the test fold would be the same mistake as tuning on it -- so
    the epoch axis is kept and reported as a curve, which is also what exposed
    the late-epoch rot in task 3.
    """
    torch.manual_seed(seed)
    bb.load_state_dict(orig_state)                    # undo the previous fold
    # The adversary is standardized on the TRAINING rows only, like every other
    # fold-fitted quantity here.
    acq_std = None
    if acq is not None and args.adv > 0:
        mu, sd = acq[tr].mean(0), acq[tr].std(0) + 1e-8
        acq_std = ((acq - mu) / sd).astype(np.float32)
    model = PMGNet(bb, pool=args.pool, grid=args.grid, n_unfrozen=args.n_unfrozen,
                   stride=args.stride, tap=args.tap, dropout=args.dropout,
                   topk=args.topk, grad_ckpt=args.grad_ckpt,
                   adv_dim=acq_std.shape[1] if acq_std is not None else 0).to(device)

    head = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("backbone.")]
    bbp = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone.")]
    groups = [dict(params=head, lr=args.lr_head)]
    if bbp:
        groups.append(dict(params=bbp, lr=args.lr_bb))
    opt = torch.optim.AdamW(groups, weight_decay=args.wd)

    ds = PMGSet(vols, brains, cortices, y, tr, None if args.no_aug else AUG,
                args.strip, seed, acq=acq_std)
    dl = DataLoader(ds, batch_size=args.bs, shuffle=True, num_workers=args.workers,
                    drop_last=len(tr) > args.bs, persistent_workers=args.workers > 0)
    steps = max(1, len(dl)) * args.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [g["lr"] for g in groups],
                                                total_steps=steps, pct_start=0.25)
    ytr = y[tr]
    pw = torch.tensor(float((ytr == 0).sum()) / max(1, float((ytr == 1).sum())), device=device)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)

    evals = eval_epochs(args)
    scores = np.zeros((len(evals), len(te)))
    for ep in range(args.epochs):
        ds.epoch = ep
        model.train()
        # DANN ramp: the adversary is useless until the encoder has learned
        # something for it to attack, and a full-strength reversal from step 0
        # just destabilizes the head.
        p = ep / max(1, args.epochs - 1)
        lam = args.adv * (2.0 / (1.0 + np.exp(-10.0 * p)) - 1.0)
        for x, m, t, a in dl:
            x, m, t = x.to(device), m.to(device), t.to(device)
            if acq_std is not None:
                out, ap = model(x, m, lam)
                loss = lossf(out, t) + args.adv_weight * F.mse_loss(ap, a.to(device))
            else:
                loss = lossf(model(x, m), t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
            opt.step()
            sched.step()
        if ep in evals:
            scores[evals.index(ep)] = predict(model, vols, brains, cortices, te,
                                              args.strip, device)
    # Train clean, test shifted -- the protocol from `shift_eval`, at the final
    # epoch only, so the winner's robustness comes out of the same run that
    # produced its clean number instead of needing fold checkpoints on disk.
    sh = {pre: predict(model, sv, brains, sc, te, args.strip, device)
          for pre, (sv, sc) in (shifted or {}).items()}
    if args.save_folds and tag:
        save_fold(model, args, tag, fold_idx, seed, te)
    del model
    torch.cuda.empty_cache()
    return scores, sh


def eval_epochs(args):
    """Epochs at which the test fold is scored.

    Evaluating every epoch costs more forwards than training does -- 84 subjects
    with flip TTA against 21 gradient steps -- so at stride 8 it dominates the
    run. The last epoch is always included.
    """
    e = sorted(set(list(range(args.eval_every - 1, args.epochs, args.eval_every))
                   + [args.epochs - 1]))
    return [x for x in e if x >= 0]


def residualize_score(s, A, y, g, n_splits=6):
    """Fold-wise projection of the acquisition covariates out of a scalar score.

    The feature-level version in `residualize.py` cannot apply to a network, so
    both arms are additionally compared at the SCORE level, where the operation
    is identical for a logistic regression and a transformer and the numbers are
    therefore on the same footing.
    """
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    r = np.zeros(len(s))
    for tr, te in GroupKFold(n_splits=min(n_splits, len(np.unique(g)))).split(A, y, g):
        sc = StandardScaler().fit(A[tr])
        lr = LinearRegression().fit(sc.transform(A[tr]), np.asarray(s)[tr])
        r[te] = np.asarray(s)[te] - lr.predict(sc.transform(A[te]))
    return r


def cross_validate(args):
    from sklearn.model_selection import GroupKFold
    from fomo26.task5.fit import load_cache

    device = args.device
    subs, vols, brains, y, g = load_cache()
    # `--pool-mask brain` reproduces the first depth sweep, which pooled over the
    # whole brain. Kept as a flag rather than deleted: the ribbon is 47% of the
    # brain mask, so which one weights the tokens is a real ablation and not a
    # detail, and the two sweeps are only comparable if both are runnable.
    cortices = (brains if args.pool_mask == "brain"
                else cortex_masks(vols, brains, cache_key="clean"))
    n = len(subs)
    print(f"{n} subjects, {int(y.sum())} positive, {len(set(g))} groups | "
          f"track={args.track} unfrozen={args.n_unfrozen} stride={args.stride} "
          f"tap={args.tap} pool={args.pool}/{args.pool_mask} "
          f"strip={args.strip} aug={not args.no_aug}")

    bb = make_backbone(args.track, device)
    if args.random_init:
        randomize_backbone(bb)
        print("  backbone RANDOMLY INITIALIZED (pretrained-vs-scratch control)")
    # Cloned after any randomization, so every fold restarts from the same
    # weights rather than inheriting the previous fold's training.
    orig_state = {k: v.detach().cpu().clone() for k, v in bb.state_dict().items()}

    shifted = (shifted_volumes(args.shift, vols, brains, pool_mask=args.pool_mask)
               if args.shift else {})
    acq = None
    if args.adv > 0:
        from fomo26.task5.residualize import acquisition_matrix
        acq, _, ya, ga = acquisition_matrix()
        assert np.array_equal(y, ya) and np.array_equal(g, ga), "cache/acq mismatch"
        print(f"  adversary on {acq.shape[1]} acquisition covariates, "
              f"lambda -> {args.adv}")
    folds = list(GroupKFold(n_splits=min(args.folds, len(set(g)))).split(np.zeros(n), y, g))
    all_oof = np.zeros((len(args.seeds), len(eval_epochs(args)), n))
    shift_oof = {pre: np.zeros((len(args.seeds), n)) for pre in shifted}
    t0 = time.time()
    for si, seed in enumerate(args.seeds):
        for fi, (tr, te) in enumerate(folds):
            s, sh = run_fold(bb, orig_state, tr, te, vols, brains, cortices, y, args,
                             device, seed, shifted, acq=acq, fold_idx=fi,
                             tag=args.tag or "run")
            all_oof[si, :, te] = s.T
            for pre, v in sh.items():
                shift_oof[pre][si, te] = v
            print(f"  seed {seed} fold {fi + 1}/{len(folds)} "
                  f"({len(tr)}/{len(te)})  {time.time() - t0:6.0f}s", flush=True)
    return subs, y, g, all_oof, shift_oof


def report(y, g, all_oof, args, A=None, anames=None):
    from fomo26.common.metrics import auroc_ci
    from sklearn.metrics import roc_auc_score
    oof = all_oof.mean(0)                                    # average seeds
    evals = eval_epochs(args)
    print(f"\n{'epoch':>5} {'AUROC':>7} {'resid':>7}   {'[95% CI]':>16}")
    best = None
    for i, ep in enumerate(evals):
        a = roc_auc_score(y, oof[i])
        r = roc_auc_score(y, residualize_score(oof[i], A, y, g)) if A is not None else float("nan")
        mark = ""
        if best is None or r > best[1]:
            best, mark = (ep, r), " *"
        lo, hi = auroc_ci(y, oof[i], n_boot=500)[1:]
        print(f"{ep:5d} {a:7.3f} {r:7.3f}   [{lo:.3f}, {hi:.3f}]{mark}")
    i, ep = len(evals) - 1, evals[-1]
    fin = auroc_ci(y, oof[i])
    print(f"\nfinal epoch {ep}: AUROC {fin[0]:.3f} [{fin[1]:.3f}, {fin[2]:.3f}]")
    if A is not None:
        rr = auroc_ci(y, residualize_score(oof[i], A, y, g))
        print(f"  residualized: {rr[0]:.3f} [{rr[1]:.3f}, {rr[2]:.3f}]")
    if len(args.seeds) > 1:
        per = [roc_auc_score(y, all_oof[si, i]) for si in range(len(args.seeds))]
        print("  per-seed final: " + "  ".join(f"{v:.3f}" for v in per))
    return oof


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-unfrozen", type=int, default=0)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--tap", type=int, default=19)
    ap.add_argument("--pool", default="ribbon", choices=["ribbon", "topk"])
    ap.add_argument("--grid", type=int, default=2)
    ap.add_argument("--topk", type=float, default=0.05)
    ap.add_argument("--strip", action="store_true")
    ap.add_argument("--pool-mask", default="cortex", choices=["cortex", "brain"])
    ap.add_argument("--save-folds", action="store_true",
                    help="persist each fold's trainable weights for the container")
    ap.add_argument("--random-init", action="store_true",
                    help="scratch backbone: the pretrained-vs-scratch control")
    ap.add_argument("--adv", type=float, default=0.0,
                    help="gradient-reversal strength (0 = off)")
    ap.add_argument("--adv-weight", type=float, default=1.0,
                    help="weight of the adversary's own regression loss")
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-bb", type=float, default=1e-5)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--folds", type=int, default=6)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--track", default="methods", choices=["methods", "open"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--shift", nargs="*", default=[],
                    help="shift presets to score at the final epoch, e.g. clinical thick5")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    tag = args.tag or (f"{args.track}_u{args.n_unfrozen}_s{args.stride}_{args.pool}"
                       f"_{args.pool_mask}"
                       f"{'_strip' if args.strip else ''}{'_noaug' if args.no_aug else ''}")
    subs, y, g, all_oof, shift_oof = cross_validate(args)

    A = anames = None
    try:
        from fomo26.task5.residualize import acquisition_matrix
        A, anames, y2, g2 = acquisition_matrix()
        assert np.array_equal(y, y2) and np.array_equal(g, g2)
    except Exception as e:                                   # diagnostic, never fatal
        print(f"[warn] acquisition matrix unavailable: {str(e)[:120]}")

    oof = report(y, g, all_oof, args, A, anames)
    if shift_oof:
        from sklearn.metrics import roc_auc_score
        print(f"\n{'condition':12} {'AUROC':>7} {'resid':>7}")
        clean = roc_auc_score(y, oof[-1])
        print(f"{'clean':12} {clean:7.3f} "
              f"{roc_auc_score(y, residualize_score(oof[-1], A, y, g)) if A is not None else float('nan'):7.3f}")
        for pre, v in shift_oof.items():
            m = v.mean(0)
            # Covariates recomputed on the DEGRADED volume. Residualizing a
            # shifted score against covariates measured on its clean self would
            # be a leak, and would flatter the model exactly where it is being
            # tested (`shift_eval.shifted_features`).
            rr = float("nan")
            if A is not None:
                try:
                    from fomo26.task5.shift_eval import shifted_features
                    _, _, As, _ = shifted_features(pre)
                    rr = roc_auc_score(y, residualize_score(m, As, y, g))
                except Exception as e:
                    print(f"  [warn] shifted covariates for {pre}: {str(e)[:90]}")
            print(f"{pre:12} {roc_auc_score(y, m):7.3f} {rr:7.3f}")
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"{tag}.npz", oof=all_oof, subs=np.array(subs), y=y, g=g,
             epochs=np.array(eval_epochs(args)), config=json.dumps(vars(args)),
             **{f"shift_{k}": v for k, v in shift_oof.items()})
    print(f"\nsaved {OUT / (tag + '.npz')}")


if __name__ == "__main__":
    main()

"""Shared frozen-backbone feature-extraction core for downstream medical probes.

This is the ONE place that touches the SSL checkpoint. Everything below was
verified to load the current alldata teacher (vit3d_large, embed_dim=1080,
patch 16 -> 6x6x6=216 patch tokens) and produce correctly-normalized features.

Preprocessing (load_volume, norm="percentile"): per-volume
ScaleIntensityRangePercentiles(0.05, 99.95) -> [-1, 1], clip, then trilinear
resize to the global crop size.

CORRECTION (2026-07-29): this does NOT replicate pretraining, as this docstring used
to claim. alldata_ssl sets crops.use_3d_augmentation, which routes to
DataAugmentationDINO3D with ct_window=(-1000, 400) and ct_mean/ct_std=None; the dataset
(ct_volume.py) hands it RAW HU and transforms_3d.ct_window_and_normalize clamps to that
fixed window and scales to [0, 1]. So pretraining used a fixed global window -> [0,1],
not a per-volume percentile window -> [-1,1].

It is kept anyway, deliberately: every probe number on record was produced with it, and
switching normalization was measured to create a spurious "degradation" artifact. Changing it invalidates all probe comparisons, so treat
it as the probe's fixed convention rather than as a pretraining match. The seg harness
(seg/data.py) exposes the true pretraining window as normalization="ct_window".
"""
from __future__ import annotations

import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import nibabel as nib

_REPO = Path(__file__).resolve().parents[4]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import dinov3.distributed as distributed
from dinov3.configs import DinoV3SetupArgs, setup_config
from dinov3.models import build_model_for_eval


def load_volume(path, size=(96, 96, 96), device="cuda:0"):
    """Load a CT/MRI/.npy volume -> (1, *size) tensor, percentile-normalized to [-1,1].

    Collapses extra (temporal/4D cine) axes to 3D; pads degenerate dims.
    """
    path = str(path)
    if path.endswith(".npy"):
        arr = np.load(path).astype(np.float32)
    else:
        arr = nib.load(path).get_fdata().astype(np.float32)
    while arr.ndim > 3:
        arr = arr[..., 0]
    arr = np.nan_to_num(arr, nan=float(np.nanmean(arr)))
    lo, hi = np.percentile(arr, [0.05, 99.95])
    arr = np.clip((arr - lo) / (hi - lo + 1e-6) * 2 - 1, -1, 1)
    t = torch.from_numpy(arr).float().squeeze()
    while t.ndim < 3:
        t = t.unsqueeze(0)
    t = t[None]  # (1, D, H, W)
    t = F.interpolate(t[None], size=size, mode="trilinear", align_corners=False)[0]
    return t.to(device)


def load_backbone(config_path, ckpt_path, device="cuda:0"):
    """Build the eval backbone from a run config + teacher_checkpoint.pth."""
    if not distributed.is_enabled():
        distributed.enable(overwrite=True)
    setup_args = DinoV3SetupArgs(
        config_file=str(config_path), pretrained_weights=str(ckpt_path),
        shard_unsharded_model=False, output_dir="", opts=[],
    )
    cfg = setup_config(setup_args, strict_cfg=False)
    model = build_model_for_eval(cfg, str(ckpt_path)).to(device).eval()
    dt = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(
        getattr(cfg.compute_precision, "param_dtype", "bf16"), torch.bfloat16
    )
    return model, dt


@torch.no_grad()
def extract_features(model, samples, size, device, bs, autocast_dtype, feature="cls",
                     load_workers=8):
    """Frozen forward over `samples` (list of {"image": path}) -> (N, C) np.float32.

    feature="cls"  -> x_norm_clstoken
    feature="mean" -> mean-pooled x_norm_patchtokens

    Volume loading (the data-bound bottleneck on full-res CT) is parallelized with
    a thread pool so disk I/O overlaps GPU compute (GPU is otherwise starved).
    """
    feats = []
    n = len(samples)
    pool = ThreadPoolExecutor(max_workers=load_workers)
    try:
        for i in range(0, n, bs):
            chunk = samples[i : i + bs]
            vols = torch.stack(list(pool.map(lambda c: load_volume(c["image"], size, device), chunk)))
            with torch.autocast("cuda", dtype=autocast_dtype, enabled=autocast_dtype is not None):
                out = model.forward_features(vols)
            f = out["x_norm_patchtokens"].mean(dim=1) if feature == "mean" else out["x_norm_clstoken"]
            feats.append(f.float().cpu().numpy())
            print(f"    features {min(i + bs, n)}/{n}", flush=True)
    finally:
        pool.shutdown(wait=True)
    return np.concatenate(feats, axis=0)


def cached_task_features(cases, task_name, ckpt_iter, ckpt_path, config_path,
                         out_dir, size, bs, device, feature="cls", backbone_provider=None):
    """Extract (and disk-cache) features for a task's fixed, ordered case list.

    Cache key = hash(image paths) + iter + feature, so DIFFERENT tasks over the
    SAME images+order (e.g. artillery_osteo / artillery_bmd) share one cache and
    the backbone runs once. Case order must be deterministic.

    Pass a preloaded (model, dt) to avoid re-loading the backbone per task.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1("\n".join(c["image"] for c in cases).encode()).hexdigest()[:8]
    cache = out_dir / f"feats_{ckpt_iter}_n{len(cases)}_{feature}_{key}.npy"
    if cache.is_file():
        print(f"  [cache hit] {task_name}: {cache.name}")
        return np.load(cache)
    print(f"  extracting {feature} features: {task_name} @ ckpt {ckpt_iter} ({len(cases)} vols)")
    if backbone_provider is not None:
        model, dt = backbone_provider()          # memoized: load once per checkpoint
    else:
        model, dt = load_backbone(config_path, ckpt_path, device)
    feats = extract_features(model, cases, size, device, bs, dt, feature=feature)
    np.save(cache, feats)
    return feats

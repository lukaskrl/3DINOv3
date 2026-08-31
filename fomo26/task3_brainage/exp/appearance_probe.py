"""How much does APPEARANCE shift move our predictions? The untested axis.

Every augmentation condition so far degrades GEOMETRY -- thickness, orientation,
rotation, resolution. All of them were simulated by degrading SynthSR images, and
degrading a SynthSR image does not turn it into a native clinical acquisition.

Task 3's 494 finetuning cases are the ONLY skull-stripped, 1 mm isotropic data in the
whole challenge (measured: every other task ships native clinical scans at 5+ mm slices,
mostly not stripped). So our features were fitted entirely on synthetic reconstructions
with idealised contrast: no bias field, no acquisition noise, uniform tissue intensities,
p90 ~300-440 against ~100 for real clinical T1.

This applies realistic APPEARANCE corruptions with the shipped model and measures how far
predictions move. If a plausible bias field alone shifts predictions by several years, it
explains the leaderboard's 9.5 y bias -- and, because the shift has a direction, it
identifies the SIGN that calibrate.py cannot recover.

    appearance_probe.py <device> [n_cases]
"""
import sys, json, time
import numpy as np
import torch
sys.path.insert(0, '/home/lukas/projects/3Ddinov3')
from scipy.stats import pearsonr
from scipy import ndimage
from fomo26.task3_brainage.data import (find_cases, load_standardized, percentile_norm,
                                        center_in_box, background_threshold, LR_AXIS)
from fomo26.task3_brainage.extract import _tokens, CONFIG, CKPT
from fomo26.common.backbone import load_backbone
from fomo26.task3_brainage.members import RidgeMember
from fomo26.task3_brainage.physics import morphometry, feature_matrix

DEV = sys.argv[1] if len(sys.argv) > 1 else 'cuda:0'
N = int(sys.argv[2]) if len(sys.argv) > 2 else 120
OUT = '/tmp/claude-1000/-home-lukas-projects-3Ddinov3/f9326fa6-18c3-4cb8-9537-9c5c15df9497/scratchpad'
M = '/home/lukas/projects/3Ddinov3/build/task3/model'


def bias_field(shape, strength, rng):
    """Smooth multiplicative inhomogeneity, the classic MRI B1 artefact."""
    small = rng.normal(0, 1, size=(4, 4, 4))
    f = ndimage.zoom(small, [s / 4 for s in shape], order=3)[:shape[0], :shape[1], :shape[2]]
    f = f / (np.abs(f).max() + 1e-9)
    return 1.0 + strength * f


def corrupt(arr, kind, rng):
    fg = arr > background_threshold(arr)
    p90 = np.percentile(arr[fg], 90) if fg.any() else 1.0
    if kind == 'clean':
        return arr
    if kind == 'bias20':
        return arr * bias_field(arr.shape, 0.20, rng)
    if kind == 'bias30':
        return arr * bias_field(arr.shape, 0.30, rng)
    if kind == 'bias40':
        return arr * bias_field(arr.shape, 0.40, rng)
    if kind == 'noise':                     # Rician-ish, SNR ~ 20 on tissue
        s = 0.05 * p90
        return np.sqrt(np.maximum(arr + rng.normal(0, s, arr.shape), 0) ** 2
                       + rng.normal(0, s, arr.shape) ** 2).astype(np.float32)
    if kind == 'gamma0.7':
        return (p90 * np.power(np.clip(arr, 0, None) / p90, 0.7)).astype(np.float32)
    if kind == 'gamma1.4':
        return (p90 * np.power(np.clip(arr, 0, None) / p90, 1.4)).astype(np.float32)
    if kind == 'clinical':                  # bias + noise + mild contrast change together
        a = arr * bias_field(arr.shape, 0.30, rng)
        s = 0.04 * p90
        a = np.sqrt(np.maximum(a + rng.normal(0, s, a.shape), 0) ** 2
                    + rng.normal(0, s, a.shape) ** 2)
        return (p90 * np.power(np.clip(a, 0, None) / p90, 0.85)).astype(np.float32)
    raise ValueError(kind)


KINDS = ['clean', 'bias20', 'bias40', 'noise', 'gamma0.7', 'gamma1.4', 'clinical']

d = json.loads(open(f'{M}/model.json').read())
morph_m, deep_m = RidgeMember.from_dict(d['morph']), RidgeMember.from_dict(d['deep'])
w = float(d['blend_w_morph'])
bb, _ = load_backbone(CONFIG, CKPT, DEV); bb.eval()

rng = np.random.default_rng(0)
recs = find_cases()
idx = rng.choice(len(recs), size=min(N, len(recs)), replace=False)
res = {k: [] for k in KINDS}
ages = []
t0 = time.time()
for j, i in enumerate(idx):
    r = recs[i]; ages.append(r['age'])
    arr, _ = load_standardized(r['path'])
    for k in KINDS:
        a = corrupt(arr, k, np.random.default_rng(1000 + i))
        thr = background_threshold(a)
        pm = float(morph_m.predict(feature_matrix([morphometry(a, thr=thr)]))[0])
        vol = center_in_box(percentile_norm(a), mask=a > thr)
        x = torch.from_numpy(np.ascontiguousarray(vol))[None, None].to(DEV)
        with torch.no_grad():
            f = _tokens(bb, x)
            f = 0.5 * (f + _tokens(bb, torch.flip(x, dims=[2 + LR_AXIS])))
        pd_ = float(deep_m.predict(f[0].float().cpu().numpy().astype(np.float64)[None])[0])
        res[k].append((float(np.clip(w * pm + (1 - w) * pd_, 18, 95)), pm, pd_))
    if j % 10 == 0:
        print(f'  {j}/{len(idx)}  {time.time()-t0:.0f}s', flush=True)

y = np.array(ages)
print(f'\n=== appearance sensitivity, n={len(y)}, shipped model ===')
print(f'{"condition":<12}{"MAE":>7}{"r":>8}{"meanpred":>10}{"shift":>8}{"deep":>8}{"morph":>9}')
base = np.array([v[0] for v in res['clean']])
for k in KINDS:
    p = np.array([v[0] for v in res[k]]); pdv = np.array([v[2] for v in res[k]])
    pmv = np.array([v[1] for v in res[k]])
    print(f'{k:<12}{np.abs(p-y).mean():7.2f}{pearsonr(p,y)[0]:8.3f}{p.mean():10.1f}'
          f'{p.mean()-base.mean():+8.2f}{pdv.mean():8.1f}{pmv.mean():9.1f}')
np.savez(f'{OUT}/t3_appearance.npz', y=y,
         **{k: np.array([v[0] for v in res[k]]) for k in KINDS})

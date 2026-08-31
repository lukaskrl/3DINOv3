"""Does INFERENCE-TIME denoising help, on top of noise augmentation?

Augmentation makes the model tolerate noise. Denoising removes the noise instead --
moving validation input toward our SynthSR-like training distribution rather than
moving the model toward validation. They are complementary, and only the first has
been tried.

The obvious risk: denoising smooths exactly the fine detail stride 4 exists to read.
It could easily cost more than it saves, which is why this is measured before it goes
anywhere near a submission.

Extracts features for noise-corrupted volumes passed through a denoiser, so the
noise-augmented model can be scored on them.

    denoise_probe.py <device> <sigma> [stride]
"""
import sys, time
import numpy as np
import torch
sys.path.insert(0, '/home/lukas/projects/3Ddinov3')
from scipy import ndimage
from fomo26.common.backbone import load_backbone
from fomo26.task3_brainage.data import (find_cases, load_standardized, percentile_norm,
                                        center_in_box, background_threshold, cohort_of,
                                        LR_AXIS)
from fomo26.task3_brainage.extract import _tokens, CONFIG, CKPT
from fomo26.task3_brainage.exp.appearance import corrupt

DEV = sys.argv[1]
SIGMA = float(sys.argv[2])          # gaussian denoise width in voxels; 0 = none
STRIDE = int(sys.argv[3]) if len(sys.argv) > 3 else 4
OUT = '/tmp/claude-1000/-home-lukas-projects-3Ddinov3/f9326fa6-18c3-4cb8-9537-9c5c15df9497/scratchpad'

recs = find_cases()
ages = np.array([r['age'] for r in recs], dtype=np.float32)
coh = cohort_of(recs)
bb, _ = load_backbone(CONFIG, CKPT, DEV); bb.eval()

acc = None
t0 = time.time()
for i, r in enumerate(recs):
    arr, _ = load_standardized(r['path'])
    a = corrupt(arr, 'noise', np.random.default_rng(2000 + i))   # same seed as training cond
    if SIGMA > 0:
        a = ndimage.gaussian_filter(a, SIGMA).astype(np.float32)
    thr = background_threshold(a)
    v = center_in_box(percentile_norm(a), mask=a > thr)
    x = torch.from_numpy(np.ascontiguousarray(v))[None, None].to(DEV)
    with torch.no_grad():
        f = _tokens(bb, x, stride=STRIDE)
        f = 0.5 * (f + _tokens(bb, torch.flip(x, dims=[2 + LR_AXIS]), stride=STRIDE))
    if acc is None:
        acc = np.empty((len(recs), f.shape[1]), dtype=np.float32)
        print(f'  denoise sigma {SIGMA} on noisy input, stride {STRIDE}: dim {f.shape[1]}', flush=True)
    acc[i] = f[0].float().cpu().numpy()
    if i % 100 == 0:
        print(f'   {i}/{len(recs)} {time.time()-t0:.0f}s', flush=True)
np.savez(f'{OUT}/t3_denoise_s{STRIDE}_sig{SIGMA}.npz', tta=acc, ages=ages, coh=coh)
print(f'  saved sigma {SIGMA} in {time.time()-t0:.0f}s', flush=True)

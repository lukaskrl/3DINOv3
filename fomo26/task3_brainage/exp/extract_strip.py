"""Deep features under SKULL-STRIP boundary change -- diagnosis AND augmentation.

The CPU strip probe showed morphometry swings +5.67 y per voxel of mask erosion and
its r decays to 0.493 at erode-3, essentially the leaderboard's 0.483. But morphometry is
only 15% of the blend, so it can account for ~3.75 y of the estimated 9.5 y bias at most.
The deep member carries the other 85% and its strip sensitivity was never measured --
this measures it.

The same features double as an augmentation condition: our pool is SynthSR-stripped,
validation is SynthSeg-stripped, and those boundaries are not the same. Making the model
invariant to the boundary is the fix, exactly as it was for thickness and rotation.

    extract_strip.py <device> <erode_iters> [stride]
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

DEV = sys.argv[1]
ERODE = int(sys.argv[2])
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
    m = arr > background_threshold(arr)
    if ERODE > 0:
        m = ndimage.binary_erosion(m, iterations=ERODE)
    a = np.where(m, arr, 0.0).astype(np.float32)
    thr = background_threshold(a)
    v = center_in_box(percentile_norm(a), mask=a > thr)
    x = torch.from_numpy(np.ascontiguousarray(v))[None, None].to(DEV)
    with torch.no_grad():
        f = _tokens(bb, x, stride=STRIDE)
        f = 0.5 * (f + _tokens(bb, torch.flip(x, dims=[2 + LR_AXIS]), stride=STRIDE))
    if acc is None:
        acc = np.empty((len(recs), f.shape[1]), dtype=np.float32)
        print(f'  strip erode {ERODE}, stride {STRIDE}: dim {f.shape[1]}', flush=True)
    acc[i] = f[0].float().cpu().numpy()
    if i % 100 == 0:
        print(f'   {i}/{len(recs)} {time.time()-t0:.0f}s', flush=True)
np.savez(f'{OUT}/t3_strip_s{STRIDE}_e{ERODE}.npz', tta=acc, ages=ages, coh=coh)
print(f'  saved erode {ERODE} in {time.time()-t0:.0f}s', flush=True)

"""Feature extraction under APPEARANCE corruption -- new augmentation conditions.

Geometry augmentation (thickness / orientation / rotation) took the leaderboard from
34.5 to 15.1 but left r at 0.483 against 0.83-0.87 in local cohort transfer. The
remaining gap is appearance: our 494 cases are SynthSR reconstructions with idealised
contrast, while validation is native clinical acquisition. Degrading a SynthSR image
geometrically never produced that.

Same play as geometry: fit on the corrupted distribution.

    extract_appearance.py <device> <kind> [stride]

`kind` is one of the conditions in exp/appearance_probe.corrupt().
"""
import sys, time
import numpy as np
import torch
sys.path.insert(0, '/home/lukas/projects/3Ddinov3')
from fomo26.common.backbone import load_backbone
from fomo26.task3_brainage.data import (find_cases, load_standardized, percentile_norm,
                                        center_in_box, background_threshold, LR_AXIS)
from fomo26.task3_brainage.extract import _tokens, CONFIG, CKPT
from fomo26.task3_brainage.exp.appearance import corrupt   # side-effect-free module

DEV = sys.argv[1]
KIND = sys.argv[2]
STRIDE = int(sys.argv[3]) if len(sys.argv) > 3 else 4
OUT = '/tmp/claude-1000/-home-lukas-projects-3Ddinov3/f9326fa6-18c3-4cb8-9537-9c5c15df9497/scratchpad'

recs = find_cases()
ages = np.array([r['age'] for r in recs], dtype=np.float32)
from fomo26.task3_brainage.data import cohort_of
coh = cohort_of(recs)
bb, _ = load_backbone(CONFIG, CKPT, DEV); bb.eval()

acc = None
t0 = time.time()
for i, r in enumerate(recs):
    arr, _ = load_standardized(r['path'])
    # per-case seed so the corruption is deterministic and reproducible
    a = corrupt(arr, KIND, np.random.default_rng(2000 + i))
    thr = background_threshold(a)
    v = center_in_box(percentile_norm(a), mask=a > thr)
    x = torch.from_numpy(np.ascontiguousarray(v))[None, None].to(DEV)
    with torch.no_grad():
        f = _tokens(bb, x, stride=STRIDE)
        f = 0.5 * (f + _tokens(bb, torch.flip(x, dims=[2 + LR_AXIS]), stride=STRIDE))
    if acc is None:
        acc = np.empty((len(recs), f.shape[1]), dtype=np.float32)
        print(f'  appearance "{KIND}" stride {STRIDE}: dim {f.shape[1]}', flush=True)
    acc[i] = f[0].float().cpu().numpy()
    if i % 100 == 0:
        print(f'   {i}/{len(recs)} {time.time()-t0:.0f}s', flush=True)
np.savez(f'{OUT}/t3_app_s{STRIDE}_{KIND}.npz', tta=acc, ages=ages, coh=coh)
print(f'  saved "{KIND}" in {time.time()-t0:.0f}s', flush=True)

"""Slice-thickness augmentation with a selectable THICK AXIS.

`extract_blur_aug.py` degrades along RAS axis 2 (inferior-superior), i.e. it
simulates an axially-acquired scan. That is the common case but not the only one:
FOMO26 preprocessing is "RAS + SynthSeg skull-strip" over clinical acquisitions,
and a sagittal T1 reorients to RAS with its thick direction along axis 0 (L-R),
a coronal one along axis 1 (P-A). A model made invariant to blur along one axis
is not automatically invariant to blur along another -- the brain is not
isotropic, and neither is the damage.

So: same degradation, `--axis` selectable, so we can measure whether axis-2
augmentation transfers to axis-0/1 input or whether the training pool has to
cover all three orientations.

    extract_blur_axis.py <device> <stride> <thicknesses> <axis>
"""
import sys, time
import numpy as np
import torch
sys.path.insert(0, '/home/lukas/projects/3Ddinov3')
import torch.nn.functional as F
from fomo26.common.backbone import load_backbone
from fomo26.task3_brainage.data import load_all, percentile_norm, center_in_box, LR_AXIS
from fomo26.task3_brainage.extract import _tokens, CONFIG, CKPT

dev = sys.argv[1]
STRIDE = int(sys.argv[2]) if len(sys.argv) > 2 else 6
THICK = [float(t) for t in (sys.argv[3].split(',') if len(sys.argv) > 3 else ['4'])]
AXIS = int(sys.argv[4]) if len(sys.argv) > 4 else 2
OUT = '/tmp/claude-1000/-home-lukas-projects-3Ddinov3/f9326fa6-18c3-4cb8-9537-9c5c15df9497/scratchpad'


def degrade(a, spz, axis):
    """Simulate a thick-slice acquisition along `axis`, then the 1 mm resample back."""
    if spz <= 1.0:
        return a
    t = torch.from_numpy(np.ascontiguousarray(a))[None, None]
    full = list(a.shape)
    low = list(a.shape)
    low[axis] = max(1, int(round(a.shape[axis] / spz)))
    lo = F.interpolate(t, size=tuple(low), mode='trilinear', align_corners=False)
    return F.interpolate(lo, size=tuple(full), mode='trilinear', align_corners=False)[0, 0].numpy()


recs, vols, ages, coh = load_all()
bb, _ = load_backbone(CONFIG, CKPT, dev)
bb.eval()
for spz in THICK:
    acc = None
    t0 = time.time()
    for i in range(len(recs)):
        a = np.asarray(vols[i], dtype=np.float32)          # already 1 mm, [-1, 1]
        v = center_in_box(percentile_norm(degrade(a, spz, AXIS))) if spz > 1.0 else a
        x = torch.from_numpy(np.ascontiguousarray(v))[None, None].to(dev)
        with torch.no_grad():
            f = _tokens(bb, x, stride=STRIDE)
            f = 0.5 * (f + _tokens(bb, torch.flip(x, dims=[2 + LR_AXIS]), stride=STRIDE))
        if acc is None:
            acc = np.empty((len(recs), f.shape[1]), dtype=np.float32)
            print(f'  axis {AXIS} thickness {spz} mm: dim {f.shape[1]}', flush=True)
        acc[i] = f[0].float().cpu().numpy()
        if i % 100 == 0:
            print(f'   {i}/{len(recs)} {time.time()-t0:.0f}s', flush=True)
    np.savez(f'{OUT}/t3_blur_s{STRIDE}_ax{AXIS}_t{spz}.npz', tta=acc, ages=ages, coh=coh)
    print(f'  saved axis {AXIS} thickness {spz} in {time.time()-t0:.0f}s', flush=True)

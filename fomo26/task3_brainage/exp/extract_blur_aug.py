"""Slice-thickness-augmented feature extraction.

The val/test cohorts are clinical acquisitions at ~3.9 +- 1.9 mm slice thickness;
our entire training pool is 1 mm SynthSR reconstructions. Resampling to 1 mm fixes
the GEOMETRY but cannot restore lost detail, so the model still sees an input
distribution it was never fitted on. Fix: fit on features extracted from volumes
degraded to a range of slice thicknesses and resampled back, exactly as
`load_standardized` will do at inference.

Runs at STRIDE_OVERRIDE (default 6) rather than the production stride 4: 1.34 s
vs 10.4 s per forward makes a 4-thickness sweep over 494 cases feasible (~90 min
vs ~11 h). Stride 4 buys ~0.4 MAE on clean 1 mm data, which is small next to the
several-MAE thickness gap this is trying to close.
"""
import sys, time, numpy as np, torch
sys.path.insert(0, '/home/lukas/projects/3Ddinov3')
import torch.nn.functional as F
from fomo26.common.backbone import load_backbone
from fomo26.task3_brainage.data import load_all, percentile_norm, center_in_box, LR_AXIS
from fomo26.task3_brainage.extract import _tokens, CONFIG, CKPT

dev = sys.argv[1]
STRIDE = int(sys.argv[2]) if len(sys.argv) > 2 else 6
THICK = [float(t) for t in (sys.argv[3].split(',') if len(sys.argv) > 3 else ['1', '2', '4', '6'])]
OUT = '/tmp/claude-1000/-home-lukas-projects-3Ddinov3/f9326fa6-18c3-4cb8-9537-9c5c15df9497/scratchpad'

def degrade(a, spz):
    """Simulate a thick-slice acquisition, then the 1 mm resample inference will do."""
    if spz <= 1.0:
        return a
    t = torch.from_numpy(np.ascontiguousarray(a))[None, None]
    nz = max(1, int(round(a.shape[2] / spz)))
    lo = F.interpolate(t, size=(a.shape[0], a.shape[1], nz), mode='trilinear', align_corners=False)
    return F.interpolate(lo, size=a.shape, mode='trilinear', align_corners=False)[0, 0].numpy()

recs, vols, ages, coh = load_all()
bb, _ = load_backbone(CONFIG, CKPT, dev); bb.eval()
for spz in THICK:
    acc = None; t0 = time.time()
    for i in range(len(recs)):
        a = np.asarray(vols[i], dtype=np.float32)           # already 1 mm, [-1,1]
        v = center_in_box(percentile_norm(degrade(a, spz))) if spz > 1.0 else a
        x = torch.from_numpy(np.ascontiguousarray(v))[None, None].to(dev)
        with torch.no_grad():
            f = _tokens(bb, x, stride=STRIDE)
            f = 0.5 * (f + _tokens(bb, torch.flip(x, dims=[2 + LR_AXIS]), stride=STRIDE))
        if acc is None:
            acc = np.empty((len(recs), f.shape[1]), dtype=np.float32)
            print(f'  thickness {spz} mm: dim {f.shape[1]}', flush=True)
        acc[i] = f[0].float().cpu().numpy()
        if i % 150 == 0: print(f'   {i}/{len(recs)} {time.time()-t0:.0f}s', flush=True)
    np.savez(f'{OUT}/t3_blur_s{STRIDE}_t{spz}.npz', tta=acc, ages=ages, coh=coh)
    print(f'  saved thickness {spz} in {time.time()-t0:.0f}s', flush=True)

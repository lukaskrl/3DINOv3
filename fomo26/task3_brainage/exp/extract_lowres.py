"""Features under ISOTROPIC resolution loss -- the case single-axis blur cannot represent.

Every augmentation condition so far degrades exactly one axis: a thick-slice
acquisition with good in-plane resolution. A genuinely low-resolution acquisition
(1.3 x 1.3 x 5 mm, say) loses detail on all three axes at once, and the organizers
apply only RAS + skull-strip, so native in-plane spacing reaches us unmodified.

Simulated as: downsample to `res` mm isotropic, resample back to 1 mm -- exactly
what `load_standardized` will do to such a scan at inference.

    extract_lowres.py <device> <stride> <res_mm>
"""
import sys, time
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, '/home/lukas/projects/3Ddinov3')
from fomo26.common.backbone import load_backbone
from fomo26.task3_brainage.data import load_all, percentile_norm, center_in_box, LR_AXIS
from fomo26.task3_brainage.extract import _tokens, CONFIG, CKPT

dev = sys.argv[1]
STRIDE = int(sys.argv[2]) if len(sys.argv) > 2 else 4
RES = float(sys.argv[3]) if len(sys.argv) > 3 else 1.5
OUT = '/tmp/claude-1000/-home-lukas-projects-3Ddinov3/f9326fa6-18c3-4cb8-9537-9c5c15df9497/scratchpad'


def lowres(a, res):
    t = torch.from_numpy(np.ascontiguousarray(a))[None, None]
    low = tuple(max(1, int(round(s / res))) for s in a.shape)
    lo = F.interpolate(t, size=low, mode='trilinear', align_corners=False)
    return F.interpolate(lo, size=a.shape, mode='trilinear', align_corners=False)[0, 0].numpy()


recs, vols, ages, coh = load_all()
bb, _ = load_backbone(CONFIG, CKPT, dev)
bb.eval()
acc = None
t0 = time.time()
for i in range(len(recs)):
    a = np.asarray(vols[i], dtype=np.float32)
    v = center_in_box(percentile_norm(lowres(a, RES)))
    x = torch.from_numpy(np.ascontiguousarray(v))[None, None].to(dev)
    with torch.no_grad():
        f = _tokens(bb, x, stride=STRIDE)
        f = 0.5 * (f + _tokens(bb, torch.flip(x, dims=[2 + LR_AXIS]), stride=STRIDE))
    if acc is None:
        acc = np.empty((len(recs), f.shape[1]), dtype=np.float32)
        print(f'  isotropic {RES} mm: dim {f.shape[1]}', flush=True)
    acc[i] = f[0].float().cpu().numpy()
    if i % 100 == 0:
        print(f'   {i}/{len(recs)} {time.time()-t0:.0f}s', flush=True)
np.savez(f'{OUT}/t3_lowres_s{STRIDE}_r{RES}.npz', tta=acc, ages=ages, coh=coh)
print(f'  saved isotropic {RES} mm in {time.time()-t0:.0f}s', flush=True)

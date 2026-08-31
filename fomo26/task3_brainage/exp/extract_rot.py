"""Feature extraction under head ROTATION -- the oblique-affine risk.

`nib.as_closest_canonical` permutes and flips axes to reach RAS; it does NOT
resample an oblique affine. So a clinically angled acquisition (AC-PC aligned
slabs, gantry tilt) arrives ROTATED in the array, while every one of our 494
training volumes is conformed SynthSR output with the head in a canonical pose.
`center_in_box` removes translation but not rotation, and the ViT sees position
through RoPE-3D, so this is a real and so-far unmeasured axis of shift.

Rotation is applied to the preprocessed [-1, 1] volume with cval = AIR, then the
brain is re-centred -- i.e. exactly what a tilted head would look like coming out
of our own preprocessing.

    extract_rot.py <device> <stride> <degrees> <axis>

`axis` names the rotation AXIS: 0 rotates in the coronal-axial (y-z) plane, the
sagittal tilt that AC-PC alignment and gantry tilt actually produce.
"""
import sys, time
import numpy as np
import torch
sys.path.insert(0, '/home/lukas/projects/3Ddinov3')
from scipy import ndimage
from fomo26.common.backbone import load_backbone
from fomo26.task3_brainage.data import load_all, center_in_box, LR_AXIS, AIR
from fomo26.task3_brainage.extract import _tokens, CONFIG, CKPT

dev = sys.argv[1]
STRIDE = int(sys.argv[2]) if len(sys.argv) > 2 else 4
DEG = float(sys.argv[3]) if len(sys.argv) > 3 else 10.0
AXIS = int(sys.argv[4]) if len(sys.argv) > 4 else 0
OUT = '/tmp/claude-1000/-home-lukas-projects-3Ddinov3/f9326fa6-18c3-4cb8-9537-9c5c15df9497/scratchpad'
PLANE = tuple(a for a in range(3) if a != AXIS)

recs, vols, ages, coh = load_all()
bb, _ = load_backbone(CONFIG, CKPT, dev)
bb.eval()
acc = None
t0 = time.time()
for i in range(len(recs)):
    a = np.asarray(vols[i], dtype=np.float32)
    r = ndimage.rotate(a, DEG, axes=PLANE, reshape=False, order=1,
                       mode='constant', cval=AIR)
    v = center_in_box(r)
    x = torch.from_numpy(np.ascontiguousarray(v))[None, None].to(dev)
    with torch.no_grad():
        f = _tokens(bb, x, stride=STRIDE)
        f = 0.5 * (f + _tokens(bb, torch.flip(x, dims=[2 + LR_AXIS]), stride=STRIDE))
    if acc is None:
        acc = np.empty((len(recs), f.shape[1]), dtype=np.float32)
        print(f'  rot {DEG} deg about axis {AXIS} (plane {PLANE}): dim {f.shape[1]}', flush=True)
    acc[i] = f[0].float().cpu().numpy()
    if i % 100 == 0:
        print(f'   {i}/{len(recs)} {time.time()-t0:.0f}s', flush=True)
np.savez(f'{OUT}/t3_rot_s{STRIDE}_ax{AXIS}_d{DEG}.npz', tta=acc, ages=ages, coh=coh)
print(f'  saved rot {DEG} axis {AXIS} in {time.time()-t0:.0f}s', flush=True)

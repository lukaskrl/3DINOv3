"""Can the missing-resample bug REPRODUCE validation attempt 1 (MAE 34.506, r 0.215)?

Finding a bug that plausibly hurts is not the same as explaining an observed score.
This runs the SHIPPED model (build/task3/model/model.json, clean-fit, w_morph=0.30)
through the OLD, unresampled preprocessing, on volumes resampled to simulated
clinical geometry -- i.e. it replays the exact failure -- and compares the result to
the leaderboard numbers.

  * lands near 34.5 / 0.215  -> the bug is the whole story, and the fix is the fix
  * lands near 12  / 0.6     -> something ELSE also went wrong, and attempt 2
                                would burn on it

The old path was, in effect:

    arr = nib.load(path).get_fdata()          # NATIVE voxels, whatever the spacing
    vol = center_in_box(percentile_norm(arr)) # placed in a fixed VOXEL box

so a 3.9 mm acquisition puts a 45-slice brain into a 176-voxel-deep box and the
brain occupies the wrong physical extent. We reproduce that by resampling each 1 mm
case ONTO a simulated clinical grid (and stopping there -- no resample back), then
feeding the native voxel array to the old preprocessing.

Per-case geometry is sampled from the distribution the design doc states for
val/test: slice thickness N(3.9, 1.9) clipped to [1, 8], in-plane from
{0.9, 1.0, 1.1}. Fixed seed.

    reproduce_attempt1.py <device> [n_cases]
"""
import sys, json, time
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, '/home/lukas/projects/3Ddinov3')
from scipy.stats import pearsonr
from fomo26.common.backbone import load_backbone
from fomo26.task3_brainage.data import find_cases, percentile_norm, center_in_box, LR_AXIS
from fomo26.task3_brainage.extract import _tokens, CONFIG, CKPT
from fomo26.task3_brainage.members import RidgeMember
from fomo26.task3_brainage.physics import morphometry, feature_matrix

dev = sys.argv[1] if len(sys.argv) > 1 else 'cuda:0'
NCASE = int(sys.argv[2]) if len(sys.argv) > 2 else 160
MODEL = '/home/lukas/projects/3Ddinov3/build/task3/model/model.json'
OUT = '/tmp/claude-1000/-home-lukas-projects-3Ddinov3/f9326fa6-18c3-4cb8-9537-9c5c15df9497/scratchpad'
AGE_LO, AGE_HI = 5.0, 100.0

d = json.loads(open(MODEL).read())
morph_m, deep_m = RidgeMember.from_dict(d['morph']), RidgeMember.from_dict(d['deep'])
w = float(d['blend_w_morph'])
print(f"shipped model: w_morph={w}  spec={d['spec']}", flush=True)

rng = np.random.default_rng(0)
recs = find_cases()
idx = rng.choice(len(recs), size=min(NCASE, len(recs)), replace=False)

bb, _ = load_backbone(CONFIG, CKPT, dev)
bb.eval()

rows, t0 = [], time.time()
for k, i in enumerate(idx):
    import nibabel as nib
    r = recs[i]
    img = nib.as_closest_canonical(nib.load(r['path']))
    arr = np.asanyarray(img.dataobj, dtype=np.float32)
    nat = tuple(float(v) for v in img.header.get_zooms()[:3])

    # ---- simulate the CLINICAL acquisition grid (the val/test geometry) ------- #
    inp = float(rng.choice([0.9, 1.0, 1.1]))
    thk = float(np.clip(rng.normal(3.9, 1.9), 1.0, 8.0))
    tgt = (inp, inp, thk)
    shp = tuple(max(1, int(round(n * s / t))) for n, s, t in zip(arr.shape, nat, tgt))
    acq = F.interpolate(torch.from_numpy(np.ascontiguousarray(arr))[None, None],
                        size=shp, mode='trilinear', align_corners=False)[0, 0].numpy()

    # ---- the OLD pipeline: native voxels straight into a fixed VOXEL box ------ #
    p_morph = float(morph_m.predict(feature_matrix([morphometry(acq)]))[0])
    vol = center_in_box(percentile_norm(acq))
    x = torch.from_numpy(np.ascontiguousarray(vol))[None, None].to(dev)
    with torch.no_grad():
        f = _tokens(bb, x)
        f = 0.5 * (f + _tokens(bb, torch.flip(x, dims=[2 + LR_AXIS]), stride=d['spec']['stride']))
    p_deep = float(deep_m.predict(f[0].float().cpu().numpy().astype(np.float64)[None])[0])
    age = float(np.clip(w * p_morph + (1 - w) * p_deep, AGE_LO, AGE_HI))
    rows.append((r['age'], age, p_morph, p_deep, inp, thk))
    if k % 20 == 0:
        print(f'  {k}/{len(idx)}  {time.time()-t0:.0f}s', flush=True)

a = np.array(rows, dtype=float)
y, p, pm, pd_, inp, thk = a.T
print('\n=== OLD pipeline on simulated clinical geometry ===')
print(f'n={len(y)}  simulated thickness {thk.mean():.2f} +- {thk.std():.2f} mm')
print(f'  blend   MAE {np.abs(p-y).mean():6.2f}   r {pearsonr(p,y)[0]:.3f}   '
      f'mean pred {p.mean():5.1f} (true {y.mean():.1f})')
print(f'  morph   MAE {np.abs(np.clip(pm,AGE_LO,AGE_HI)-y).mean():6.2f}   '
      f'r {pearsonr(pm,y)[0]:.3f}   mean {pm.mean():5.1f}')
print(f'  deep    MAE {np.abs(np.clip(pd_,AGE_LO,AGE_HI)-y).mean():6.2f}   '
      f'r {pearsonr(pd_,y)[0]:.3f}   mean {pd_.mean():5.1f}')
print(f'  saturated at the clamp: {(p >= AGE_HI - 1e-6).mean()*100:.0f}% of cases')
print('\nLEADERBOARD attempt 1:  MAE 34.506   r 0.215')
np.savez(f'{OUT}/t3_repro_attempt1.npz', y=y, pred=p, morph=pm, deep=pd_, inplane=inp, thick=thk)

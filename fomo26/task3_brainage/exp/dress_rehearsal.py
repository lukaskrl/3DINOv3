"""End-to-end dress rehearsal on REAL NIfTI files at clinical geometry.

Attempt 1 was verified on host arrays and never on files, which is precisely how a
geometry bug survived to the leaderboard. This writes actual .nii.gz fixtures and
runs the shipped `predict_one` over them.

PAIRED DESIGN. Every case is rendered twice: once clean (1 mm isotropic RAS) and
once clinical (thick slices + an OBLIQUE affine + a non-RAS axis order). The headline
number is |clinical - clean| per case, which measures exactly what broke last time
and is immune to the fact that the model was fitted on all 494 cases -- an in-sample
absolute MAE would be optimistic, but the paired difference is not.

The obliquity is baked into the AFFINE, not into the array. `as_closest_canonical`
only permutes and flips axes, so it cannot undo a rotation -- which is the real
scenario for an angled clinical acquisition, and the one our rotation augmentation
is meant to cover.
"""
import os
import sys, json, time
import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F
sys.path.insert(0, '/home/lukas/projects/3Ddinov3')
from scipy.stats import pearsonr
from fomo26.task3_brainage.data import find_cases, load_standardized
from fomo26.task3_brainage.extract import load_backbone_for_eval
from fomo26.task3_brainage.predict import load_model, predict_one

DEV = sys.argv[1] if len(sys.argv) > 1 else 'cuda:0'
N = int(sys.argv[2]) if len(sys.argv) > 2 else 30
FIX = os.environ.get('T3_REHEARSAL_DIR', '/home/lukas/data/fomo26_u/t3_rehearsal')
MODEL = os.environ.get('T3_MODEL_DIR', '/home/lukas/projects/3Ddinov3/build/task3/model')
import os
os.makedirs(FIX, exist_ok=True)


def rot_affine(deg, axis, spacing):
    c, s = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
    R = np.eye(3)
    a, b = [k for k in range(3) if k != axis]
    R[a, a] = c; R[a, b] = -s; R[b, a] = s; R[b, b] = c
    A = np.eye(4)
    A[:3, :3] = R @ np.diag(spacing)
    return A


def write_case(arr, spacing, deg, axis, order, path):
    """Resample onto a clinical grid and save with an oblique (and re-ordered) affine."""
    shp = tuple(max(1, int(round(n / s))) for n, s in zip(arr.shape, spacing))
    a = F.interpolate(torch.from_numpy(np.ascontiguousarray(arr))[None, None],
                      size=shp, mode='trilinear', align_corners=False)[0, 0].numpy()
    A = rot_affine(deg, axis, spacing)
    if order is not None:                       # store on a non-RAS axis order
        a = np.transpose(a, order)
        A[:3, :3] = A[:3, :3][:, list(order)]
    nib.save(nib.Nifti1Image(a.astype(np.float32), A), path)
    return a.shape


rng = np.random.default_rng(7)
recs = find_cases()
idx = rng.choice(len(recs), size=N, replace=False)
morph_m, deep_m, w, meta = load_model(MODEL)
bb = load_backbone_for_eval(DEV, config=f'{MODEL}/config.yaml', ckpt=f'{MODEL}/backbone.pth')

rows, t0 = [], time.time()
for k, i in enumerate(idx):
    r = recs[i]
    arr, _ = load_standardized(r['path'])            # 1 mm RAS reference
    clean_p = f'{FIX}/c{k:03d}_clean.nii.gz'
    nib.save(nib.Nifti1Image(arr.astype(np.float32), np.eye(4)), clean_p)

    thk = float(np.clip(rng.normal(3.0, 1.2), 1.0, 6.0))
    inp = float(rng.choice([0.9, 1.0, 1.1]))
    deg = float(rng.choice([0, 0, 5, 8, 12, -10]))
    ax = int(rng.choice([0, 1]))
    order = [None, None, (1, 0, 2), (0, 2, 1)][int(rng.integers(0, 4))]
    clin_p = f'{FIX}/c{k:03d}_clin.nii.gz'
    shp = write_case(arr, (inp, inp, thk), deg, ax, order, clin_p)

    a_clean = predict_one(clean_p, morph_m, deep_m, w, bb, DEV)[0]
    a_clin, pm, pd_, nat, _raw = predict_one(clin_p, morph_m, deep_m, w, bb, DEV)
    rows.append((r['age'], a_clean, a_clin, thk, inp, deg))
    print(f'  [{k+1}/{N}] {r["subject"]} true {r["age"]:.0f}  clean {a_clean:5.1f}  '
          f'clinical {a_clin:5.1f}  (|d|={abs(a_clin-a_clean):4.1f}; {inp}x{inp}x{thk:.1f}mm '
          f'{deg:+.0f}deg shape {shp})', flush=True)

a = np.array(rows, dtype=float)
y, pc, pk, thk, inp, deg = a.T
d = np.abs(pk - pc)
print(f'\n=== dress rehearsal, n={len(y)}, {time.time()-t0:.0f}s ===')
print(f'  clean    : MAE {np.abs(pc-y).mean():5.2f}  r {pearsonr(pc,y)[0]:.3f}  (IN-SAMPLE -- optimistic)')
print(f'  clinical : MAE {np.abs(pk-y).mean():5.2f}  r {pearsonr(pk,y)[0]:.3f}  (IN-SAMPLE -- optimistic)')
print(f'  PAIRED |clinical - clean| : mean {d.mean():.2f}  median {np.median(d):.2f}  max {d.max():.2f}')
print(f'  cases differing > 5 y : {(d>5).sum()}/{len(d)}   > 10 y : {(d>10).sum()}/{len(d)}')
print(f'  mean pred clean {pc.mean():.1f} vs clinical {pk.mean():.1f} (true {y.mean():.1f})')
np.savez(os.environ.get('T3_REHEARSAL_NPZ','/tmp/claude-1000/-home-lukas-projects-3Ddinov3/f9326fa6-18c3-4cb8-9537-9c5c15df9497/scratchpad/t3_rehearsal.npz'),
         y=y, clean=pc, clin=pk, thick=thk, inplane=inp, deg=deg)

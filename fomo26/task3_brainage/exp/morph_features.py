"""Morphometric feature extraction for FOMO26 Task 3 (brain age).

Skull-stripped 1mm T1w. Age's dominant T1 correlate is atrophy: brain volume
falls and CSF (dark on T1) rises. Estimate tissue fractions by 3-class
thresholding inside the brain mask, after scaling by the white-matter mode so
the fractions are comparable across the arbitrary per-volume intensity scale.
"""
import numpy as np, nibabel as nib, glob, os, json
from multiprocessing import Pool
from scipy import ndimage

ROOT = '/home/lukas/data/FOMO300K-eval/Task_3'

def feats(path):
    sub = path.split('/')[-3]
    d = np.asanyarray(nib.load(path).dataobj, dtype=np.float32)
    m = d > 0
    nvox = int(m.sum())
    v = d[m]
    # WM mode: the brightest large peak in T1. Use the 90th pct as a robust scale.
    scale = np.percentile(v, 90)
    vn = v / max(scale, 1e-6)
    # tissue fractions in WM-normalised units (CSF<0.35, GM 0.35-0.75, WM>0.75)
    csf = float((vn < 0.35).mean()); gm = float(((vn >= 0.35) & (vn < 0.75)).mean())
    wm  = float((vn >= 0.75).mean())
    # ventricle proxy: dark voxels in the deep interior (erode mask hard)
    inner = ndimage.binary_erosion(m, iterations=12)
    dv = d[inner] / max(scale, 1e-6) if inner.any() else np.array([1.0])
    vent = float((dv < 0.35).mean())
    # surface-to-volume: sulcal widening raises it
    surf = float((m ^ ndimage.binary_erosion(m)).sum()) / max(nvox, 1)
    # bbox extents (head size ~ sex proxy)
    idx = [np.where(m.any(axis=tuple(a for a in range(3) if a != ax)))[0] for ax in range(3)]
    ext = [float(i.max() - i.min() + 1) for i in idx]
    return dict(sub=sub, nvox=nvox, csf=csf, gm=gm, wm=wm, vent=vent, surf=surf,
                ex=ext[0], ey=ext[1], ez=ext[2],
                p50=float(np.percentile(vn, 50)), p10=float(np.percentile(vn, 10)),
                skew=float(((vn - vn.mean())**3).mean() / (vn.std()**3 + 1e-9)))

if __name__ == '__main__':
    fs = sorted(glob.glob(f'{ROOT}/preprocessed/*/*/t1w.nii.gz'))
    with Pool(12) as p:
        rows = p.map(feats, fs)
    for r in rows:
        r['age'] = float(open(f"{ROOT}/labels/{r['sub']}/ses-01/labels.txt").read().strip())
    json.dump(rows, open('/tmp/claude-1000/-home-lukas-projects-3Ddinov3/f9326fa6-18c3-4cb8-9537-9c5c15df9497/scratchpad/t3_morph.json','w'))
    print('done', len(rows))

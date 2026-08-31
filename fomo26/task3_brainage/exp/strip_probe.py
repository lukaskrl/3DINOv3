"""How sensitive are we to the SKULL-STRIP boundary?

Our 494 cases are SynthSR-stripped (88% exact zeros). Validation is SynthSeg-stripped,
and the other FOMO26 tasks are variously stripped or not at all (measured: Task 1 80%
zeros, Task 2 7.8%, Task 4 51.6%, Task 5 10.6%) -- so the organizers are not uniform and
the val mask is certainly not produced the same way ours was.

This matters more for morphometry than anything else: `nvox`, `surf` and the extents ARE
the mask. If SynthSeg's boundary sits a few voxels in or out of SynthSR's, every case
shifts in the SAME direction, which is a bias generator rather than a noise source.

Morphometry is CPU-only, so this runs alongside the GPU jobs. Erosion/dilation of the
foreground mask stands in for a tighter/looser strip.
"""
import sys, json
import numpy as np
sys.path.insert(0, '/home/lukas/projects/3Ddinov3')
from concurrent.futures import ProcessPoolExecutor
from scipy import ndimage
from scipy.stats import pearsonr
from fomo26.task3_brainage.data import find_cases, load_standardized, background_threshold
from fomo26.task3_brainage.physics import morphometry, feature_matrix, FEATURES
from fomo26.task3_brainage.members import RidgeMember

SP = '/tmp/claude-1000/-home-lukas-projects-3Ddinov3/f9326fa6-18c3-4cb8-9537-9c5c15df9497/scratchpad'
DELTAS = [-3, -2, -1, 0, 1, 2]      # negative = erode (tighter strip), positive = dilate


def one(path):
    arr, _ = load_standardized(path)
    thr = background_threshold(arr)
    m0 = arr > thr
    out = []
    for d in DELTAS:
        if d == 0:
            m = m0
        elif d < 0:
            m = ndimage.binary_erosion(m0, iterations=-d)
        else:
            m = ndimage.binary_dilation(m0, iterations=d)
        a = np.where(m, arr, 0.0).astype(np.float32)
        out.append([morphometry(a, thr=0.0)[k] for k in FEATURES])
    return out


if __name__ == '__main__':
    recs = find_cases()
    n = int(sys.argv[1]) if len(sys.argv) > 1 else len(recs)
    recs = recs[:n]
    y = np.array([r['age'] for r in recs], dtype=float)
    with ProcessPoolExecutor(12) as ex:
        rows = list(ex.map(one, [r['path'] for r in recs], chunksize=2))
    X = np.asarray(rows, dtype=np.float64)          # (N, len(DELTAS), 12)
    np.savez(f'{SP}/t3_strip_probe.npz', X=X, deltas=np.array(DELTAS), ages=y)

    mm = RidgeMember.from_dict(json.loads(
        open('/home/lukas/projects/3Ddinov3/build/task3/model/model.json').read())['morph'])
    base = mm.predict(feature_matrix([dict(zip(FEATURES, r)) for r in X[:, DELTAS.index(0), :]]))
    print(f"\n=== morphometry vs skull-strip boundary, n={len(y)} ===")
    print(f"{'mask':<14}{'MAE':>7}{'r':>8}{'meanpred':>10}{'shift':>8}")
    for j, d in enumerate(DELTAS):
        p = mm.predict(feature_matrix([dict(zip(FEATURES, r)) for r in X[:, j, :]]))
        tag = f"{'erode' if d<0 else 'dilate' if d>0 else 'as-is'} {abs(d)}" if d else "as-is"
        print(f"{tag:<14}{np.abs(p-y).mean():7.2f}{pearsonr(p,y)[0]:8.3f}"
              f"{p.mean():10.1f}{p.mean()-base.mean():+8.2f}")

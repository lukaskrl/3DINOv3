"""Checks for the nnU-Net resampling port (dinov3/eval/medical/seg/resample_nnunet.py).

    PYTHONPATH=. ./env/bin/python tests/test_resample_nnunet.py

Self-contained. Covers the separate-z decision table, the memory-lean order-0 path
against scipy's full 3-D `map_coordinates`, and the invariant that label resampling can
never invent a class.

The port was additionally verified BIT-IDENTICAL to nnU-Net's own implementation by
running both across the two venvs (nnunetv2 lives in env_nnunet/, so it cannot be
imported here). To reproduce, run this under env_nnunet/bin/python with
`--emit-reference <file>` to dump nnU-Net's outputs, then under env/bin/python with
`--check-reference <file>`:

    ./env_nnunet/bin/python tests/test_resample_nnunet.py --emit-reference /tmp/ref.npy
    PYTHONPATH=. ./env/bin/python tests/test_resample_nnunet.py --check-reference /tmp/ref.npy

Last run: 8/8 cases identical (image order-3 and label order-1; separate-z on axis 0 and
axis 2; isotropic; and the (0.24, 1.25, 1.25) two-axis-tie case).
"""
import sys

import numpy as np
from pathlib import Path
import os

# Dataset / repo roots are machine specific; override via the environment.
REPO_ROOT = os.environ.get("REPO_ROOT", str(Path(__file__).resolve().parents[1]))

ok = lambda c, m: print(("PASS " if c else "FAIL ") + m)


def _cases():
    """(shape, current_spacing, new_spacing) covering each branch of the decision table."""
    rng = np.random.default_rng(0)
    out = []
    for shp, cs, ns in [((40, 64, 58), (5.0, 0.72, 0.72), (2.0, 0.6845703125, 0.6845703125)),
                        ((30, 40, 44), (1.0, 1.0, 1.0), (1.5, 1.5, 1.5)),
                        ((24, 36, 36), (0.24, 1.25, 1.25), (1.0, 1.0, 1.0)),
                        ((28, 50, 46), (0.72, 0.72, 5.0), (0.6845703125, 0.6845703125, 2.0))]:
        img = rng.normal(0, 300, size=(1, *shp)).astype(np.float32)
        seg = rng.integers(0, 6, size=(1, *shp)).astype(np.uint8)
        seg[0, shp[0] // 3:shp[0] // 2, shp[1] // 3:shp[1] // 2, shp[2] // 3:shp[2] // 2] = 7
        out.append((shp, cs, ns, img, seg))
    return out


def emit_reference(path):
    sys.path.insert(0, f"{REPO_ROOT}/env_nnunet/lib/python3.10/site-packages")
    from nnunetv2.preprocessing.resampling.default_resampling import (
        resample_data_or_seg, determine_do_sep_z_and_axis, compute_new_shape)
    recs = []
    for shp, cs, ns, img, seg in _cases():
        for is_seg, arr, order in [(False, img, 3), (True, seg, 1)]:
            dsz, ax = determine_do_sep_z_and_axis(None, cs, ns)
            new_shape = compute_new_shape(arr[0].shape, cs, ns)
            res = resample_data_or_seg(arr, new_shape, is_seg=is_seg, axis=ax, order=order,
                                       do_separate_z=dsz, order_z=0,
                                       dtype_out=np.float32 if not is_seg else arr.dtype)
            recs.append(dict(cs=cs, ns=ns, is_seg=is_seg, order=order, dsz=dsz, ax=ax,
                             new_shape=new_shape, inp=arr, out=res))
            print(f"  {shp} cs={cs} is_seg={is_seg} -> sep_z={dsz} axis={ax} {tuple(new_shape)}")
    np.save(path, np.array(recs, dtype=object), allow_pickle=True)
    print(f"wrote {len(recs)} reference records to {path}")


def check_reference(path):
    from dinov3.eval.medical.seg.resample_nnunet import (
        resample_data_or_seg, determine_do_sep_z_and_axis, compute_new_shape)
    good = True
    for r in np.load(path, allow_pickle=True):
        dsz, ax = determine_do_sep_z_and_axis(None, r["cs"], r["ns"])
        new_shape = compute_new_shape(r["inp"][0].shape, r["cs"], r["ns"])
        res = resample_data_or_seg(r["inp"], new_shape, is_seg=r["is_seg"], axis=ax,
                                   order=r["order"], do_separate_z=dsz, order_z=0,
                                   dtype_out=np.float32 if not r["is_seg"] else r["inp"].dtype)
        same = (dsz == r["dsz"] and ax == r["ax"]
                and tuple(new_shape) == tuple(r["new_shape"]) and np.array_equal(res, r["out"]))
        good &= same
        ok(same, f"bit-identical to nnU-Net: cs={r['cs']} is_seg={r['is_seg']} sep_z={dsz} axis={ax}")
    print("ALL IDENTICAL" if good else "MISMATCH")
    return good


def main():
    from dinov3.eval.medical.seg.resample_nnunet import (
        determine_do_sep_z_and_axis, compute_new_shape, resample_to_spacing,
        _take_nearest, _lowres_axis_coords)
    from scipy.ndimage import map_coordinates

    # ---- decision table -----------------------------------------------------
    for cs, ns, want in [((5.0, 0.72, 0.72), (2.0, 0.685, 0.685), (True, 0)),      # AMOS
                         ((0.72, 0.72, 5.0), (0.685, 0.685, 2.0), (True, 2)),      # our RAS order
                         ((1.0, 1.0, 1.0), (1.5, 1.5, 1.5), (False, None)),        # isotropic
                         ((0.24, 1.25, 1.25), (1.0, 1.0, 1.0), (False, None))]:    # two-axis tie
        got = determine_do_sep_z_and_axis(None, cs, ns)
        ok(got == want, f"separate-z decision {cs} -> {got}")
    ok(tuple(compute_new_shape((104, 512, 512), (5.0, 0.72, 0.72), (2.0, 0.685, 0.685)))
       == (260, 538, 538), "compute_new_shape matches nnU-Net's rounding")

    # ---- the memory-lean order-0 path == scipy's full 3-D map_coordinates ---
    rng = np.random.default_rng(1)
    for orig, new, axis in [(40, 100, 0), (46, 115, 2), (37, 19, 1), (11, 11, 0)]:
        shp = [13, 17, 19]
        shp[axis] = orig
        v = rng.normal(size=shp)
        fast = _take_nearest(v, axis, _lowres_axis_coords(orig, new))
        tgt = list(v.shape)
        tgt[axis] = new
        g = np.mgrid[:tgt[0], :tgt[1], :tgt[2]].astype(np.float64)
        for d in range(3):
            g[d] = (float(v.shape[d]) / tgt[d]) * (g[d] + 0.5) - 0.5
        ok(np.array_equal(fast, map_coordinates(v, g, order=0, mode="nearest")),
           f"order-0 fast path == scipy map_coordinates (axis {axis}, {orig}->{new})")

    # ---- label resampling never invents a class ----------------------------
    seg = np.zeros((1, 28, 50, 46), dtype=np.uint8)
    seg[0, 5:12, 10:20, 8:18] = 3
    seg[0, 14:18, 25:32, 20:28] = 7
    res, dsz, ax = resample_to_spacing(seg, (0.72, 0.72, 5.0), (0.685, 0.685, 2.0), is_seg=True)
    ok(set(np.unique(res).tolist()) <= {0, 3, 7},
       f"label values after resampling stay in the input set: {sorted(np.unique(res).tolist())}")
    ok(dsz and ax == 2, "label resampling took the separate-z path on the slice axis")

    img = rng.normal(0, 300, size=(1, 28, 50, 46)).astype(np.float32)
    res, _, _ = resample_to_spacing(img, (0.72, 0.72, 5.0), (0.685, 0.685, 2.0))
    # 28*0.72/0.685 -> 29, 50*0.72/0.685 -> 53, 46*5.0/2.0 -> 115
    ok(res.dtype == np.float32 and tuple(res.shape) == (1, 29, 53, 115),
       f"image resampling shape/dtype {res.dtype} {tuple(res.shape)}")


if __name__ == "__main__":
    if "--emit-reference" in sys.argv:
        emit_reference(sys.argv[sys.argv.index("--emit-reference") + 1])
    elif "--check-reference" in sys.argv:
        sys.exit(0 if check_reference(sys.argv[sys.argv.index("--check-reference") + 1]) else 1)
    else:
        main()

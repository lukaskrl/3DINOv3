"""Generate paired smoke-test fixtures: clean 1 mm RAS + clinical geometry.

Self-contained and deterministic, so the smoke test can run on ANY machine that has
the Task 3 dataset -- notably the build host, which does not share a filesystem with
wherever the model was fitted.

Each case is written twice:
  <tag>_clean.nii.gz   1 mm isotropic RAS, the geometry the members were fitted on
  <tag>_clin.nii.gz    thick slices + a TILTED BRAIN + a non-RAS axis order

The tilt is applied to the ARRAY CONTENT, and this is the correction that matters.
An earlier version encoded obliquity in the affine only -- and `as_closest_canonical`
permutes and flips axes but never resamples, so it dropped the rotation entirely and
the "oblique" fixture came out byte-identical to the clean one. The smoke test passed
with a suspicious |diff| of exactly 0.00 on that case, which is what exposed it.

Physically, an obliquely acquired scan samples the head on tilted slices, so the brain
sits tilted WITHIN the voxel array, and a permute/flip reorientation leaves that tilt in
place. Rotating the content is therefore the faithful simulation -- and the same one
`exp/extract_rot.py` uses to build the rotation augmentation conditions.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def rot_affine(deg, axis, spacing):
    c, s = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
    R = np.eye(3)
    a, b = [k for k in range(3) if k != axis]
    R[a, a] = c; R[a, b] = -s; R[b, a] = s; R[b, b] = c
    A = np.eye(4)
    A[:3, :3] = R @ np.diag(spacing)
    return A


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="/home/lukas/data/fomo26_u/t3_rehearsal")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    import nibabel as nib
    import torch
    import torch.nn.functional as F
    from fomo26.task3_brainage.data import find_cases, load_standardized

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    recs = find_cases()
    if not recs:
        raise SystemExit("error: no Task 3 cases found. Set FOMO_TASK3_ROOT.")
    rng = np.random.default_rng(args.seed)
    # STRATIFY BY AGE. A uniform random draw of 6 from this set is mostly young --
    # cohort B is 294 of 494 with mean 35.6 -- and a fixture set spanning 22-34 years
    # cannot distinguish a working model from one that predicts the cohort mean.
    # Take one case from each of n equal age quantiles instead.
    ages = np.array([r["age"] for r in recs], dtype=float)
    n = min(args.n, len(recs))
    order = np.argsort(ages)
    idx = np.array([rng.choice(chunk) for chunk in np.array_split(order, n)])

    meta = {}
    for k, i in enumerate(idx):
        r = recs[i]
        arr, _ = load_standardized(r["path"])
        tag = f"c{k:03d}"
        nib.save(nib.Nifti1Image(arr.astype(np.float32), np.eye(4)),
                 str(out / f"{tag}_clean.nii.gz"))

        thk = float(np.clip(rng.normal(3.0, 1.2), 1.0, 6.0))
        inp = float(rng.choice([0.9, 1.0, 1.1]))
        deg = float(rng.choice([-15, -10, 5, 8, 12]))
        ax = int(rng.choice([0, 1]))
        order = [None, (1, 0, 2), (0, 2, 1)][int(rng.integers(0, 3))]
        sp = (inp, inp, thk)

        # tilt the CONTENT first (the head is angled in the scanner), then sample it
        # onto the thick-slice grid -- the order a real acquisition applies them in
        from scipy import ndimage
        plane = tuple(k for k in range(3) if k != ax)
        tilted = ndimage.rotate(arr, deg, axes=plane, reshape=False, order=1,
                                mode="constant", cval=0.0)
        shp = tuple(max(1, int(round(n / s))) for n, s in zip(tilted.shape, sp))
        a = F.interpolate(torch.from_numpy(np.ascontiguousarray(tilted))[None, None],
                          size=shp, mode="trilinear", align_corners=False)[0, 0].numpy()
        A = rot_affine(deg, ax, sp)
        if order is not None:
            a = np.transpose(a, order)
            A[:3, :3] = A[:3, :3][:, list(order)]
        nib.save(nib.Nifti1Image(a.astype(np.float32), A), str(out / f"{tag}_clin.nii.gz"))

        meta[tag] = {"subject": r["subject"], "age": r["age"],
                     "spacing": sp, "deg": deg, "axis": ax, "shape": list(a.shape)}
        print(f"  {tag}  {r['subject']}  age {r['age']:.0f}  "
              f"{inp}x{inp}x{thk:.1f}mm {deg:+.0f}deg  {a.shape}", flush=True)

    (out / "fixtures.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {len(meta)} paired fixtures to {out}")


if __name__ == "__main__":
    main()

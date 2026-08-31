#!/usr/bin/env python
"""Run the organizers' Task 4 output checks against `predict.py`, without Apptainer.

WHY THIS EXISTS. `container-validator` needs a built .sif, and building needs
privileges this dev container does not have. But every check in its
`multiclass_segmentation_nifti` suite is a property of the OUTPUT FILE, not of the
image: 3D, shape equal to the input, integer-valued, labels within [0, 2], finite.
Those can be asserted here, on the same entrypoint invoked the same way
(`python predict.py --t2 IN --output OUT`), which means the host build is the last
step rather than the first place a bug shows up. Re-run the real validator on the
.sif afterwards -- this replaces the debugging loop, not the sign-off.

THE CASE THAT MATTERS. The shipped fixture is 32x32x16 at 1 mm with no head in it,
smaller than the 96^3 ROI on every axis. So the very first thing the challenge runs
is the degenerate path -- localizer on a volume with no anatomy, ROI larger than the
image. Task 2's notes record that an all-zero mask FAILS validation outright rather
than merely scoring zero; here `check_output_labels_in_range` also rejects an empty
volume outright ("Output volume is empty"), so the degenerate path must still emit a
well-formed labelled volume.

  PYTHONPATH=. ./env/bin/python fomo26/task4_trigeminal/container/selfcheck.py
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import nibabel as nib
import numpy as np

REPO = Path(__file__).resolve().parents[3]
ENTRY = REPO / "fomo26" / "task4_trigeminal" / "predict.py"
FIXTURE = REPO / "container-validator" / "container_validator" / "data" / "inputs" / "task4" / "case_001" / "t2w.nii.gz"
MAX_LABEL = 2


def checks(out_path: Path, in_path: Path):
    """The organizers' multiclass_segmentation_nifti suite, verbatim in effect."""
    res = []
    try:
        img = nib.load(str(out_path))
    except Exception as e:                                    # noqa: BLE001
        return [("output_is_nifti", False, f"{type(e).__name__}: {e}")]
    res.append(("output_is_nifti", True, f"loaded {out_path.name}"))

    data = np.asanyarray(img.dataobj)
    res.append(("output_is_3d", data.ndim == 3, f"ndim={data.ndim} shape={data.shape}"))

    ref = nib.load(str(in_path)).shape
    res.append(("output_shape_matches_input", tuple(data.shape) == tuple(ref),
                f"{tuple(data.shape)} vs input {tuple(ref)}"))

    dt = data.dtype
    if np.issubdtype(dt, np.integer):
        res.append(("output_dtype_is_integer", True, f"integer dtype {dt}"))
    elif np.issubdtype(dt, np.floating):
        ok = np.array_equal(data, np.round(data))
        res.append(("output_dtype_is_integer", ok,
                    f"float dtype {dt}, integer-valued={ok}"))
    else:
        res.append(("output_dtype_is_integer", False, f"dtype {dt} is neither"))

    if data.size == 0:
        res.append(("output_labels_in_range", False, "output volume is empty"))
    else:
        lo, hi = int(data.min()), int(data.max())
        res.append(("output_labels_in_range", lo >= 0 and hi <= MAX_LABEL,
                    f"observed [{lo}, {hi}], allowed [0, {MAX_LABEL}]"))

    res.append(("output_is_finite", bool(np.all(np.isfinite(data.astype(np.float64)))),
                "all finite"))
    # Not a validator check, but an empty foreground scores 0 on Dice AND 0 on NSD
    # (the organizers' NSD returns 0.0 even when both masks are empty), so it can
    # never gain and can only lose. Reported, never fatal.
    present = sorted(int(v) for v in np.unique(data))
    res.append(("~foreground_present", set(present) >= {1, 2},
                f"labels present: {present}"))
    return res


def run_one(name, in_path, model_dir=None, device=None):
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "output.nii.gz"
        cmd = [sys.executable, str(ENTRY), "--t2", str(in_path), "--output", str(out)]
        env = {"PYTHONPATH": str(REPO)}
        if model_dir:
            env["FOMO_MODEL_DIR"] = str(model_dir)
        if device:
            env["CUDA_VISIBLE_DEVICES"] = device
        import os
        e = dict(os.environ, **env)
        t0 = time.time()
        p = subprocess.run(cmd, capture_output=True, text=True, env=e)
        dt = time.time() - t0
        if p.returncode != 0:
            tail = "\n".join((p.stderr or p.stdout).strip().splitlines()[-12:])
            print(f"\n=== {name}: ENTRYPOINT FAILED (rc={p.returncode}, {dt:.1f}s)\n{tail}")
            return False, dt
        rows = checks(out, in_path)
        hard = [r for r in rows if not r[0].startswith("~")]
        ok = all(r[1] for r in hard)
        print(f"\n=== {name}   {'PASS' if ok else 'FAIL'}   {dt:.1f}s"
              f"   {'(within' if dt < 120 else '(EXCEEDS'} the 120 s/case budget)")
        for n, good, msg in rows:
            print(f"    [{'ok' if good else 'XX'}] {n:<28} {msg}")
        return ok, dt


def synth(path, shape, zooms=(1.0, 1.0, 1.0), mode="noise"):
    rng = np.random.default_rng(0)
    if mode == "zeros":
        a = np.zeros(shape, np.float32)
    elif mode == "constant":
        a = np.full(shape, 42.0, np.float32)
    else:
        a = rng.gamma(2.0, 30.0, shape).astype(np.float32)
    aff = np.diag(list(zooms) + [1.0])
    nib.save(nib.Nifti1Image(a, aff), str(path))
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model_dir", default=str(Path(__file__).parent / "build" / "model"))
    ap.add_argument("--real", default=None, help="a real T2 to time the true workload")
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    if not Path(args.model_dir).is_dir():
        raise SystemExit(f"no staged model at {args.model_dir} -- run package.py first")

    tmp = Path(tempfile.mkdtemp())
    cases = []
    if FIXTURE.is_file():
        cases.append(("validator fixture 32x32x16 @1mm", FIXTURE))
    cases += [
        ("synthetic all-zeros 32x32x16", synth(tmp / "z.nii.gz", (32, 32, 16), mode="zeros")),
        ("synthetic constant 64x64x64", synth(tmp / "c.nii.gz", (64, 64, 64), mode="constant")),
        ("synthetic anisotropic 256x256x24 @0.8/0.8/5mm",
         synth(tmp / "a.nii.gz", (256, 256, 24), (0.8, 0.8, 5.0))),
        # THIN SLABS -- the two-window path. Everything above has shape[0] < 96 and so
        # takes the single-centred-window fallback instead; the one exception
        # (256x256x24) is coarse enough that its window fits trivially. That blind spot
        # is how submission 9777137 shipped a ValueError ("ROI ... misses a volume") on
        # thin acquisitions and came back INVALID, having passed 15/15 organizer checks
        # and 5/5 here. A 40 mm axial CISS slab at 0.5 mm is 82 slices; these bracket it
        # and go well past it, because the anchor's -6.59 mm S offset can put a window
        # centre outside a volume only a few slices deep.
        ("thin slab 512x512x82 @0.5mm (40mm CISS)",
         synth(tmp / "s82.nii.gz", (512, 512, 82), (0.5, 0.5, 0.5))),
        ("thin slab 384x384x40 @0.6mm",
         synth(tmp / "s40.nii.gz", (384, 384, 40), (0.6, 0.6, 0.6))),
        ("very thin slab 512x512x12 @0.5mm",
         synth(tmp / "s12.nii.gz", (512, 512, 12), (0.5, 0.5, 0.5))),
        ("degenerate slab 100x100x8 @0.5mm",
         synth(tmp / "s08.nii.gz", (100, 100, 8), (0.5, 0.5, 0.5))),
    ]
    if args.real:
        cases.append(("REAL case (runtime is the point)", Path(args.real)))

    results = []
    for name, p in cases:
        results.append((name, *run_one(name, p, args.model_dir, args.device)))

    print("\n" + "=" * 72)
    bad = [r for r in results if not r[1]]
    slow = [r for r in results if r[2] >= 120]
    for name, ok, dt in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {dt:7.1f}s  {name}")
    if slow:
        print(f"\n{len(slow)} case(s) over the 120 s/case limit")
    print(f"\n{len(results) - len(bad)}/{len(results)} passed")
    return 1 if bad or slow else 0


if __name__ == "__main__":
    sys.exit(main())

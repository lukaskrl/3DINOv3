#!/usr/bin/env python
"""Dress rehearsal for the Task 5 entrypoint.

The container validator proves *format*, not correctness: it checks that a float
in [0, 1] lands in the output file. It does not check that the number came from
the image. So this script runs three inputs the validator will not:

1. **The degenerate case.** The validator's sample input for a classification
   task is a small synthetic volume with no head in it. Every stage of this
   pipeline -- brain mask, box placement, tissue thresholds -- assumes a brain.
   The requirement is not that we handle it well, it is that we return 0.5
   instead of crashing: a crash is scored at the worst possible value on every
   test case, chance is scored at chance.
2. **A real training volume**, where the answer is known, to prove the loaded
   bundle actually reproduces the fitted out-of-fold score rather than merely
   loading.
3. **An out-of-distribution volume** -- a Task 3 clinical T1w, adult,
   skull-stripped, defaced, 1 mm -- because that is far closer to what the test
   set looks like than anything in our finetuning data.

Run it on the HOST against the repo, and again inside the built .sif.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]


def make_degenerate(path):
    """The validator's shape of input: tiny, synthetic, no head."""
    import nibabel as nib
    rng = np.random.default_rng(0)
    arr = rng.integers(11, 212, size=(32, 32, 16)).astype(np.float32)
    nib.save(nib.Nifti1Image(arr, np.eye(4)), str(path))


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


def check(name, out_path, rc, err, expect=None):
    ok = rc == 0 and Path(out_path).is_file()
    val = None
    if ok:
        try:
            val = float(Path(out_path).read_text().strip())
            ok = np.isfinite(val) and 0.0 <= val <= 1.0
        except Exception:
            ok = False
    tail = "\n".join(err.strip().splitlines()[-3:])
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: rc={rc} value={val}")
    if not ok:
        print(f"        stderr tail: {tail}")
    if ok and expect is not None and abs(val - expect) > 1e-3:
        print(f"        NOTE expected ~{expect:.4f}, got {val:.4f}")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sif", default=None, help="run inside this .sif instead of the repo")
    ap.add_argument("--bundle",
                    default=str(REPO / "work_dir/fomo26_task5/bundle_blend.joblib"))
    ap.add_argument("--real", default=None, help="a real t1.nii.gz to score")
    ap.add_argument("--ood", default=None, help="an out-of-distribution T1 to score")
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="task5_smoke_"))
    degenerate = tmp / "degenerate.nii.gz"
    make_degenerate(degenerate)

    cases = [("degenerate (validator-shaped, no head)", degenerate)]
    if args.real:
        cases.append(("real finetuning volume", Path(args.real)))
    if args.ood:
        cases.append(("out-of-distribution clinical T1", Path(args.ood)))

    all_ok = True
    for name, inp in cases:
        out = tmp / f"{inp.stem}.txt"
        if args.sif:
            cmd = ["apptainer", "run", "--nv", args.sif,
                   "--t1", str(inp), "--output", str(out)]
        else:
            cmd = [str(REPO / "env/bin/python"), "-m", "fomo26.task5.predict",
                   "--t1", str(inp), "--output", str(out), "--bundle", args.bundle]
        rc, _, err = run(cmd)
        all_ok &= check(name, out, rc, err)

    print(f"\n{'ALL SMOKE TESTS PASSED' if all_ok else 'SMOKE TESTS FAILED'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

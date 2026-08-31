#!/usr/bin/env python
"""Assemble `build/task67/{app,model}` for the tasks 6+7 container.

Every rule here was paid for by an earlier task:

* **Stage OUTSIDE `fomo26/`.** `Apptainer.def` copies the whole `fomo26` tree, so a
  model dir living inside it ships twice -- task 1 turned a 7.6 GB image into 12 GB
  that way, silently, and still "worked".
* **Stage PER TASK.** A shared `build/model` already leaked task 1's fold weights
  into task 3's image. The stray-file check below fails the build instead of shipping.
* **Copy only what inference imports**, filtering build artefacts and weights.

It also asserts the shipped bundle agrees with the live `spec.py`. That check is the
whole reason this is a script and not a `cp`: the whitening matrix is only meaningful
against the exact readout it was fitted on, and a tap or stride mismatch produces an
image that loads cleanly and emits nonsense. `spec.py` has no third-party imports, so
this runs under a stock `python3` on the build host, which has no virtualenv.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SKIP_DIRS = {"__pycache__", "container", "exp", ".git", "build", "work_dir"}
SKIP_SUFFIX = {".pth", ".pt", ".npz", ".npy", ".sif", ".log", ".zip", ".joblib", ".csv"}


def copy_tree(src: Path, dst: Path):
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for p in src.rglob("*"):
        if any(part in SKIP_DIRS for part in p.relative_to(src).parts):
            continue
        rel = p.relative_to(src)
        if p.is_dir():
            (dst / rel).mkdir(parents=True, exist_ok=True)
        elif p.suffix not in SKIP_SUFFIX:
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst / rel)


def read_spec(bundle: Path):
    """Pull spec_json out of the .npz without importing numpy (build host has none).

    Parse the .npy header rather than searching for the first `{`: that header is
    itself a python dict literal, so brace-hunting finds `{'descr': ...}` and not the
    payload. bundle.py stores the spec as a uint8 array precisely so the bytes after
    the header are exactly the UTF-8 JSON.
    """
    with zipfile.ZipFile(bundle) as z:
        name = next(n for n in z.namelist() if n.startswith("spec_json"))
        raw = z.read(name)
    if raw[:6] != b"\x93NUMPY":
        raise SystemExit(f"{name} is not a .npy payload")
    major = raw[6]
    hlen_bytes, off = (2, 10) if major == 1 else (4, 12)
    hlen = int.from_bytes(raw[off - hlen_bytes:off], "little")
    header = raw[off - hlen_bytes:off + hlen].decode("latin-1")
    if "uint8" not in header and "|u1" not in header:
        raise SystemExit(f"spec_json has unexpected dtype in header: {header.strip()}")
    return json.loads(raw[off + hlen:].decode("utf-8"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", required=True, help="bundle_*.npz from bundle.py")
    ap.add_argument("--config", default=str(REPO / "work_dir/fomo300k/config.yaml"))
    ap.add_argument("--ckpt", default=str(REPO / "work_dir/fomo300k/teacher_213799.pth"))
    ap.add_argument("--out", default=str(REPO / "build" / "task67"))
    args = ap.parse_args()

    bundle = Path(args.bundle)
    if not bundle.is_file():
        raise SystemExit(f"no bundle at {bundle} -- run `python -m "
                         f"fomo26.task67_embedding.bundle` first")

    sys.path.insert(0, str(REPO))
    from fomo26.task67_embedding.spec import FALLBACK_DIM, OUT_MM, POOL, SHAPE, STRIDE

    spec = read_spec(bundle)
    bad = [(k, spec.get(k), v) for k, v in (("pool", POOL), ("out_mm", OUT_MM),
                                            ("shape", list(SHAPE)))
           if spec.get(k) != v]
    if bad:
        raise SystemExit(f"bundle disagrees with spec.py: {bad}")
    if spec["stride"] != STRIDE:
        print(f"NOTE stride {spec['stride']} differs from spec default {STRIDE} "
              f"(fine -- predict.py reads it from the bundle)")
    if spec["cond_dim"] != FALLBACK_DIM:
        # Not an error: the staged copy of spec.py is rewritten to match below, so
        # the two can never disagree INSIDE the image. Keeping this manual would
        # make shipping a second variant a hand-edit away from an unusable
        # submission, and the failure is silent until the whole cohort is rejected.
        print(f"NOTE FALLBACK_DIM {FALLBACK_DIM} -> {spec['cond_dim']} in the "
              f"staged spec.py (repo copy untouched)")
    print(f"bundle spec: tap={spec['tap']} stride={spec['stride']} pool_out="
          f"{spec['pool_out']} cls={spec['use_cls']} tta={spec['tta']} "
          f"{spec['cond_mode']}/{spec['cond_dim']} alpha={spec.get('alpha')} "
          f"drop={spec.get('drop_first')} norm={spec['norm']} fit_n={spec['fit_n']}")

    out = Path(args.out)
    app, model = out / "app", out / "model"
    copy_tree(REPO / "fomo26", app / "fomo26")
    copy_tree(REPO / "dinov3", app / "dinov3")
    # container/ is filtered by SKIP_DIRS but predict.py must remain importable
    (app / "fomo26" / "task67_embedding" / "container").mkdir(parents=True, exist_ok=True)
    (app / "fomo26" / "task67_embedding" / "container" / "__init__.py").touch()
    # vendor/ holds the organizers' metrics package: analysis only, never imported by
    # predict.py. Dropping it keeps the image free of a scikit-learn dependency.
    shutil.rmtree(app / "fomo26" / "task67_embedding" / "vendor", ignore_errors=True)

    # Pin the staged fallback to what this bundle actually emits. A failed case must
    # still write a vector of the RIGHT length: `lp_fomo.py` raises on inconsistent
    # feature dimensions, so one wrong-length case costs the entire submission, not
    # just that subject.
    staged_spec = app / "fomo26" / "task67_embedding" / "spec.py"
    txt = staged_spec.read_text()
    txt, n = re.subn(r"(?m)^FALLBACK_DIM = \d+$",
                     f"FALLBACK_DIM = {spec['cond_dim']}", txt)
    if n != 1:
        raise SystemExit(f"could not rewrite FALLBACK_DIM in {staged_spec} "
                         f"({n} matches) -- refusing to ship")
    staged_spec.write_text(txt)
    check = [l for l in txt.splitlines() if l.startswith("FALLBACK_DIM")]
    print(f"staged spec.py: {check[0]}")

    if model.exists():
        shutil.rmtree(model)
    model.mkdir(parents=True)
    shutil.copy2(bundle, model / "bundle.npz")
    shutil.copy2(args.config, model / "config.yaml")
    # resolve the symlink deliberately: a dangling link inside the image would fail
    # at inference time rather than at build time
    shutil.copy2(Path(args.ckpt).resolve(), model / "teacher.pth")

    stray = {p.name for p in model.iterdir()} - {"bundle.npz", "config.yaml", "teacher.pth"}
    if stray:
        raise SystemExit(f"stray files in {model}: {sorted(stray)} -- refusing to ship")

    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"staged {out}  ({total / 1e9:.2f} GB)")
    for p in sorted(model.iterdir()):
        print(f"  model/{p.name}  {p.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()

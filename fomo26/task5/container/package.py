#!/usr/bin/env python
"""Assemble `build/task5/{app,model}` for the Task 5 container.

Everything here exists because of mistakes earlier tasks already paid for:

* **Stage OUTSIDE `fomo26/`.** `Apptainer.def` copies the whole `fomo26` tree into
  the image, so a model dir living inside it ships twice. Task 1 shipped a
  sibling task's 5 GB of checkpoints this way and turned a 7.6 GB image into 12 GB.
* **Stage PER TASK.** `build/model` is shared; Task 3 found Task 1's fold weights
  and a stale `meta.json` sitting in its model dir. Task 5 uses `build/task5/`,
  and the stray-file check below fails the build rather than shipping them.
* **Copy only what inference imports**, filtering build artefacts and weights.

It also asserts the fitted bundle agrees with the live `spec.py` constants. That
check is the whole reason this is a script and not a `cp`: the logistic
coefficients are only meaningful against the exact feature construction they were
fitted on, and a stride or tap mismatch produces a container that loads cleanly
and predicts nonsense. `spec.py` deliberately has no third-party imports, so this
runs under a stock `python3` on the build host with no virtualenv.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SKIP_DIRS = {"__pycache__", "container", "exp", ".git", "build", "work_dir"}
SKIP_SUFFIX = {".pth", ".pt", ".npz", ".sif", ".log", ".zip", ".joblib"}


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


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    # Default is the SHIPPED blend bundle. `bundle.joblib` is the superseded
    # anchor-only model and is kept only for comparison -- defaulting to it would
    # let a plain `build.sh` silently package the wrong model.
    ap.add_argument("--bundle",
                    default=str(REPO / "work_dir/fomo26_task5/bundle_blend.joblib"))
    ap.add_argument("--config", default=str(REPO / "work_dir/fomo300k/config.yaml"))
    ap.add_argument("--ckpt", default=str(REPO / "work_dir/fomo300k/teacher_213799.pth"))
    ap.add_argument("--out", default=str(REPO / "build" / "task5"))
    args = ap.parse_args()

    bundle_path = Path(args.bundle)
    if not bundle_path.is_file():
        raise SystemExit(f"no bundle at {bundle_path} -- run fit.py --save-bundle first")

    out = Path(args.out)
    app, model = out / "app", out / "model"

    # ---- guard against train/inference drift --------------------------------- #
    sys.path.insert(0, str(REPO))
    from fomo26.task5 import spec
    import joblib
    b = joblib.load(bundle_path)
    # The two tracks read different checkpoints at different depths -- fomo300k is
    # a ViT-L/16 tapped at 19 of 24, alldata_ssl_v2 a ViT-B/8 where 19 is not even
    # a valid block index. So the drift check is against the constants for the
    # bundle's OWN track, not against the methods ones.
    track = b.get("track", "methods")
    want = (("stride", spec.STRIDE if track == "methods" else spec.STRIDE_OPEN),
            ("tap", spec.TAP if track == "methods" else spec.TAP_OPEN),
            ("pool", spec.POOL))
    mismatches = [(k, b.get(k), v) for k, v in want
                  if "deep" in b["members"] and b.get(k) != v]
    if mismatches:
        raise SystemExit(f"bundle (track={track}) disagrees with spec.py: "
                         + repr(mismatches))
    needs_backbone = "deep" in b["members"]

    # And the weights actually being staged must be the ones it was fitted on.
    # Shipping the other track's checkpoint would load cleanly -- same class, same
    # loader -- and predict from a backbone the coefficients have never seen.
    if needs_backbone:
        fitted, staged = Path(b["ckpt"]).resolve(), Path(args.ckpt).resolve()
        if fitted != staged:
            raise SystemExit(f"bundle was fitted on {fitted}\nbut --ckpt stages "
                             f"{staged} -- refusing to ship")
    print(f"bundle members: {b['members']}  track={b.get('track')}  "
          f"backbone {'required' if needs_backbone else 'NOT required'}")

    # ---- stage ---------------------------------------------------------------- #
    copy_tree(REPO / "fomo26", app / "fomo26")
    copy_tree(REPO / "dinov3", app / "dinov3")
    # container/ is skipped by SKIP_DIRS but predict.py must be importable
    (app / "fomo26" / "task5" / "container").mkdir(parents=True, exist_ok=True)
    (app / "fomo26" / "task5" / "container" / "__init__.py").touch()

    if model.exists():
        shutil.rmtree(model)
    model.mkdir(parents=True)
    shutil.copy2(bundle_path, model / "bundle.joblib")
    if needs_backbone:
        shutil.copy2(args.config, model / "config.yaml")
        # follow the symlink deliberately: a dangling link inside the image would
        # fail at load time rather than at build time
        shutil.copy2(Path(args.ckpt).resolve(), model / "backbone.pth")

    expected = {"bundle.joblib"} | ({"config.yaml", "backbone.pth"} if needs_backbone else set())
    stray = {p.name for p in model.iterdir()} - expected
    if stray:
        raise SystemExit(f"stray files in {model}: {sorted(stray)} -- refusing to ship")

    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"staged {out}  ({total / 1e9:.2f} GB)")
    for p in sorted(model.iterdir()):
        print(f"  model/{p.name}  {p.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()

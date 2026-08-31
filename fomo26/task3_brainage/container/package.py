#!/usr/bin/env python
"""Assemble `build/model` and a clean `build/app` for the Task 3 container.

Everything here exists because of a mistake Task 1 already paid for:

* **Stage OUTSIDE `fomo26/`.** `Apptainer.def` copies the whole `fomo26` tree into
  the image, so a model dir living inside it ships twice. Task 1 shipped a
  sibling task's 5 GB of checkpoints this way and turned a 7.6 GB image into 12 GB.
* **Copy only what inference imports**, filtering build artefacts and weights, so
  the image cannot pick up whatever else happens to be in the tree.
* **Stage PER TASK.** `build/model` is shared across tasks; Task 1 stages there
  too, and its 300 MB of fold weights plus a stale `meta.json` were found sitting
  in this task's model dir. Task 3 uses `build/task3/`, and the stray-file check
  below fails the build rather than silently shipping someone else's weights.
* **Resolve the backbone symlink.** `build/model/backbone.pth` is a symlink during
  development; `shutil.copy` follows it, which is what we want -- a dangling
  symlink inside the image would fail at load time, not at build time.

It also asserts that the fitted `model.json` agrees with the live `spec.py`
constants (spec.py, not extract.py: this must run under a stock python3 on the
build host, with no torch and no project virtualenv). That check is the whole reason this script exists rather than a `cp`:
the ridge coefficients are only meaningful against the exact feature construction
they were fitted on, and a stride or tap mismatch would produce a container that
loads cleanly and predicts nonsense.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model_dir", default=str(REPO / "build" / "task3" / "model"),
                    help="dir written by fit.py (model.json)")
    ap.add_argument("--config", default=str(REPO / "work_dir/fomo300k/config.yaml"))
    ap.add_argument("--ckpt", default=str(REPO / "work_dir/fomo300k/teacher_213799.pth"))
    args = ap.parse_args()

    out = Path(args.model_dir)
    mj = out / "model.json"
    if not mj.is_file():
        raise SystemExit(f"no model.json in {out} -- run fit.py first")

    # ---- guard against train/inference drift ---------------------------------- #
    from fomo26.task3_brainage.spec import POOL, STRIDE, TAP
    spec = json.loads(mj.read_text())["spec"]
    live = {"stride": STRIDE, "tap": TAP, "pool": POOL}
    bad = {k: (spec.get(k), v) for k, v in live.items() if spec.get(k) != v}
    if bad:
        raise SystemExit(
            "model.json was fitted with a DIFFERENT feature spec than extract.py "
            f"currently defines: {bad} (fitted, live). Re-run fit.py, or the "
            "container will load cleanly and predict nonsense.")
    print(f"  spec check OK: stride {STRIDE}, tap {TAP}, pool {POOL}^3")

    # ---- weights + config ----------------------------------------------------- #
    for src, dst in ((args.ckpt, out / "backbone.pth"), (args.config, out / "config.yaml")):
        src = Path(src).resolve()
        if not src.is_file():
            raise SystemExit(f"missing {src}")
        if dst.is_symlink():
            dst.unlink()                      # replace the dev symlink with a real copy
        if not dst.is_file() or dst.stat().st_size != src.stat().st_size:
            print(f"  copying {src.name} -> {dst}")
            shutil.copy(src, dst)
    # ---- refuse to ship anything we did not put here -------------------------- #
    expected = {"model.json", "backbone.pth", "config.yaml"}
    stray = sorted(p.name for p in out.iterdir() if p.name not in expected)
    if stray:
        raise SystemExit(
            f"unexpected files in {out}: {stray}\n"
            "This dir must contain exactly " + ", ".join(sorted(expected)) + ". "
            "Leftovers from another task's packaging would ship inside the image "
            "(Task 1's fold*.pth, 300 MB, were found here once). Remove them and re-run.")
    model_gb = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e9

    # ---- clean app tree ------------------------------------------------------- #
    app = out.parent / "app"
    if app.exists():
        shutil.rmtree(app)
    app.mkdir(parents=True)

    def drop(_dir, names):
        return {n for n in names
                if n in ("build", "__pycache__", ".git", "exp", "container")
                or n.endswith((".sif", ".pth", ".npz", ".npy", ".pyc"))}

    shutil.copytree(REPO / "dinov3", app / "dinov3", ignore=drop)
    (app / "fomo26").mkdir()
    shutil.copy(REPO / "fomo26" / "__init__.py", app / "fomo26" / "__init__.py")
    for sub in ("common", "task3_brainage"):
        shutil.copytree(REPO / "fomo26" / sub, app / "fomo26" / sub, ignore=drop)

    entry = app / "fomo26/task3_brainage/predict.py"
    if not entry.is_file():
        raise SystemExit(f"entrypoint missing from the staged tree: {entry}")

    app_mb = sum(f.stat().st_size for f in app.rglob("*") if f.is_file()) / 1e6
    print(f"\nmodel dir {out}  ({model_gb:.2f} GB)")
    print(f"app tree  {app}  ({app_mb:.0f} MB)")
    print(f"blend w_morph = {json.loads(mj.read_text())['blend_w_morph']}")


if __name__ == "__main__":
    main()

"""Cache the morphometry block for every row of a proxy CSV.

Runs deepbet on CPU by design: the GPUs are saturated by the stride-4 superset
extraction, which is on the critical path for the submission deadline, and this
pass is embarrassingly parallel across processes.
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from fomo26.task67_embedding import morph
from fomo26.task67_embedding.data import BrainMasker, prepare_volume


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=0, help="first N rows only (fit sets)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--no-gpu", type=int, default=1)
    args = ap.parse_args()

    rows = list(csv.DictReader(args.csv.open()))
    if args.limit:
        rows = rows[:args.limit]
    rows = rows[args.shard::args.nshards]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    todo = [r for r in rows if not (args.out_dir / f"{r['ptid']}.npy").is_file()]
    print(f"[{args.csv.stem} {args.shard}/{args.nshards}] {len(todo)}/{len(rows)} to do",
          flush=True)
    if not todo:
        return
    masker = BrainMasker(no_gpu=bool(args.no_gpu))
    t0, ok, fail = time.time(), 0, 0
    for i, r in enumerate(todo, 1):
        dst = args.out_dir / f"{r['ptid']}.npy"
        try:
            vol, info = prepare_volume(r["nifti_path"], masker=masker, want_mask=True)
            f = morph.features(vol, info)
            if f.shape[0] != morph.DIM or not np.isfinite(f).all():
                raise ValueError(f"bad morph vector {f.shape}")
            tmp = dst.with_suffix(".tmp.npy")
            np.save(tmp, f)
            tmp.replace(dst)
            ok += 1
        except Exception as exc:                                   # noqa: BLE001
            fail += 1
            if fail <= 5:
                print(f"   FAIL {r['ptid']}: {type(exc).__name__}: {exc}", flush=True)
        if i % 25 == 0 or i == len(todo):
            el = time.time() - t0
            print(f"  [{i}/{len(todo)}] ok={ok} fail={fail} {el/i:.2f}s/case "
                  f"eta={(len(todo)-i)*el/i/60:.0f}min", flush=True)


if __name__ == "__main__":
    main()

"""Extract the superset feature tensor for every row of a proxy CSV.

One `<ptid>.npy` per subject, float16, shape (2, n_taps, 1 + POOL^3, C):
plane 0 = as given, plane 1 = left-right mirrored (grid mirrored back).
Resumable -- existing files are skipped, so a killed run costs only the case in flight.
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from fomo26.task67_embedding.data import BrainMasker, prepare_volume
from fomo26.task67_embedding.extract import (CKPT, CONFIG, load_backbone_for_eval,
                                             superset_from_volume)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--stride", type=int, default=None)
    ap.add_argument("--taps", type=int, nargs="+", default=None,
                    help="transformer blocks to store. Default is spec.TAPS, which is "
                         "sized for the 24-block ViT-L; the Open-track ViT-B has 12 "
                         "blocks, so it needs its own set (e.g. 2 3 5 8 11).")
    ap.add_argument("--norm", default="volume", choices=("volume", "brain"))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()

    rows = list(csv.DictReader(args.csv.open()))[args.shard::args.nshards]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    todo = [r for r in rows if not (args.out_dir / f"{r['ptid']}.npy").is_file()]
    print(f"[{args.csv.stem} shard {args.shard}/{args.nshards}] {len(todo)}/{len(rows)} to do",
          flush=True)
    if not todo:
        return

    kw = {}
    if args.stride is not None:
        kw["stride"] = args.stride
    if args.taps is not None:
        kw["taps"] = tuple(sorted(args.taps))
    print(f"  backbone={args.ckpt}\n  stride={kw.get('stride','default')} "
          f"taps={kw.get('taps','default')}", flush=True)
    bb = load_backbone_for_eval(args.device, args.config, args.ckpt)
    masker = BrainMasker()
    t0, ok, fail = time.time(), 0, []
    for i, r in enumerate(todo, 1):
        dst = args.out_dir / f"{r['ptid']}.npy"
        try:
            vol, info = prepare_volume(r["nifti_path"], masker=masker, norm=args.norm)
            sup = superset_from_volume(bb, vol, args.device, **kw)
            if not np.isfinite(sup).all():
                raise ValueError("non-finite features")
            tmp = dst.with_suffix(".tmp.npy")
            np.save(tmp, sup.astype(np.float16))
            tmp.replace(dst)
            ok += 1
        except Exception as exc:                                  # noqa: BLE001
            fail.append((r["ptid"], f"{type(exc).__name__}: {exc}"))
        if i % 25 == 0 or i == len(todo):
            el = time.time() - t0
            print(f"  [{i}/{len(todo)}] ok={ok} fail={len(fail)} "
                  f"{el / i:.2f}s/case eta={(len(todo) - i) * el / i / 60:.0f}min", flush=True)
    if fail:
        print(f"FAILED {len(fail)}:", flush=True)
        for p, e in fail[:20]:
            print(f"   {p}: {e}", flush=True)


if __name__ == "__main__":
    main()

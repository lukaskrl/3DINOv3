"""Label-free 3D anatomical correspondence probe (paper Table VII + ablation dense column).

Measures, with NO task-specific training: take a landmark in a source volume, look up
its frozen patch feature, find the nearest-neighbour patch feature in a target volume,
and ask whether that match landed on the corresponding anatomy.

  PYTHONPATH=. ./env/bin/python -m dinov3.eval.medical.corr.run_corr \
      --run_dir /path/to/work_dir/alldata_ssl --checkpoint 59999 \
      --pairs brats_cross_sequence --n_pairs 5 --embed_stride 8

Two criteria are reported side by side, because they answer different questions:

  recall@T mm    fraction of landmarks whose match is within T mm of the reference
                 point. Meaningful ONLY for registered (identity) pairs, and only
                 for T above the geometric ceiling -- see features.ceiling_mm.
  label_recall   fraction whose match landed inside the SAME structure. Available
                 when both volumes have label maps (centroid pairs). This is the
                 right headline for cross-SUBJECT correspondence, where no exact
                 point-to-point ground truth exists.

`--scramble` re-runs with the target cloud's features randomly permuted against its
coordinates: a control that destroys the features while keeping the geometry, so the
recall it produces is the chance level for this exact pair set and tolerance. Any
reported recall must be read against it.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch

from dinov3.eval.medical.corr import features as FT
from dinov3.eval.medical.corr import pairs as PAIRS
from dinov3.eval.medical.probe.core import load_backbone

REPO_ROOT = os.environ.get("REPO_ROOT", str(Path(__file__).resolve().parents[4]))
TOLERANCES = (5.0, 10.0, 15.0, 20.0)


def load_iso(path, spacing, is_ct, spacing_override=None):
    """Load a volume, orient RAS, resample to isotropic `spacing`, normalize.
    Returns (vol (1,D,H,W) normalized, raw array for landmark sampling)."""
    from monai.transforms import (Compose, LoadImage, EnsureChannelFirst, Orientation,
                                 Spacing)
    if str(path).endswith(".npy"):
        arr = np.load(path).astype(np.float32)
        if spacing_override is None:
            raise SystemExit(f"{path} is .npy and carries no voxel size; pass an "
                             f"explicit spacing (see pairs.build_spade_ct_pet)")
        vol = torch.from_numpy(arr)[None]
    else:
        t = Compose([LoadImage(image_only=True), EnsureChannelFirst(),
                     Orientation(axcodes="RAS"),
                     Spacing(pixdim=(spacing,) * 3, mode="bilinear")])(str(path))
        vol = torch.as_tensor(np.asarray(t))
    raw = vol[0].numpy()
    norm = FT.normalize_ct_window(vol) if is_ct else FT.normalize_percentile(vol)
    return norm, raw


def load_label_iso(path, spacing):
    from monai.transforms import (Compose, LoadImage, EnsureChannelFirst, Orientation,
                                 Spacing)
    t = Compose([LoadImage(image_only=True), EnsureChannelFirst(),
                 Orientation(axcodes="RAS"),
                 Spacing(pixdim=(spacing,) * 3, mode="nearest")])(str(path))
    return np.asarray(torch.as_tensor(np.asarray(t))[0])


def label_at(label_arr, point_mm, spacing):
    """Label value at a physical point, or -1 outside the volume."""
    idx = tuple(int(round(float(c) / spacing)) for c in point_mm)
    if any(i < 0 or i >= s for i, s in zip(idx, label_arr.shape)):
        return -1
    return int(label_arr[idx])


def run_pair(backbone, p, args):
    """One pair -> list of per-landmark records."""
    is_ct_s = p.get("modality_src") == "ct"
    is_ct_t = p.get("modality_tgt") == "ct"
    ov = p.get("spacing_override")
    sp = args.spacing if ov is None else ov
    src, src_raw = load_iso(p["src"], sp, is_ct_s, ov)
    tgt, tgt_raw = load_iso(p["tgt"], sp, is_ct_t, ov)

    src_lab = tgt_lab = None
    if p["kind"] == "centroid":
        src_lab = load_label_iso(p["src_label"], sp)
        tgt_lab = load_label_iso(p["tgt_label"], sp)
        cs, ct_ = PAIRS.centroids_mm(src_lab, sp), PAIRS.centroids_mm(tgt_lab, sp)
        shared = sorted(set(cs) & set(ct_))
        marks = [(cs[c], ct_[c], c) for c in shared]
    else:
        pts = PAIRS.sample_foreground_mm(src_raw, sp, p.get("n_landmarks", 19),
                                        seed=args.seed)
        marks = [(q, q, -1) for q in pts]                 # identity: truth is the point
    if not marks:
        return []

    kw = dict(embed_stride=args.embed_stride, window=args.window,
              overlap=args.overlap, device=args.device, fg_min=args.fg_min)
    sf, sc = FT.token_cloud(backbone, src, sp, **kw)
    tf, tc = FT.token_cloud(backbone, tgt, sp, **kw)
    if sf.shape[0] == 0 or tf.shape[0] == 0:
        return []

    # a landmark becomes the token whose centre is nearest to it; `snap` is the
    # error that introduces, and it alone is already bounded below by ceiling_mm
    qi = [FT.nearest_token(sc, q) for q, _, _ in marks]
    snap = [float(np.linalg.norm(np.array(sc[i]) - np.array(marks[k][0])))
            for k, i in enumerate(qi)]
    qf = sf[qi]

    if args.scramble:                                     # chance-level control
        tf = tf[torch.randperm(tf.shape[0], generator=torch.Generator().manual_seed(args.seed))]
    matched, sim = FT.nn_match(qf, tf, tc)

    recs = []
    for k, (_, truth, cls) in enumerate(marks):
        err = float(np.linalg.norm(np.array(matched[k]) - np.array(truth)))
        rec = {"pair": p["name"], "kind": p["kind"], "cls": cls, "err_mm": err,
               "snap_mm": snap[k], "sim": float(sim[k]),
               "n_src_tokens": int(sf.shape[0]), "n_tgt_tokens": int(tf.shape[0])}
        if tgt_lab is not None:
            rec["label_hit"] = int(label_at(tgt_lab, matched[k], sp) == cls)
        recs.append(rec)
    return recs


def summarize(recs, embed_stride, spacing):
    if not recs:
        return {}
    err = np.array([r["err_mm"] for r in recs])
    out = {"n_landmarks": len(recs), "n_pairs": len({r["pair"] for r in recs}),
           "ceiling_mm": FT.ceiling_mm(embed_stride, spacing),
           "median_err_mm": float(np.median(err)),
           "mean_snap_mm": float(np.mean([r["snap_mm"] for r in recs])),
           "mean_sim": float(np.mean([r["sim"] for r in recs]))}
    for t in TOLERANCES:
        out[f"recall@{t:g}mm"] = float((err <= t).mean())
    hits = [r["label_hit"] for r in recs if "label_hit" in r]
    if hits:
        out["label_recall"] = float(np.mean(hits))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--config", default=None, help="defaults to <run_dir>/config.yaml")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--pairs", default="brats_cross_sequence",
                    help=f"one of {sorted(PAIRS.REGISTRY)}")
    ap.add_argument("--n_pairs", type=int, default=5)
    ap.add_argument("--n_landmarks", type=int, default=19)
    ap.add_argument("--spacing", type=float, default=1.0, help="isotropic mm")
    ap.add_argument("--embed_stride", type=int, default=8,
                    help="patch-embed conv stride; 16=stock. Sets the geometric "
                         "ceiling (= embed_stride*spacing/2 mm)")
    ap.add_argument("--window", type=int, default=96)
    ap.add_argument("--overlap", type=int, default=16)
    ap.add_argument("--fg_min", type=float, default=None,
                    help="drop tokens below this mean intensity (air)")
    ap.add_argument("--scramble", action="store_true",
                    help="permute target features vs coords -> chance-level control")
    ap.add_argument("--random_init", action="store_true",
                    help="discard SSL weights -> untrained-encoder control")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    cfg = args.config or str(run_dir / "config.yaml")
    ckpt = str(run_dir / "eval" / f"training_{args.checkpoint}" / "teacher_checkpoint.pth")
    out = Path(args.out or run_dir / "downstream" / "corr")
    out.mkdir(parents=True, exist_ok=True)

    backbone, _ = load_backbone(cfg, ckpt, args.device)
    if args.random_init:
        backbone.init_weights()
        print("RANDOM_INIT: SSL weights discarded (control)")

    kw = {"n_pairs": args.n_pairs, "seed": args.seed}
    if args.pairs != "amos_cross_subject":
        kw["n_landmarks"] = args.n_landmarks
    plist = PAIRS.get_pairs(args.pairs, **kw)
    print(f"pairs={args.pairs}  n={len(plist)}  embed_stride={args.embed_stride}  "
          f"spacing={args.spacing}mm  -> geometric ceiling "
          f"{FT.ceiling_mm(args.embed_stride, args.spacing):.1f}mm", flush=True)

    recs = []
    for i, p in enumerate(plist):
        r = run_pair(backbone, p, args)
        recs += r
        if r:
            e = np.median([x["err_mm"] for x in r])
            print(f"  [{i+1}/{len(plist)}] {p['name']}: {len(r)} landmarks, "
                  f"median err {e:.1f}mm, {r[0]['n_tgt_tokens']} tgt tokens", flush=True)
        else:
            print(f"  [{i+1}/{len(plist)}] {p['name']}: SKIPPED (no landmarks)", flush=True)

    s = summarize(recs, args.embed_stride, args.spacing)
    tag = f"{args.pairs}_s{args.embed_stride}_{args.spacing}mm" \
          + ("_scramble" if args.scramble else "") + ("_randinit" if args.random_init else "")
    with open(out / f"corr_{tag}.csv", "w", newline="") as f:
        if recs:
            w = csv.DictWriter(f, fieldnames=sorted({k for r in recs for k in r}))
            w.writeheader(); w.writerows(recs)
    (out / f"summary_{tag}.json").write_text(json.dumps(s, indent=2))
    print("\n=== SUMMARY ===")
    for k, v in s.items():
        print(f"  {k}: {v:.4g}" if isinstance(v, float) else f"  {k}: {v}")
    print(f"\nwrote {out}/corr_{tag}.csv")


if __name__ == "__main__":
    main()

"""
Dense (patch-level) probe trajectory for DINOv3-3D checkpoints.

For each checkpoint, over a FIXED labeled subset (same as probe_checkpoints.py:
n_max/seed), compute:
  1. mean-pooled patch-token features -> age/sex heads  (directly comparable to
     the CLS probe; tells us if PATCH semantics degrade like CLS did)
  2. label-free patch spatial-coherence metrics on the 4x12x12 token grid:
       - nbr_sim   : mean cosine sim between spatially-adjacent patches
       - glob_sim   : mean cosine sim between random patch pairs (same volume)
       - structure : nbr_sim - glob_sim  (local structure strength)
     The DINOv3 long-training degradation makes patch maps noisier -> `structure`
     shrinks. Gram anchoring is the fix that targets exactly this.

Backbone forward is re-run here (the CLS cache has no patch tokens); a compact
cache (mean-pooled feats + per-volume coherence) is stored per checkpoint.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools.probe_checkpoints import (
    build_cases, select_and_split, load_volume, load_backbone, probe_age, probe_sex,
)

# Dataset / repo roots are machine specific; override via the environment.
REPO_ROOT = os.environ.get("REPO_ROOT", str(Path(__file__).resolve().parents[1]))
DATA_ROOT = os.environ.get("DATA_ROOT", "./data")

GRID = (6, 6, 6)  # token grid for 96^3 input, patch 16 -> 216 tokens (matches training)


def coherence_stats(patch_tokens, grid, rng):
    """patch_tokens: (N, T, C) for one batch. Returns per-volume (nbr, glob)."""
    N, T, C = patch_tokens.shape
    D, H, W = grid
    assert D * H * W == T, f"grid {grid} != {T}"
    x = F.normalize(patch_tokens, dim=-1)  # (N,T,C)
    grid_x = x.reshape(N, D, H, W, C)
    nbr_vals, glob_vals = [], []
    # neighbor cosine sim along each axis
    sims = []
    for ax, sl_a, sl_b in [
        (1, slice(0, D - 1), slice(1, D)),
        (2, slice(0, H - 1), slice(1, H)),
        (3, slice(0, W - 1), slice(1, W)),
    ]:
        a = grid_x.index_select(ax, torch.arange(0, grid[ax - 1] - 1, device=x.device))
        b = grid_x.index_select(ax, torch.arange(1, grid[ax - 1], device=x.device))
        sims.append((a * b).sum(-1).reshape(N, -1))  # (N, npairs)
    nbr = torch.cat(sims, dim=1).mean(dim=1)  # (N,)
    # global: random patch pairs within each volume
    idx_i = torch.randint(0, T, (N, 512), device=x.device)
    idx_j = torch.randint(0, T, (N, 512), device=x.device)
    gi = torch.gather(x, 1, idx_i.unsqueeze(-1).expand(-1, -1, C))
    gj = torch.gather(x, 1, idx_j.unsqueeze(-1).expand(-1, -1, C))
    glob = (gi * gj).sum(-1).mean(dim=1)  # (N,)
    return nbr.cpu().numpy(), glob.cpu().numpy()


@torch.no_grad()
def extract_dense(model, samples, cfg, device, autocast_dtype):
    n = len(samples)
    pooled, nbr, glob = [], [], []
    g = torch.Generator(device=device)
    for i in range(0, n, cfg["bs"]):
        chunk = samples[i : i + cfg["bs"]]
        vols = torch.stack([load_volume(c["image"], cfg["size"], cfg["window"], cfg["mean"], cfg["std"], device) for c in chunk])
        with torch.autocast("cuda", dtype=autocast_dtype, enabled=autocast_dtype is not None):
            out = model.forward_features(vols)
        pt = out["x_norm_patchtokens"].float()  # (B,T,C)
        pooled.append(pt.mean(dim=1).cpu().numpy())
        nb, gl = coherence_stats(pt, GRID, g)
        nbr.append(nb); glob.append(gl)
        print(f"    dense {min(i + cfg['bs'], n)}/{n}", flush=True)
    return (np.concatenate(pooled), np.concatenate(nbr), np.concatenate(glob))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default=f"{REPO_ROOT}/work_dir/fomo300k")
    ap.add_argument("--checkpoints", default="12499,37499,74999,112499,149999,187499")
    ap.add_argument("--n_max", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--size", default="96,96,96")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    config_path = str(run_dir / "config.yaml")
    out = run_dir / "probe_results"
    os.makedirs(out, exist_ok=True)
    size = tuple(int(x) for x in args.size.split(","))
    device = "cuda:0"

    from dinov3.configs import DinoV3SetupArgs, setup_config
    rc = setup_config(DinoV3SetupArgs(config_file=config_path, pretrained_weights="",
                                      shard_unsharded_model=False, output_dir="", opts=[]), strict_cfg=False)
    cfg = {"size": size, "bs": args.bs,
           "window": tuple(getattr(rc.crops, "ct_window", (-1000.0, 400.0))),
           "mean": getattr(rc.crops, "ct_mean", None), "std": getattr(rc.crops, "ct_std", None)}

    cases = build_cases(f"{DATA_ROOT}/FOMO300K.json", f"{DATA_ROOT}/FOMO300K/participants.tsv")
    split = select_and_split(cases, args.n_max, args.seed, ["age", "sex"])
    print(f"samples: train={len(split['train'])} test={len(split['test'])}")
    y_age_tr = np.array([c["age"] for c in split["train"]], np.float32)
    y_age_te = np.array([c["age"] for c in split["test"]], np.float32)
    y_sex_tr = np.array([c["sex"] for c in split["train"]], np.int64)
    y_sex_te = np.array([c["sex"] for c in split["test"]], np.int64)

    iters = [int(x) for x in args.checkpoints.split(",")]
    rows = []
    for it in iters:
        ckpt = run_dir / "eval" / f"training_{it}" / "teacher_checkpoint.pth"
        if not ckpt.is_file():
            print(f"skip {it}: no checkpoint"); continue
        cache = out / f"dense_{it}_n{args.n_max}_s{args.seed}.npz"
        if cache.is_file():
            d = np.load(cache)
            tr, te, nbr, glob = d["tr"], d["te"], d["nbr"], d["glob"]
            print(f"=== {it} [cache] ===")
        else:
            print(f"=== {it} extracting dense ===")
            model, adt = load_backbone(config_path, str(ckpt), device)
            tr, nbr_tr, glob_tr = extract_dense(model, split["train"], cfg, device, adt)
            te, nbr_te, glob_te = extract_dense(model, split["test"], cfg, device, adt)
            nbr = np.concatenate([nbr_tr, nbr_te]); glob = np.concatenate([glob_tr, glob_te])
            np.savez(cache, tr=tr, te=te, nbr=nbr, glob=glob)
            del model; torch.cuda.empty_cache()
        row = {"iteration": it}
        row.update({f"patchpool_{k}": v for k, v in probe_age(tr, y_age_tr, te, y_age_te).items()})
        row.update({f"patchpool_{k}": v for k, v in probe_sex(tr, y_sex_tr, te, y_sex_te).items()})
        row["nbr_sim"] = float(nbr.mean())
        row["glob_sim"] = float(glob.mean())
        row["structure"] = float(nbr.mean() - glob.mean())
        rows.append(row)
        print("  ", {k: round(v, 4) for k, v in row.items() if k != "iteration"})

    import csv
    keys = ["iteration"] + [k for k in rows[0] if k != "iteration"]
    with open(out / "dense_trajectory.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(f"\nsaved {out/'dense_trajectory.csv'}")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()

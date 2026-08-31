"""Whole-volume frozen probe: how much of task 1 is winnable WITHOUT finding the lesion?

Motivation. On the 1 mm run the attention-pooled classification logit scores OOF
AUROC 0.928 while the segmentation-pooled score gets 0.817 -- on the SAME weights,
the same folds. And among positives, spearman(cls_logit, Dice) = -0.17 versus
+0.77 for the seg score. The classifier is not reading the lesion. We declined to
ship it on that basis, but the challenge metric is AUROC alone, so the honest
question is what the shortcut is actually worth.

This measures it in its purest form: freeze the backbone, pool the whole brain to
one vector per case, fit logistic regression. No lesion localization anywhere in
the pipeline, so whatever AUROC comes out is by construction not lesion-driven.

Three arms, and the comparison between them is the point:

  deep      pooled ViT tokens per modality
  ablated   the SAME features after the GT lesion is erased (filled with the
            per-modality brain median). If AUROC survives this, the signal
            provably does not come from the infarct.
  crude     hand-crafted global statistics only (brain volume, per-modality
            intensity moments, a FLAIR white-matter-hyperintensity proxy). If
            this alone scores high, the ViT features are just measuring
            atrophy and small-vessel disease burden.

Why the shortcut might legitimately transfer: chronic small-vessel disease,
atrophy and age are real epidemiological correlates of acute infarct in a stroke
workup population. A model reading those is not localizing anything, but it is
also not reading a scanner artefact -- the test cohort is drawn from the same
clinical population. That is a testable difference, not a moral one, and it is
why the ablated arm matters more than the raw number.

Selection discipline: C is chosen in an INNER split, never on the reported fold,
and the headline is the MEDIAN over repeated CV rather than the best cell, for
the reason the whole project keeps relearning -- one 21-case AUROC is noise
(bootstrap CI ~+-0.12).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from fomo26.task1_infarct.data import load_all

CONFIG = "work_dir/fomo300k/config.yaml"
CKPT = "work_dir/fomo300k/teacher_213799.pth"


@torch.no_grad()
def pooled_tokens(bb, vol, device, tap, stride, pools=(1, 3)):
    """(D,H,W) in [-1,1] -> concatenated multi-scale pooled tokens from block `tap`."""
    x = torch.as_tensor(np.ascontiguousarray(vol), dtype=torch.float32)[None, None].to(device)
    w, b = bb.patch_embed.proj.weight, bb.patch_embed.proj.bias
    ns = bb.n_storage_tokens
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        f = F.conv3d(x, w, b, stride=stride)
        B, C, D, H, W = f.shape
        tok = f.permute(0, 2, 3, 4, 1).reshape(B, D * H * W, C)
        seq = [(bb.cls_token + 0 * bb.mask_token).expand(B, -1, -1)]
        if ns > 0:
            seq.append(bb.storage_tokens.expand(B, -1, -1))
        xx = torch.cat(seq + [tok], dim=1)
        for i in range(tap + 1):
            rope = bb.rope_embed(D=D, H=H, W=W) if bb.rope_embed is not None else None
            xx = bb.blocks[i](xx, rope)
        p = bb.norm(xx)[:, ns + 1:, :].reshape(B, D, H, W, -1).permute(0, 4, 1, 2, 3).float()
        return torch.cat([F.adaptive_avg_pool3d(p, k).flatten(1) for k in pools],
                         dim=1)[0].double().cpu().numpy()


def resize(vol, size):
    t = torch.as_tensor(np.ascontiguousarray(vol), dtype=torch.float32)[None, None]
    return F.interpolate(t, size=size, mode="trilinear", align_corners=False)[0, 0].numpy()


def ablate_lesion(case, mods):
    """-> images with the GT lesion erased (per-modality brain median), or None."""
    if case.seg is None or case.seg.sum() == 0:
        return None
    img = case.images.copy()
    les = case.seg > 0
    for m in range(img.shape[0]):
        bg = np.median(img[m][case.mask & ~les]) if case.mask.any() else 0.0
        img[m][les] = bg
    return img


def crude_features(case):
    """Hand-crafted global statistics -- the 'is it just atrophy + WMH burden' control."""
    out = [float(case.mask.sum()) * float(np.prod(case.spacing)) / 1e3]   # brain volume (mL)
    for m in range(case.images.shape[0]):
        v = case.images[m][case.mask]
        out += [float(v.mean()), float(v.std())]
        out += [float(np.percentile(v, q)) for q in (50, 90, 99, 99.9)]
        # burden of bright voxels: WMH proxy on FLAIR, restricted-diffusion proxy on DWI
        for thr in (1.5, 2.0, 3.0):
            out.append(float((v > v.mean() + thr * v.std()).mean()))
    return np.array(out, dtype=np.float64)


def rowspace(X):
    """(n, d) -> (n, r) exact rotation into the data's own row space. Label-free.

    Why this is not an approximation. Write the SVD X = U S V^T. Any weight vector
    splits as w = V a + w_perp with X w = (X V) a and ||w||^2 = ||a||^2 + ||w_perp||^2,
    so an L2-penalised linear model's optimum always has w_perp = 0: fitting on
    Z = X V = U S yields the SAME fitted probabilities as fitting on X. With 21 cases
    and 90,720 features that turns a 467 ms fit into a sub-millisecond one -- the
    difference between a 3.4 hour sweep and a 30 second one.

    It uses no labels and no fold information, so computing it once on all 21 cases
    leaks nothing: it is a property of the feature matrix, not of the split. (Feature
    STANDARDISATION would leak, mildly, which is why it is not done here -- and the
    ViT features are LayerNorm outputs on a common scale, so it buys little anyway.)
    """
    U, S, _ = np.linalg.svd(np.asarray(X, dtype=np.float64), full_matrices=False)
    r = int((S > S.max() * 1e-10).sum())
    return U[:, :r] * S[:r]


def nested_auroc(X, y, seeds, folds=5, grid=(0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)):
    """Repeated CV; C picked on an INNER split of each training fold. -> list of AUROCs."""
    X = rowspace(X)
    aucs = []
    for s in seeds:
        oof = np.zeros(len(y), dtype=float)
        for tr, va in StratifiedKFold(folds, shuffle=True, random_state=s).split(X, y):
            best, bestC = -1, grid[len(grid) // 2]
            inner = StratifiedKFold(min(4, int(min(np.bincount(y[tr])))), shuffle=True,
                                    random_state=s + 1)
            for C in grid:
                sc = []
                for itr, iva in inner.split(X[tr], y[tr]):
                    if len(np.unique(y[tr][itr])) < 2 or len(np.unique(y[tr][iva])) < 2:
                        continue
                    mdl = LogisticRegression(C=C, max_iter=5000)
                    mdl.fit(X[tr][itr], y[tr][itr])
                    sc.append(roc_auc_score(y[tr][iva], mdl.predict_proba(X[tr][iva])[:, 1]))
                if sc and np.mean(sc) > best:
                    best, bestC = float(np.mean(sc)), C
            mdl = LogisticRegression(C=bestC, max_iter=5000)
            mdl.fit(X[tr], y[tr])
            oof[va] = mdl.predict_proba(X[va])[:, 1]
        aucs.append(roc_auc_score(y, oof))
    return aucs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--taps", type=int, nargs="+", default=[11, 15, 19, 23])
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--size", type=int, default=96, help="cube the brain is resized to")
    ap.add_argument("--modalities", nargs="+", default=["dwi", "adc", "flair"])
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="work_dir/fomo26_task1/probe_global.json")
    ap.add_argument("--cache", default="work_dir/fomo26_task1/probe_global_feats.npz",
                    help="feature cache. Extraction is ~15 min of GPU; the CV sweep that "
                         "follows is CPU-bound and is the part worth re-running, so the "
                         "features are memoized against the (taps, stride, size, modality) "
                         "key they were built with.")
    args = ap.parse_args()

    recs, cases = load_all(target_spacing=1.0)
    y = np.array([r["label"] for r in recs], dtype=int)
    mods = list(cases[0].modalities)
    sel = [mods.index(m) for m in args.modalities]
    print(f"{len(cases)} cases, {int(y.sum())} pos / {int((1 - y).sum())} neg; "
          f"modalities {args.modalities}", flush=True)

    key = f"t{'-'.join(map(str, args.taps))}_s{args.stride}_z{args.size}_" \
          f"{'-'.join(args.modalities)}"
    cache = Path(args.cache)
    cached = None
    if cache.is_file():
        z = np.load(cache, allow_pickle=False)
        if str(z.get("key", "")) == key or str(z["key"]) == key:
            cached = z
            print(f"reusing cached features from {cache}", flush=True)

    if cached is None:
        from fomo26.common.backbone import load_backbone
        bb, _ = load_backbone(CONFIG, CKPT, args.device)
        bb = bb.eval()

    size = (args.size,) * 3
    feats = {t: {"deep": [], "ablated": []} for t in args.taps}
    crude = []
    if cached is not None:
        crude = list(cached["crude"])
        for t in args.taps:
            for arm in ("deep", "ablated"):
                feats[t][arm] = list(cached[f"{arm}_{t}"])
    else:
        for i, c in enumerate(cases):
            abl = ablate_lesion(c, mods)
            vols = {"deep": c.images, "ablated": abl if abl is not None else c.images}
            crude.append(crude_features(c))
            for arm, img in vols.items():
                res = [resize(img[m], size) for m in sel]
                for t in args.taps:
                    feats[t][arm].append(np.concatenate(
                        [pooled_tokens(bb, v, args.device, t, args.stride) for v in res]))
            print(f"  [{i + 1}/{len(cases)}] {c.subject}", flush=True)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, key=np.array(key), crude=np.stack(crude),
                 **{f"{arm}_{t}": np.stack(feats[t][arm])
                    for t in args.taps for arm in ("deep", "ablated")})
        print(f"cached features -> {cache}", flush=True)

    seeds = list(range(args.repeats))
    results = {}
    print("", flush=True)
    Xc = np.stack(crude)
    a = nested_auroc(Xc, y, seeds)
    print("  crude done", flush=True)
    results["crude"] = {"median": float(np.median(a)), "iqr": [float(np.percentile(a, 25)),
                                                              float(np.percentile(a, 75))],
                        "dim": int(Xc.shape[1])}
    for t in args.taps:
        for arm in ("deep", "ablated"):
            X = np.stack(feats[t][arm])
            a = nested_auroc(X, y, seeds)
            print(f"  {arm}:L{t} done", flush=True)
            results[f"{arm}:L{t}"] = {"median": float(np.median(a)),
                                      "iqr": [float(np.percentile(a, 25)),
                                              float(np.percentile(a, 75))],
                                      "dim": int(X.shape[1])}

    print(f"\n{'arm':16}{'AUROC (median of %d CV repeats)' % args.repeats:>34}{'IQR':>22}")
    for k, v in results.items():
        print(f"{k:16}{v['median']:>34.3f}{'[%.3f, %.3f]' % tuple(v['iqr']):>22}")
    dm = np.median([results[f"deep:L{t}"]["median"] for t in args.taps])
    am = np.median([results[f"ablated:L{t}"]["median"] for t in args.taps])
    print(f"\ngrid median over taps:  deep {dm:.3f}   lesion-ablated {am:.3f}   "
          f"crude {results['crude']['median']:.3f}")
    print("ablated ~= deep  =>  the probe is NOT reading the infarct.")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"args": vars(args), "results": results}, indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()

"""A faithful local port of the organizers' linear probe (`fomo26/fomo-lp`).

This is the scoring function we are optimising against, so it is reproduced rather
than approximated. From `pipeline/lp_fomo.py` and the design document:

  * per CLASS: n_train=80, n_val=20, n_test=100, split stratified by AGE DECADE,
    seed 42, `_stratified_split` ported line for line;
  * `asparagus.LinearProbeModule`: one linear head per learning rate, 13 rates
    spanning 1e-5..0.1 (the design doc says 15), **20 epochs**, batch 64, SGD with
    cosine annealing, all heads trained simultaneously on the same frozen features;
  * the head is chosen on VALIDATION AUROC, then scored on test;
  * metrics are the organizers' own `fomo_challenge_metrics` (vendored).

asparagus itself is not public, so `make_head` is the one thing that had to be
inferred: a plain `nn.Linear` with DINOv2's linear-probe optimiser settings
(momentum 0.9, weight decay 0). `--momentum/--wd/--head-init` exist so that
assumption can be tested rather than trusted.

**240 training samples, ~80 SGD steps total.** That is the regime this whole task
lives in, and it is why feature conditioning is a first-class variable here.
"""
from __future__ import annotations

import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent / "vendor"))
from fomo_challenge_metrics import (compute_fairness_score,  # noqa: E402
                                    compute_max_disparity, compute_ovr_auroc,
                                    compute_ovr_f1)

def ovr_auroc(y_true, y_scores):
    """`compute_ovr_auroc` that also survives a 2-class proxy.

    The vendored metric hands the (N, C) score matrix to sklearn with
    `multi_class="ovr"`, which sklearn only accepts when `y_true` is multiclass;
    at C=2 it sees a binary target with a 2-column score array and raises. That
    is itself evidence for the C=3 reading of the leaderboard -- the organizers'
    own metric cannot score a binary task -- so this shim exists purely for the
    LOCAL proxies, never for anything that mimics the real evaluation. For C=2
    the macro OvR AUROC equals the plain binary AUROC on the positive column,
    so the value is the same quantity the vendored path would have produced.
    """
    if len(y_scores[0]) == 2:
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(y_true, [row[1] for row in y_scores]))
    return compute_ovr_auroc(y_true, y_scores)


DEFAULT_LRS = [1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3,
               1e-2, 2e-2, 5e-2, 0.1]
EPOCHS = 20
BATCH_SIZE = 64


def stratified_split(items, n_train, n_val, n_test, seed=42):
    """Ported verbatim from `fomo-lp/pipeline/lp_fomo.py::_stratified_split`."""
    rng = random.Random(seed)
    total = n_train + n_val + n_test
    strata = defaultdict(list)
    for r in items:
        try:
            stratum = min(int(float(r.get("feature1", "")) // 10) * 10, 90)
        except (TypeError, ValueError):
            stratum = -1
        strata[stratum].append(r)

    test_pool, trainval_pool = [], []
    for decade in sorted(strata):
        members = list(strata[decade])
        rng.shuffle(members)
        n_t = round(len(members) * n_test / total)
        test_pool.extend(members[:n_t])
        trainval_pool.extend(members[n_t:])
    rng.shuffle(test_pool)
    rng.shuffle(trainval_pool)

    delta = len(test_pool) - n_test
    if delta > 0:
        trainval_pool.extend(test_pool[n_test:])
        test_pool = test_pool[:n_test]
    elif delta < 0:
        test_pool.extend(trainval_pool[:-delta])
        trainval_pool = trainval_pool[-delta:]
    val = trainval_pool[:n_val]
    train = trainval_pool[n_val:]
    rng.shuffle(train)
    return train, val, test_pool


def _train_heads(Xtr, ytr, Xva, n_classes, lrs, epochs, batch_size, seed,
                 device, momentum, wd, head_init):
    """Train one linear head per learning rate; -> (val_scores, heads) per lr."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    D = Xtr.shape[1]
    heads = nn.ModuleList()
    for _ in lrs:
        h = nn.Linear(D, n_classes)
        if head_init == "trunc_normal":
            nn.init.trunc_normal_(h.weight, std=0.01)
            nn.init.zeros_(h.bias)
        heads.append(h)
    heads.to(device)

    Xtr_t = torch.as_tensor(Xtr, dtype=torch.float32, device=device)
    ytr_t = torch.as_tensor(ytr, dtype=torch.long, device=device)
    opts = [torch.optim.SGD(h.parameters(), lr=lr, momentum=momentum, weight_decay=wd)
            for h, lr in zip(heads, lrs)]
    n_steps = max(1, (len(ytr) + batch_size - 1) // batch_size) * epochs
    scheds = [torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=n_steps) for o in opts]
    lossf = nn.CrossEntropyLoss()

    for _ in range(epochs):
        perm = torch.randperm(len(ytr), generator=g).to(device)
        for i in range(0, len(ytr), batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = Xtr_t[idx], ytr_t[idx]
            for h, o, s in zip(heads, opts, scheds):
                o.zero_grad(set_to_none=True)
                lossf(h(xb), yb).backward()
                o.step()
                s.step()

    with torch.no_grad():
        Xva_t = torch.as_tensor(Xva, dtype=torch.float32, device=device)
        val_scores = [torch.softmax(h(Xva_t).float(), 1).cpu().numpy() for h in heads]
    return val_scores, heads


def run_probe(embeddings, labels, groups, feature1, n_classes,
              n_train=80, n_val=20, n_test=100, seed=42, lrs=DEFAULT_LRS,
              epochs=EPOCHS, batch_size=BATCH_SIZE, device="cpu",
              momentum=0.9, wd=0.0, head_init="trunc_normal", bins=None):
    """-> report dict with the four leaderboard numbers.

    `embeddings` maps ptid -> 1-D float array; `labels` ptid -> int; `groups`
    ptid -> categorical fairness value; `feature1` ptid -> continuous value (age).
    """
    by_class = defaultdict(list)
    for ptid in sorted(embeddings):
        by_class[labels[ptid]].append({"ptid": ptid, "feature1": feature1.get(ptid, "")})

    tr, va, te = [], [], []
    for c in sorted(by_class):
        a, b, d = stratified_split(by_class[c], n_train, n_val, n_test, seed)
        tr += [r["ptid"] for r in a]
        va += [r["ptid"] for r in b]
        te += [r["ptid"] for r in d]

    X = lambda ids: np.stack([embeddings[p] for p in ids]).astype(np.float32)
    y = lambda ids: np.array([labels[p] for p in ids], dtype=np.int64)

    val_scores, heads = _train_heads(X(tr), y(tr), X(va), n_classes, lrs, epochs,
                                     batch_size, seed, device, momentum, wd, head_init)
    yva = y(va).tolist()
    val_auroc = []
    for s in val_scores:
        try:
            val_auroc.append(ovr_auroc(yva, s.tolist()))
        except Exception:
            val_auroc.append(float("nan"))
    best = int(np.nanargmax(val_auroc))

    with torch.no_grad():
        Xte = torch.as_tensor(X(te), dtype=torch.float32, device=device)
        te_scores = torch.softmax(heads[best](Xte).float(), 1).cpu().numpy().tolist()
    yte = y(te).tolist()

    g_cat = [groups.get(p) for p in te]
    g_bin = [_bin(feature1.get(p), bins) for p in te]
    gbv = {"feature2": g_cat, "feature1_bin": g_bin}
    out = {
        "n_train": len(tr), "n_val": len(va), "n_test": len(te),
        "feature_dim": int(X(tr[:1]).shape[1]),
        "best_lr": lrs[best], "best_val_auroc": float(val_auroc[best]),
        "ovr_auroc": float(ovr_auroc(yte, te_scores)),
        "ovr_f1": float(compute_ovr_f1(yte, te_scores)),
    }
    for m, fn in (("ovr_auroc", ovr_auroc), ("ovr_f1", compute_ovr_f1)):
        fs = compute_fairness_score(yte, te_scores, gbv, fn)
        out[f"fair_{m}"] = float(fs["score"])
        for v, gs in gbv.items():
            out[f"disp_{m}_{v}"] = float(compute_max_disparity(yte, te_scores, gs, fn))
    return out


def _bin(value, bins):
    """`fomo-lp/pipeline/fairness_report.py::bin_continuous_feature`, verbatim."""
    if bins is None:
        return None
    try:
        a = float(value)
    except (TypeError, ValueError):
        return None
    if not (a > 0):
        return None
    for upper, label in bins:
        if a <= upper:
            return label
    return None

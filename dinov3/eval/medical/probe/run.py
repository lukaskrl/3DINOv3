"""Generic frozen-feature probe runner for downstream medical tasks.

Two-phase, checkpoint-sweepable:
  1) extract frozen backbone features once per checkpoint over a task's fixed
     case set (disk-cached);
  2) fit a cheap linear head (LogisticRegression / Ridge) on a leak-free,
     group-aware, class-stratified split and report metrics.

Usage:
  PYTHONPATH=. ./env/bin/python -m dinov3.eval.medical.probe.run \
      --run_dir work_dir/alldata_ssl --tasks acdc_disease,artillery_osteo,artillery_bmd \
      --checkpoints 59999
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score,
)
from scipy import stats

from dinov3.eval.medical.probe.core import cached_task_features, load_backbone
from dinov3.eval.medical.probe.tasks import get_task
import os

# Dataset / repo roots are machine specific; override via the environment.
REPO_ROOT = os.environ.get("REPO_ROOT", str(Path(__file__).resolve().parents[4]))


def cap_cases(cases, n_max, seed, kind):
    """Group-aware subsample to ~n_max cases (keeps whole subjects; roughly
    class-stratified for classification). n_max<=0 -> no cap."""
    if n_max <= 0 or len(cases) <= n_max:
        return cases
    g2idx = defaultdict(list)
    for i, c in enumerate(cases):
        g2idx[c["group"]].append(i)
    rng = np.random.default_rng(seed)
    if kind not in ("binary", "multiclass"):    # regression / seg -> plain shuffle
        order = list(g2idx)
        rng.shuffle(order)
    else:  # interleave groups by label so the cap stays class-balanced
        by_lab = defaultdict(list)
        for g, idx in g2idx.items():
            lab = Counter(cases[i]["label"] for i in idx).most_common(1)[0][0]
            by_lab[lab].append(g)
        for gs in by_lab.values():
            rng.shuffle(gs)
        order, labs = [], sorted(by_lab)
        while any(by_lab[l] for l in labs):
            for l in labs:
                if by_lab[l]:
                    order.append(by_lab[l].pop())
    picked, kept = [], 0
    for g in order:
        picked += g2idx[g]
        kept += len(g2idx[g])
        if kept >= n_max:
            break
    picked.sort()
    return [cases[i] for i in picked]


def group_split(cases, seed, kind, ratios=(0.7, 0.15, 0.15)):
    """Split by group so a subject never straddles splits.

    Classification: stratify groups by (majority) label so every split has all
    classes. Regression: plain group split.
    Returns index lists (into `cases`) for train/val/test.
    """
    g2idx = defaultdict(list)
    for i, c in enumerate(cases):
        g2idx[c["group"]].append(i)
    rng = np.random.default_rng(seed)

    if kind not in ("binary", "multiclass"):     # regression / seg -> no label stratification
        buckets = {"_all": list(g2idx)}
    else:
        g2label = {g: Counter(cases[i]["label"] for i in idx).most_common(1)[0][0]
                   for g, idx in g2idx.items()}
        buckets = defaultdict(list)
        for g, lab in g2label.items():
            buckets[lab].append(g)

    tr, va, te = [], [], []
    for _, groups in buckets.items():
        groups = list(groups)
        rng.shuffle(groups)
        n = len(groups)
        n_tr = max(1, int(round(ratios[0] * n)))
        n_va = int(round(ratios[1] * n))
        if n - n_tr - n_va < 1 and n >= 3:      # guarantee a non-empty test slice
            n_tr = max(1, n - n_va - 1)
        for g in groups[:n_tr]:
            tr += g2idx[g]
        for g in groups[n_tr:n_tr + n_va]:
            va += g2idx[g]
        for g in groups[n_tr + n_va:]:
            te += g2idx[g]
    return tr, va, te


def _fit_classification(Xtr, ytr, Xte, yte, n_classes):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced").fit(sc.transform(Xtr), ytr)
    Xte_s = sc.transform(Xte)
    pred = clf.predict(Xte_s)
    m = {
        "acc": float(accuracy_score(yte, pred)),
        "balanced_acc": float(balanced_accuracy_score(yte, pred)),
        "macro_f1": float(f1_score(yte, pred, average="macro")),
    }
    try:
        prob = clf.predict_proba(Xte_s)
        if n_classes == 2:
            m["auc"] = float(roc_auc_score(yte, prob[:, 1]))
        elif len(np.unique(yte)) == n_classes:
            m["macro_auc"] = float(roc_auc_score(yte, prob, multi_class="ovr", average="macro"))
    except Exception as e:
        m["auc_note"] = f"skipped ({e})"
    return m


def _fit_regression(Xtr, ytr, Xte, yte):
    sc = StandardScaler().fit(Xtr)
    reg = Ridge(alpha=10.0).fit(sc.transform(Xtr), ytr)
    pred = reg.predict(sc.transform(Xte))
    ss_res = float(np.sum((pred - yte) ** 2))
    ss_tot = float(np.sum((yte - yte.mean()) ** 2)) + 1e-12
    return {
        "mae": float(np.mean(np.abs(pred - yte))),
        "r2": float(1 - ss_res / ss_tot),
        "pearson": float(stats.pearsonr(pred, yte)[0]),
    }


def run_task(task, feats, cases, seed):
    """feats: (N, C) aligned with cases. Returns metric dict."""
    tr, va, te = group_split(cases, seed, task.kind)
    fit_idx = tr + va                      # linear probe: no early stopping -> fold val into fit
    y = np.array([c["label"] for c in cases])
    Xtr, ytr = feats[fit_idx], y[fit_idx]
    Xte, yte = feats[te], y[te]
    info = {"n_total": len(cases), "n_fit": len(fit_idx), "n_test": len(te),
            "test_label_dist": dict(Counter(int(v) if task.kind != "regression" else round(float(v), 2)
                                            for v in yte))}
    if task.kind == "regression":
        info.update(_fit_regression(Xtr, ytr.astype(float), Xte, yte.astype(float)))
    else:
        info.update(_fit_classification(Xtr, ytr.astype(int), Xte, yte.astype(int),
                                        n_classes=len(task.classes)))
    return info


def discover_checkpoints(run_dir, want):
    found = {}
    for d in sorted(Path(run_dir).glob("eval/training_*")):
        ck = d / "teacher_checkpoint.pth"
        if ck.is_file():
            found[int(d.name.split("_")[1])] = str(ck)
    if want:
        keep = {int(x) for x in want.split(",")}
        found = {k: v for k, v in found.items() if k in keep}
    return dict(sorted(found.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default=f"{REPO_ROOT}/work_dir/alldata_ssl")
    ap.add_argument("--config", default=None, help="defaults to <run_dir>/config.yaml")
    ap.add_argument("--tasks", default="acdc_disease,artillery_osteo,artillery_bmd")
    ap.add_argument("--checkpoints", default="", help="comma iters; default=all eval/training_*")
    ap.add_argument("--feature", default="cls", choices=["cls", "mean"])
    ap.add_argument("--n_max", type=int, default=0, help="group-aware cap on cases/task (0=all)")
    ap.add_argument("--size", default="96,96,96")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="defaults to <run_dir>/probe_downstream")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--wandb", action="store_true", help="log to Weights & Biases")
    ap.add_argument("--wandb_project", default="3Ddinov3-downstream")
    ap.add_argument("--wandb_entity", default=None)
    ap.add_argument("--wandb_name", default=None, help="default <run>/probe")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    config_path = args.config or str(run_dir / "config.yaml")
    out = Path(args.out or run_dir / "probe_downstream")
    out.mkdir(parents=True, exist_ok=True)
    size = tuple(int(x) for x in args.size.split(","))
    ckpts = discover_checkpoints(run_dir, args.checkpoints)
    if not ckpts:
        raise SystemExit(f"no teacher_checkpoint.pth under {run_dir}/eval/training_*")
    print(f"checkpoints: {list(ckpts)}\ntasks: {args.tasks}\nfeature: {args.feature}")

    task_specs = [get_task(t) for t in args.tasks.split(",")]
    built = {}
    for ts in task_specs:
        cases = cap_cases(ts.build(), args.n_max, args.seed, ts.kind)
        built[ts.name] = cases
        dist = Counter(c["label"] for c in cases) if ts.kind != "regression" else None
        print(f"  task {ts.name}: {len(cases)} cases"
              + (f"  class_dist={dict(dist)}" if dist else ""))

    wb = None
    if args.wandb:
        try:
            import wandb
            wb = wandb.init(
                project=args.wandb_project, entity=args.wandb_entity,
                name=args.wandb_name or f"{run_dir.name}/probe", job_type="probe",
                reinit=True, dir=str(out),
                config={"tasks": args.tasks, "feature": args.feature, "n_max": args.n_max,
                        "size": list(size), "seed": args.seed, "checkpoints": list(ckpts)})
        except Exception as e:
            print(f"wandb init failed ({e}); continuing without it")

    rows = []
    for it, ckpt in ckpts.items():
        # load the 340M backbone at most once per checkpoint, and only on a cache miss
        _bb = {}
        def provider(_it=it, _ckpt=ckpt):
            if "m" not in _bb:
                _bb["m"] = load_backbone(config_path, _ckpt, args.device)
            return _bb["m"]
        for ts in task_specs:
            cases = built[ts.name]
            feats = cached_task_features(cases, ts.name, it, ckpt, config_path,
                                         out, size, args.bs, args.device, args.feature,
                                         backbone_provider=provider)
            res = run_task(ts, feats, cases, args.seed)
            res.update({"iter": it, "task": ts.name, "kind": ts.kind, "feature": args.feature})
            rows.append(res)
            key = [f"{k}={res[k]}" for k in
                   ("acc", "balanced_acc", "macro_f1", "macro_auc", "auc", "mae", "r2", "pearson")
                   if k in res]
            print(f"\n>> [{ts.name} @ {it}] " + "  ".join(key)
                  + f"   (n_test={res['n_test']}, test_dist={res['test_label_dist']})")
            if wb is not None:
                # namespace by task -> per-task metric plots; step=iter gives a
                # trajectory when sweeping checkpoints
                metrics = ("acc", "balanced_acc", "macro_f1", "macro_auc", "auc",
                           "mae", "r2", "pearson")
                wb.log({f"{ts.name}/{k}": res[k] for k in metrics if k in res}, step=int(it))
        if "m" in _bb:                              # free the backbone before next checkpoint
            del _bb["m"]
            torch.cuda.empty_cache()

    csv_path = out / "downstream_probe.csv"
    fields = sorted({k for r in rows for k in r})
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    if wb is not None:
        wb.finish()
    print(f"\nwrote {csv_path}")


if __name__ == "__main__":
    main()

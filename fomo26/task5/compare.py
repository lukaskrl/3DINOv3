#!/usr/bin/env python
"""Put every Task 5 candidate on one table, scored the same way.

The columns are ordered by how much they should influence a decision, which is
the reverse of how tempting they are:

  as fitted     grouped-CV AUROC. Reported because it is what everyone reports,
                and ignored, because the acquisition channel alone reaches 0.665
                here and a network is very good at finding it.
  residualized  the same score after fold-wise projection of the acquisition
                covariates out of it. This is the "is it reading anatomy"
                column.
  shift.*       trained clean, tested degraded -- the closest thing we have to
                the Danish test set.

Deep runs come from `finetune.py` npz files; the anchor is refitted here so the
two never drift apart.

    ./env/bin/python -m fomo26.task5.compare
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from fomo26.task5.finetune import OUT, residualize_score


def anchor_row(A, y, g, C=0.3):
    from fomo26.task5.fit import morph_matrix, grouped_oof
    X, names, subs, y2, g2 = morph_matrix()
    s = grouped_oof(X, y, g, C=C)
    return s, {}


def main():
    from sklearn.metrics import roc_auc_score
    from fomo26.task5.residualize import acquisition_matrix
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--glob", default="*.npz")
    ap.add_argument("--presets", nargs="*", default=["clinical", "thick5", "vendor"])
    args = ap.parse_args()

    A, anames, y, g = acquisition_matrix()
    rows = []

    s, _ = anchor_row(A, y, g)
    rows.append(("anchor morph C=0.3", roc_auc_score(y, s),
                 roc_auc_score(y, residualize_score(s, A, y, g)), {}))

    for f in sorted(OUT.glob(args.glob)):
        if f.stem.startswith("smoke"):
            continue
        d = np.load(f, allow_pickle=True)
        oof = d["oof"].mean(0)[-1]                       # seeds averaged, last epoch
        sh = {}
        for pre in args.presets:
            k = f"shift_{pre}"
            if k in d.files:
                m = d[k].mean(0)
                try:
                    from fomo26.task5.shift_eval import shifted_features
                    _, _, As, _ = shifted_features(pre)
                    sh[pre] = (roc_auc_score(y, m),
                               roc_auc_score(y, residualize_score(m, As, y, g)))
                except Exception:
                    sh[pre] = (roc_auc_score(y, m), float("nan"))
        rows.append((f.stem, roc_auc_score(y, oof),
                     roc_auc_score(y, residualize_score(oof, A, y, g)), sh))

    presets = [p for p in args.presets if any(p in r[3] for r in rows)]
    head = f"{'candidate':26} {'fitted':>7} {'resid':>7}"
    for p in presets:
        head += f" {p[:9]:>9} {'(r)':>6}"
    print(head)
    print("-" * len(head))
    for name, a, r, sh in rows:
        line = f"{name:26} {a:7.3f} {r:7.3f}"
        for p in presets:
            if p in sh:
                line += f" {sh[p][0]:9.3f} {sh[p][1]:6.3f}"
            else:
                line += f" {'-':>9} {'-':>6}"
        print(line)
    print("\nselection reads the 'resid' and shift columns, never 'fitted'.")


if __name__ == "__main__":
    main()

"""Does the shipped embedding encode the SUBJECT or the SEQUENCE?

The container is handed ONE scan of undisclosed modality, and the hidden cohorts are
clinical, so the sequence mix is not controlled the way it is inside a single research
dataset. Both local proxies are blind to this: BrainLat and OASIS2 are each one
sequence, so a feature that mostly reports "this is a FLAIR" costs nothing there and
everything on the real test set.

The measurement uses the BrainLat subjects that have both a T1w and a FLAIR. If a
subject's FLAIR retrieves that subject's own T1 out of all the T1s, identity survives
a sequence change; if it does not, the embedding is a sequence detector.

Raw pooled features score 5/14 here (chance 1/14). Conditioning is what fixes it, and
`alpha` is the operative knob -- which is not visible on either proxy benchmark.
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np

from fomo26.task67_embedding import condition as C
from fomo26.task67_embedding.extract import derive
from fomo26.task67_embedding.finalists import A_FLAT, A_MID, A_SHARP, A_STD
from fomo26.task67_embedding.spec import TAPS
from fomo26.task67_embedding.sweep import W, load_superset, variant_matrix

ROOT = "/home/lukas/data/FOMO300K/PT010_BrainLat"
CACHE = W / "feat" / "modality_pairs"

CANDIDATES = [
    ("raw p3",              3, True, 19, None),
    ("p3 whiten512 a1.0",   3, True, 19, [A_SHARP]),
    ("p3 triple  [SHIPPED]", 3, True, 19, [A_SHARP, A_MID, A_FLAT]),
    ("p3 mid only",         3, True, 19, [A_MID]),
    ("p1 whiten256 a0.5 d4", 1, False, 11, [A_MID]),
    ("p1 t19 mid",          1, False, 19, [A_MID]),
    ("p1 sharp+mid+std",    1, False, 15, [A_SHARP, A_MID, A_STD]),
]


def find_pairs(limit=14):
    out = []
    for sub in sorted(glob.glob(f"{ROOT}/sub-*")):
        t1 = sorted(glob.glob(f"{sub}/ses-01/anat/*run-1_T1w.nii.gz"))
        fl = sorted(glob.glob(f"{sub}/ses-01/anat/*FLAIR.nii.gz"))
        if t1 and fl:
            out.append((Path(sub).name, t1[0], fl[0]))
    return out[:limit]


def extract(pairs, device):
    """Cache one superset per (subject, sequence) so the candidate sweep is offline."""
    from fomo26.task67_embedding.data import BrainMasker, prepare_volume
    from fomo26.task67_embedding.extract import load_backbone_for_eval, superset_from_volume
    CACHE.mkdir(parents=True, exist_ok=True)
    todo = [(s, tag, p) for s, t1, fl in pairs
            for tag, p in (("t1", t1), ("flair", fl))
            if not (CACHE / f"{s}__{tag}.npy").is_file()]
    if not todo:
        return
    bb, mk = load_backbone_for_eval(device), None
    from fomo26.task67_embedding.data import BrainMasker as _BM
    mk = _BM()
    for i, (s, tag, p) in enumerate(todo, 1):
        v, _ = prepare_volume(p, masker=mk)
        np.save(CACHE / f"{s}__{tag}.npy",
                superset_from_volume(bb, v, device).astype(np.float16))
        print(f"  [{i}/{len(todo)}] {s} {tag}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=14)
    a = ap.parse_args()

    pairs = find_pairs(a.limit)
    subs = [s for s, _, _ in pairs]
    print(f"{len(pairs)} BrainLat subjects with both T1w and FLAIR", flush=True)
    extract(pairs, a.device)

    sup = {f"{s}__{t}": np.load(CACHE / f"{s}__{t}.npy") for s in subs for t in ("t1", "flair")}
    sup_w = load_superset("whiten")

    cos = lambda x, y: float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))
    print(f"\n{'candidate':<22s} {'dim':>5s} {'same-sub':>9s} {'diff-sub':>9s} "
          f"{'margin':>7s} {'retrieval':>10s}")
    cache = {}
    for name, pool_out, use_cls, tap, arms in CANDIDATES:
        fkey = (tap, pool_out, use_cls)
        if fkey not in cache:
            ti = list(TAPS).index(tap)
            ids = sorted(sup)
            X = np.stack([derive(sup[i], ti, pool_out, use_cls, True, True) for i in ids])
            _, Xw = variant_matrix(sup_w, ti, pool_out, use_cls, True)
            cache[fkey] = (ids, X, Xw, C.pca(Xw))
        ids, X, Xw, basis = cache[fkey]

        if arms is None:
            M = X
        elif len(arms) == 1:
            M = C.apply(C.fit(Xw, basis=basis, unit_norm=True, **arms[0]), X)
        else:
            M = C.apply(C.fit_stack(Xw, arms, basis=basis), X)
        F = dict(zip(ids, M))

        same = [cos(F[f"{s}__t1"], F[f"{s}__flair"]) for s in subs]
        diff = [cos(F[f"{a_}__t1"], F[f"{b}__t1"])
                for i, a_ in enumerate(subs) for b in subs[i + 1:]]
        hits = sum(int(np.argmax([cos(F[f"{s}__flair"], F[f"{t}__t1"]) for t in subs]) == i)
                   for i, s in enumerate(subs))
        print(f"{name:<22s} {M.shape[1]:>5d} {np.mean(same):>+9.3f} {np.mean(diff):>+9.3f} "
              f"{np.mean(same) - np.mean(diff):>+7.3f} {hits:>7d}/{len(subs)}", flush=True)


if __name__ == "__main__":
    main()

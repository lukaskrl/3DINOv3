#!/usr/bin/env python
"""The two-member submission: augmented morphometry + augmented frozen probe.

Why this shape, after six fine-tuning configurations were measured and none of
them beat the anchor alone:

* **Frozen, not fine-tuned.** The depth sweep found unfreezing 0, 2, 4 or 8
  blocks indistinguishable (residualized 0.761 / 0.762 / 0.752 / 0.764), so the
  backbone gradient buys nothing to pay for. A frozen member also means the
  container carries one checkpoint and one sklearn model instead of six sets of
  fine-tuned transformer blocks (~2.7 GB), and it reuses the deep inference path
  `predict.py` already implements.
* **Augmented, like the anchor.** Fitting on rows drawn from the `finetune.AUG`
  distribution moved the anchor's worst simulated shift 0.731 -> 0.797 at no cost
  to the clean score. The same treatment is applied to the deep member so that
  neither is credited for robustness the other was denied.
* **Blended on percentile, not on probability.** The two members' outputs live on
  different scales, and the cross-validated gain was measured on *ranks*. A rank
  is undefined for a single test case, so each member's score is mapped through
  the empirical CDF of its own out-of-fold distribution, which reproduces the
  rank-average for one unseen subject. Those CDFs ship in the bundle.

    ./env/bin/python -m fomo26.task5.blend --draws 6 --save-bundle work_dir/...
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from fomo26.common.metrics import auroc_ci
from fomo26.task5.fit import CACHE, FEATS, load_cache


def augmented_deep_matrix(draws=6, seed=0, stride=None, tap=None, track="methods",
                          device="cuda:0", force=False):
    """Frozen-backbone features on `draws` augmented copies of every subject.

    The cortical ribbon is re-derived from each augmented volume rather than
    warped from the clean one: it is threshold-derived, so a bias field or a blur
    moves it, and the container will only ever see the volume it is given.
    """
    from fomo26.task5 import spec
    from fomo26.task5.extract import (cortex_mask, features_from_volume,
                                      load_backbone_for_eval)
    from fomo26.task5.finetune import AUG, augment
    stride = stride or spec.STRIDE
    tap = tap or spec.TAP
    out = FEATS / f"deep_aug{draws}_{track}_s{stride}_t{tap}.npz"
    if out.exists() and not force:
        d = np.load(out, allow_pickle=True)
        return d["X"], d["y"], d["g"]

    subs, vols, brains, y, g = load_cache(CACHE)
    cfg = spec.CONFIG_METHODS if track == "methods" else spec.CONFIG_OPEN
    ck = spec.CKPT_METHODS if track == "methods" else spec.CKPT_OPEN
    bb = load_backbone_for_eval(device, cfg, ck)
    rows, ys, gs = [], [], []
    for k in range(draws):
        for i, (v, b) in enumerate(zip(vols, brains)):
            rng = np.random.default_rng((seed, k, i))
            va, (ba,) = augment(v, (b,), rng, AUG)
            rows.append(features_from_volume(bb, va, cortex_mask(va, ba), device,
                                             stride=stride, tap=tap))
            ys.append(y[i])
            gs.append(g[i])
        print(f"  deep draw {k + 1}/{draws} done", flush=True)
    X = np.nan_to_num(np.array(rows, float))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=X, y=np.array(ys), g=np.array(gs))
    return X, np.array(ys), np.array(gs)


def percentile_of(oof, s):
    """Empirical CDF of `oof` evaluated at `s` -- the single-case stand-in for a rank."""
    o = np.sort(np.asarray(oof, float))
    return np.searchsorted(o, np.asarray(s, float), side="right") / max(1, len(o))


def blend_oof(oof_a, oof_d, w):
    """Rank-average the two members' out-of-fold scores."""
    from scipy.stats import rankdata
    return (1.0 - w) * rankdata(oof_a) + w * rankdata(oof_d)


def main():
    from sklearn.metrics import roc_auc_score
    from fomo26.task5.aug_anchor import augmented_matrix, aug_oof, select
    from fomo26.task5.fit import deep_matrix
    from fomo26.task5.finetune import residualize_score
    from fomo26.task5.residualize import acquisition_matrix
    from fomo26.task5.shift_eval import shifted_features

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--draws", type=int, default=6)
    ap.add_argument("--C-morph", type=float, default=0.3)
    ap.add_argument("--C-deep", type=float, default=0.01)
    ap.add_argument("--w", type=float, default=0.5)
    ap.add_argument("--track", default="methods", choices=["methods", "open"])
    # The open-track checkpoint is a ViT-B/8 with 12 blocks, so neither the
    # stride nor the tap the methods entry uses is even in range for it.
    ap.add_argument("--stride", type=int, default=None)
    ap.add_argument("--tap", type=int, default=None)
    ap.add_argument("--presets", nargs="*",
                    default=["thick3", "thick5", "vendor", "dejpeg", "defaced", "clinical"])
    ap.add_argument("--device", default="cuda:0")
    # The shipped methods bundle stores log-odds, not probabilities: `predict.py`
    # maps each member through the empirical CDF of this exact array, and a
    # saturated probability ties every case it saturates on. Measured clean at
    # C=1.0/20160 features, but the default follows the shipped convention rather
    # than relying on that holding for an unseen volume.
    ap.add_argument("--score-space", default="decision",
                    choices=["decision", "proba"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--save-bundle", default=None)
    args = ap.parse_args()

    A, anames, y, g = acquisition_matrix()
    Xc_all, names, Ac, _ = shifted_features("clean")
    Xa, ya, ga, want = augmented_matrix(args.draws, force=args.force)
    want = [str(w) for w in want]
    Xc = select(Xc_all, names, want)

    Xd, dnames, subs, yd, gd = deep_matrix(track=args.track, stride=args.stride,
                                           tap=args.tap)
    Xda, yda, gda = augmented_deep_matrix(args.draws, track=args.track,
                                          stride=args.stride, tap=args.tap,
                                          device=args.device, force=args.force)
    assert np.array_equal(y, yd), "deep/morph cache mismatch"
    print(f"\n{len(y)} subjects | morph {Xc.shape[1]} feats, deep {Xd.shape[1]} feats "
          f"| {args.draws} augmented draws\n")

    ss = args.score_space
    sa = aug_oof(Xc, Xa, ya, ga, Xc, y, g, C=args.C_morph, method=ss)
    sd = aug_oof(Xd, Xda, yda, gda, Xd, y, g, C=args.C_deep, method=ss)
    print(f"{'member':22} {'fitted':>7} {'resid':>7}")
    for nm, s in [("morph (augmented)", sa), ("deep (augmented)", sd)]:
        print(f"{nm:22} {roc_auc_score(y, s):7.3f} "
              f"{roc_auc_score(y, residualize_score(s, A, y, g)):7.3f}")

    print(f"\n{'w_deep':>7} {'fitted':>7} {'resid':>7}")
    for w in (0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0):
        b = blend_oof(sa, sd, w)
        print(f"{w:7.2f} {roc_auc_score(y, b):7.3f} "
              f"{roc_auc_score(y, residualize_score(b, A, y, g)):7.3f}")

    print(f"\ntrain clean / test shifted, w={args.w}:")
    print(f"{'condition':12} {'morph':>7} {'deep':>7} {'blend':>7}")
    worst, by_condition = {}, {}
    for pre in ["clean"] + list(args.presets):
        if pre == "clean":
            ma, md = sa, sd
        else:
            Xs_all, sn, _, _ = shifted_features(pre)
            ma = aug_oof(Xc, Xa, ya, ga, select(Xs_all, sn, want), y, g,
                         C=args.C_morph, method=ss)
            Xds, _, _ = _deep_shift(pre, args)
            md = aug_oof(Xd, Xda, yda, gda, Xds, y, g, C=args.C_deep, method=ss)
        vals = (roc_auc_score(y, ma), roc_auc_score(y, md),
                roc_auc_score(y, blend_oof(ma, md, args.w)))
        worst[pre] = vals
        by_condition[pre] = (ma, md)
        print(f"{pre:12} " + " ".join(f"{v:7.3f}" for v in vals))
    wv = np.array(list(worst.values())).min(0)
    print(f"{'WORST':12} " + " ".join(f"{v:7.3f}" for v in wv))

    # The blend weight is the lever on the robustness tail, not just on the clean
    # score -- under the worst preset the blend already beats BOTH members, so its
    # optimum there need not be the optimum on clean data. The methods entry was
    # picked on clean residualized CV at w=0.5 and then scored BELOW its own
    # simulated worst on the real leaderboard, which is the reason to sweep this
    # column rather than inherit the weight.
    print(f"\n{'w_deep':>7} {'clean':>7} {'worst':>7}   (over "
          f"{len(by_condition)} conditions)")
    for w in (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0):
        sc = [roc_auc_score(y, blend_oof(ma, md, w))
              for ma, md in by_condition.values()]
        print(f"{w:7.2f} {sc[0]:7.3f} {min(sc):7.3f}")

    if args.save_bundle:
        from fomo26.task5.fit import fit_member, save_bundle
        # Refit each member on every subject, clean + augmented rows, exactly the
        # objective its cross-validated score was measured under.
        mm = fit_member(np.vstack([Xc, Xa]), np.concatenate([y, ya]), args.C_morph)
        md = fit_member(np.vstack([Xd, Xda]), np.concatenate([y, yda]), args.C_deep)
        b = save_bundle(args.save_bundle, ["morph", "deep"], {"morph": mm, "deep": md},
                        want, {"morph": args.C_morph, "deep": args.C_deep},
                        track=args.track, stride=args.stride, tap=args.tap,
                        oof=blend_oof(sa, sd, args.w), score_space=ss,
                        oof_by_member={"morph": sa, "deep": sd}, blend_w=args.w)
        print(f"\nwrote bundle -> {args.save_bundle}  members={b['members']} "
              f"w={b['blend_w']} stride={b['stride']} tap={b['tap']}")


def _deep_shift(preset, args, seed=0):
    """Frozen features of every subject after `preset`, cached like the morph ones."""
    from fomo26.task5 import spec
    from fomo26.task5.extract import (cortex_mask, features_from_volume,
                                      load_backbone_for_eval)
    from fomo26.task5.shift import apply_preset, restandardize
    stride = args.stride or spec.STRIDE
    tap = args.tap or spec.TAP
    out = FEATS / f"deep_shift_{preset}_{args.track}_s{stride}_t{tap}.npz"
    if out.exists() and not args.force:
        d = np.load(out, allow_pickle=True)
        return d["X"], d["y"], d["g"]
    subs, vols, brains, y, g = load_cache(CACHE)
    cfg = spec.CONFIG_METHODS if args.track == "methods" else spec.CONFIG_OPEN
    ck = spec.CKPT_METHODS if args.track == "methods" else spec.CKPT_OPEN
    bb = load_backbone_for_eval(args.device, cfg, ck)
    rng = np.random.default_rng(seed)
    rows = []
    for v, b in zip(vols, brains):
        vd = restandardize(apply_preset(v.astype(np.float32), b, preset, rng=rng), b)
        rows.append(features_from_volume(bb, vd, cortex_mask(vd, b), args.device,
                                         stride=stride, tap=tap))
    X = np.nan_to_num(np.array(rows, float))
    np.savez_compressed(out, X=X, y=y, g=g)
    print(f"  deep shift '{preset}' computed", flush=True)
    return X, y, g


if __name__ == "__main__":
    main()

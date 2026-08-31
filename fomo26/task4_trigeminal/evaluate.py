"""Choose the decision rule for Task 4, on cached out-of-fold probability maps.

`train.py` reports argmax with no post-processing. That is the right thing for it
to report -- it is the rule with nothing tuned on it -- but it is not necessarily
the rule to ship, and Dice/NSD need the choice made explicitly rather than
inherited from a softmax.

What is swept, and why each candidate exists:

* **argmax vs. per-class threshold.** Argmax couples the two classes' errors
  exactly where nerve and vessel touch -- which, in a TN cohort, is the
  pathology and therefore most of the boundary. A per-class threshold lets each
  class be decided on its own evidence and lets both be present in a voxel's
  neighbourhood without competing.
* **threshold value.** A model trained with a Dice loss on a target occupying
  ~0.02% of the ROI is usually under-confident; the optimum typically sits well
  below 0.5. Task 2 measured the same thing.
* **minimum component size.** Removes speckle, which costs NSD more than Dice
  because every stray component contributes surface.
* **`--nerve_top2`.** The nerve is exactly two components (one per side) in 39/40
  released cases. Keeping the two highest-mass components is a strong,
  cheap anatomical prior. It is NOT applied to the vessel, which legitimately has
  2-7 components.

Everything is scored on the NATIVE grid with the organizers' own
`surface_distance`, because that is what the challenge computes. Nothing here is
allowed to see a case that was in its own training fold -- the maps are
out-of-fold by construction -- but note that the RULE is still chosen on all 40
cases, so its margin is optimistic in the usual selection-bias way. Prefer a rule
that wins broadly over the grid to one that wins in a single cell.

Usage:
    PYTHONPATH=. ./env/bin/python -m fomo26.task4_trigeminal.evaluate \\
        --run_dir work_dir/fomo26_task4/methods_unfreeze24
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from fomo26.task4_trigeminal import metrics as M
from fomo26.task4_trigeminal.data import CLASSES, N_CLASSES, RoiTf, find_cases, invert_roi


def load_oof(run_dir, subject):
    """-> (C, *native) probability map reassembled from the per-side ROI maps."""
    z = np.load(Path(run_dir) / "oof" / f"{subject}.npz", allow_pickle=False)
    tfs = [RoiTf.from_dict(d) for d in json.loads(str(z["tfs"]))]
    native = None
    for k, tf in enumerate(tfs):
        native = invert_roi(z[f"prob{k}"].astype(np.float32), tf, out=native)
    return native


def volume_floor_threshold(p, target_vox, lo=0.02):
    """Threshold admitting at least `target_vox` voxels of `p`, never above the base one.

    Out of domain the network does not mis-place this structure, it shrinks it: on 200
    real FOMO300K T2w the shipped argmax path emits a median 2.6 mm3 of nerve against a
    35.8 mm3 training prior, and 96% of cases fall under 50 mm3. Dice against a perfect
    subset is 2p/(g+p), so a 7%-volume mask caps at ~0.09 however well it is placed --
    which is, to two decimals, the 0.098 the container scored on the validation cohort.

    A floor is the conservative form of the fix: it only ever LOWERS the threshold, and
    only when the base rule came in under the prior, so it is a no-op wherever
    calibration already holds (i.e. everywhere in-domain). `lo` stops a collapsed map
    from being dredged for noise.
    """
    flat = np.asarray(p).reshape(-1)
    k = int(min(max(target_vox, 1), flat.size))
    idx = np.argpartition(flat, -k)[-k:]
    return float(max(flat[idx].min(), lo))


def _support_box(prob, margin=2):
    """Box outside which every foreground probability is exactly zero. -> slices or None.

    `invert_roi` pastes two ~96^3 windows into a native array that is 360x512x512 on the
    released cases, so 98% of the map is structural zero. Every rule sends those voxels
    to background and connected components cannot cross them, so restricting the work to
    the support is exact -- not an approximation -- and takes a 20-rule sweep from 13
    minutes a case to seconds.
    """
    fg = np.max(prob[1:], axis=0) > 0
    if not fg.any():
        return None
    out = []
    for ax in range(fg.ndim):
        idx = np.where(fg.any(axis=tuple(a for a in range(fg.ndim) if a != ax)))[0]
        out.append(slice(max(0, int(idx.min()) - margin),
                         min(fg.shape[ax], int(idx.max()) + 1 + margin)))
    return tuple(out)


def postprocess(prob, rule, spacing=None, box=None):
    """(C, *shape) probabilities -> {0, 1, 2} label map.

    `spacing` is required only by a rule carrying `vol_floor_mm3`, which is expressed in
    millimetres so that it means the same thing on any acquisition grid.

    `box` is a precomputed `_support_box`; pass it when sweeping many rules over one map
    so the support is located once rather than once per rule.
    """
    if box is None:
        box = _support_box(prob)
    if box is not None and any(sl.stop - sl.start < n
                               for sl, n in zip(box, prob.shape[1:])):
        full = np.zeros(prob.shape[1:], dtype=np.uint8)
        sub = postprocess(np.ascontiguousarray(prob[(slice(None),) + box]), rule,
                          spacing, box=tuple(slice(0, sl.stop - sl.start) for sl in box))
        full[box] = sub
        return full

    floors = rule.get("vol_floor_mm3") or {}
    if floors and spacing is not None:
        vox_mm3 = float(np.prod([float(v) for v in spacing]))
        rule = dict(rule)
        if rule["mode"] == "argmax":       # a floor needs per-class thresholds to act on
            rule["mode"] = "thresh"
            rule.setdefault("thr1", 0.5)
            rule.setdefault("thr2", 0.5)
        for c in range(1, N_CLASSES):
            mm3 = float(floors.get(c, floors.get(str(c), 0.0)))
            if mm3 <= 0:
                continue
            t = volume_floor_threshold(prob[c], mm3 / max(vox_mm3, 1e-9))
            rule[f"thr{c}"] = min(rule[f"thr{c}"], t)

    if rule["mode"] == "argmax":
        lab = np.argmax(prob, axis=0).astype(np.uint8)
        if rule.get("min_prob", 0) > 0:
            lab[np.max(prob[1:], axis=0) < rule["min_prob"]] = 0
    else:
        lab = np.zeros(prob.shape[1:], dtype=np.uint8)
        # Assign the more confident class where both clear their threshold, so the
        # two masks cannot overlap -- the output format is a single label map.
        hits = {c: prob[c] >= rule[f"thr{c}"] for c in range(1, N_CLASSES)}
        stack = np.stack([np.where(hits[c], prob[c], -1.0) for c in range(1, N_CLASSES)])
        best = np.argmax(stack, axis=0) + 1
        any_hit = np.any(np.stack(list(hits.values())), axis=0)
        lab[any_hit] = best[any_hit].astype(np.uint8)

    min_vox = rule.get("min_size", 0)
    for c in range(1, N_CLASSES):
        m = lab == c
        if not m.any():
            continue
        cc, n = ndimage.label(m)
        if n == 0:
            continue
        mass = ndimage.sum(prob[c], cc, range(1, n + 1))
        sizes = ndimage.sum(m, cc, range(1, n + 1))
        drop = set()
        if min_vox:
            drop |= {i + 1 for i in range(n) if sizes[i] < min_vox}
        if c == 1 and rule.get("nerve_top2") and n > 2:
            keep = set(np.argsort(mass)[::-1][:2] + 1)
            drop |= {i + 1 for i in range(n)} - keep
        if drop and len(drop) < n:                      # never delete every component
            lab[np.isin(cc, list(drop))] = 0
    return lab


def default_rule():
    return {"mode": "argmax", "min_prob": 0.0, "min_size": 0, "nerve_top2": False}


def candidate_rules(thresholds, min_sizes, floors=((0.0, 0.0),)):
    """The threshold/component grid, optionally crossed with a per-class volume floor.

    `floors` are (nerve, vessel) millimetre-cubed pairs. (0, 0) is "no floor" and must
    stay in the list: the floor is a domain-shift insurance policy, and the point of
    sweeping it here is to price the premium in-domain, where it should be free.
    """
    rules = []
    for fn, fv in floors:
        floor = {1: fn, 2: fv} if (fn or fv) else None
        for ms in min_sizes:
            for top2 in (False, True):
                rules.append({"mode": "argmax", "min_prob": 0.0, "min_size": ms,
                              "nerve_top2": top2, "vol_floor_mm3": floor})
                for t in thresholds:
                    rules.append({"mode": "thresh", "thr1": t, "thr2": t, "min_size": ms,
                                  "nerve_top2": top2, "vol_floor_mm3": floor})
    return rules


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--thresholds", type=float, nargs="+",
                    default=[0.1, 0.2, 0.3, 0.4, 0.5])
    ap.add_argument("--min_sizes", type=int, nargs="+", default=[0, 5, 20])
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--floors", type=float, nargs="+", default=[0.0],
                    help="nerve volume floors in mm3; the vessel floor is scaled by the "
                         "GT volume ratio (103.7/35.8) so one number moves both priors "
                         "together. 0 keeps the unfloored grid.")
    a = ap.parse_args()

    run_dir = Path(a.run_dir)
    recs = {r["subject"]: r for r in find_cases()}
    subjects = sorted(p.stem for p in (run_dir / "oof").glob("*.npz"))
    if not subjects:
        raise SystemExit(f"no out-of-fold maps in {run_dir}/oof")
    print(f"{len(subjects)} out-of-fold cases in {run_dir}\n", flush=True)

    ratio = 103.7 / 35.8                      # median GT vessel / nerve, 40 released cases
    floors = tuple((f, f * ratio) for f in a.floors)
    rules = candidate_rules(a.thresholds, a.min_sizes, floors)
    acc = {i: [] for i in range(len(rules))}
    import nibabel as nib
    for s in subjects:
        prob = load_oof(run_dir, s)
        ref = nib.load(recs[s]["t2"])
        gt = np.asanyarray(nib.load(recs[s]["seg"]).dataobj).astype(np.uint8)
        spacing = tuple(float(v) for v in ref.header.get_zooms()[:3])
        box = _support_box(prob)
        for i, rule in enumerate(rules):
            acc[i].append(M.score_case(postprocess(prob, rule, spacing, box),
                                       gt, spacing))
        print(f"  {s}", flush=True)

    rows = []
    for i, rule in enumerate(rules):
        summ = M.summarize(acc[i])
        rows.append({"rule": rule, **summ})
    rows.sort(key=lambda r: -r["task_score"])

    print(f"\n{'rule':46s} {'nerve D/N':>15s} {'vessel D/N':>15s} {'score':>7s}")
    for r in rows[:a.top]:
        rule = r["rule"]
        tag = (f"argmax min{rule['min_size']}" if rule["mode"] == "argmax"
               else f"thr{rule['thr1']:.2f} min{rule['min_size']}")
        tag += " top2" if rule["nerve_top2"] else ""
        fl = rule.get("vol_floor_mm3")
        tag += f" floor{fl[1]:.0f}/{fl[2]:.0f}" if fl else ""
        print(f"{tag:46s} {r['dice_1']:.3f}/{r['nsd_1']:.3f}   "
              f"{r['dice_2']:.3f}/{r['nsd_2']:.3f}   {r['task_score']:7.4f}")

    best = rows[0]
    with open(run_dir / "decision_rule.json", "w") as f:
        json.dump({"best": best, "all": rows}, f, indent=2)
    print(f"\nbest rule -> {best['rule']}")
    print(f"  {CLASSES[0]:7s} Dice {best['dice_1']:.3f}  NSD@1 {best['nsd_1']:.3f}")
    print(f"  {CLASSES[1]:7s} Dice {best['dice_2']:.3f}  NSD@1 {best['nsd_2']:.3f}")
    plain = [r for r in rows if r["rule"]["mode"] == "argmax"
             and not r["rule"].get("min_size") and not r["rule"].get("nerve_top2")
             and not r["rule"].get("vol_floor_mm3")]
    print(f"  task score {best['task_score']:.4f}   (argmax baseline "
          f"{plain[0]['task_score']:.4f})" if plain else
          f"  task score {best['task_score']:.4f}")
    print(f"\nwrote {run_dir}/decision_rule.json")


if __name__ == "__main__":
    main()

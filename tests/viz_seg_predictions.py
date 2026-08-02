# %% [markdown]
# Prediction QC for downstream segmentation checkpoints.
#
# Sibling of `tests/viz_gt_check.py`, but instead of only showing ground truth it
# LOADS A FINETUNED DECODER CHECKPOINT (`best.pt`), runs the exact `run_seg`
# inference stack (sliding-window + optional TTA) on the HELD-OUT TEST split, and
# for a few random test cases per task renders three orthogonal views as
# CT | GROUND TRUTH | PREDICTION, with the per-case per-class Dice in the title.
#
# Everything is shown in the network's working grid (resampled to the task pixdim,
# foreground-cropped, normalized to [-1,1]) so the CT, GT and prediction are pixel-
# aligned and the Dice printed is exactly what those pixels give. That number is the
# val-protocol Dice (no TTA by default) and lands within ~1-2 pts of the logged
# native+TTA best -- close enough to see WHICH classes/cases are dragging the mean.
#
# Run headless (writes PNGs):
#   PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 ./env/bin/python tests/viz_seg_predictions.py
# or cell-by-cell in Jupyter (`%run tests/viz_seg_predictions.py`). Config below.

# %%
import os
import sys
import random
from pathlib import Path

# Resolve the project root robustly so imports work regardless of cwd (CLI or a
# Jupyter kernel whose cwd is not the repo root) -- same shim as tests/inference.py.
try:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
except NameError:
    PROJECT_ROOT = Path.cwd().resolve()
    while not (PROJECT_ROOT / "dinov3").is_dir() and PROJECT_ROOT != PROJECT_ROOT.parent:
        PROJECT_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Run outputs live under REPO_ROOT (see the "Filesystem roots" section of the README);
# it defaults to the repository directory, same as everywhere else in the repo.
REPO_ROOT = Path(os.environ.get("REPO_ROOT", str(PROJECT_ROOT)))

# ---------------------------------------------------------------- config -----
RUN_DIR   = REPO_ROOT / "work_dir/alldata_ssl"      # SSL run (holds config.yaml + eval/training_*)
CKPT      = "59999"                                  # SSL checkpoint used to BUILD the backbone arch
DECODER   = "dense"                                  # must match how the finetune was launched
MODE      = "finetune"                               # finetune | frozen
SEG_TREE  = "seg_v2"                                 # subtree under downstream/ that holds best.pt
TASKS     = ["amos_seg", "kits23_seg"]               # any registered seg task(s)
# per-task override for the checkpoint path; default derives it from the tree above
BEST_PT   = {}                                       # e.g. {"amos_seg": "/abs/path/best.pt"}

N_SAMPLES = 3            # random TEST cases per task
SEED      = 0            # MUST match the finetune seed (run_seg default 0) to reuse its split
SPLIT     = "test"       # which split to sample from: test | val | train
DEVICE    = "cuda:0"
SW_BATCH  = 1            # sliding-window batch at inference (keep 1 -> tiny VRAM while GPUs train)
USE_TTA   = False        # flip-TTA over the task's safe axes (matches the FINAL eval; slower)
NATIVE    = False        # score/label on the native GT grid (matches logged Dice); viz stays on the net grid
MARGIN    = 0.5          # crop padding around the label bbox, as a fraction (min 24 px)
VIEWS     = ["axial", "coronal", "sagittal"]
SAVE_DIR  = os.environ.get("VIZ_SAVE",
                           str(RUN_DIR / "downstream" / SEG_TREE / MODE / "_viz"))

# after Orientationd RAS the array axes are (R, A, S): axis0=L<->R, axis1=A<->P,
# axis2=S<->I. axial varies S (axis2), coronal varies A (axis1), sagittal varies R (axis0).
_AXIS = {"axial": 2, "coronal": 1, "sagittal": 0}

# %%
import numpy as np
import torch
import matplotlib
if SAVE_DIR:                       # headless-safe when we're writing PNGs
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from monai.data import CacheDataset, DataLoader

from dinov3.eval.medical.probe.core import load_backbone
from dinov3.eval.medical.probe.run import group_split, cap_cases
from dinov3.eval.medical.seg.tasks_seg import get_seg_task
from dinov3.eval.medical.seg.data import build_transforms
from dinov3.eval.medical.seg.run_seg import build_model, _infer_probs, _to_native


# %%
def per_class_dice(pred, lab, n_classes):
    """{class_idx: dice or None} over the argmax prediction (None = class absent in GT,
    so it is not scored -- identical rule to run_seg.evaluate)."""
    out = {}
    for c in range(1, n_classes):
        g = lab == c
        gs = int(g.sum())
        if gs == 0:
            out[c] = None
            continue
        p = pred == c
        inter = int((p & g).sum())
        out[c] = 2 * inter / (int(p.sum()) + gs + 1e-8)
    return out


def _slice_index(lab, pred, ax):
    """Slice along `ax` where the GT label has the most foreground (fall back to the
    prediction, then the volume centre) -- so the structure is actually in view."""
    other = tuple(a for a in (0, 1, 2) if a != ax)
    for m in (lab > 0, pred > 0):
        counts = m.sum(axis=other)
        if counts.max() > 0:
            return int(np.argmax(counts))
    return lab.shape[ax] // 2


def _bbox2d(mask, margin=MARGIN, minpad=24):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    py = max(int((y1 - y0) * margin), minpad)
    px = max(int((x1 - x0) * margin), minpad)
    return max(y0 - py, 0), y1 + py + 1, max(x0 - px, 0), x1 + px + 1


def _panel(ax, ct, seg, aspect, cmap, norm, bb, title):
    """Draw a CT slice with an optional (masked) label overlay, cropped to bb."""
    if bb:
        y0, y1, x0, x1 = bb
        ct = ct[y0:y1, x0:x1]
        seg = None if seg is None else seg[y0:y1, x0:x1]
    vmin, vmax = np.percentile(ct, [1, 99]) if ct.size else (0, 1)
    ax.imshow(ct, cmap="gray", vmin=vmin, vmax=vmax, aspect=aspect, interpolation="nearest")
    if seg is not None:
        ax.imshow(np.ma.masked_where(seg == 0, seg), cmap=cmap, norm=norm, alpha=0.5,
                  aspect=aspect, interpolation="nearest")
    ax.set_title(title, fontsize=8)
    ax.axis("off")


def render_case(ct, gt, pred, zooms, n_classes, classes, dice, case_id, task, save_to):
    """3 planes (rows) x [CT | GT | Pred] (cols) for one case."""
    # stable per-class colours shared by the GT and Pred panels (class k -> same colour)
    base = plt.cm.nipy_spectral(np.linspace(0.05, 0.95, max(2, n_classes - 1)))
    cmap = ListedColormap(base)
    norm = BoundaryNorm(np.arange(0.5, n_classes + 0.5), cmap.N)

    fig, axes = plt.subplots(len(VIEWS), 3, figsize=(11, 3.7 * len(VIEWS)), squeeze=False)
    for r, plane in enumerate(VIEWS):
        ax = _AXIS[plane]
        other = [a for a in (0, 1, 2) if a != ax]
        idx = _slice_index(gt, pred, ax)
        ct2 = np.rot90(np.take(ct, idx, axis=ax).astype(np.float32))
        gt2 = np.rot90(np.take(gt, idx, axis=ax))
        pr2 = np.rot90(np.take(pred, idx, axis=ax))
        aspect = zooms[other[1]] / zooms[other[0]]        # after rot90: rows<-other[1], cols<-other[0]
        bb = _bbox2d((gt2 > 0) | (pr2 > 0))               # crop around GT + prediction union
        _panel(axes[r, 0], ct2, None, aspect, cmap, norm, bb, f"CT · {plane} · z{idx}")
        _panel(axes[r, 1], ct2, gt2, aspect, cmap, norm, bb, "ground truth" if r == 0 else "")
        _panel(axes[r, 2], ct2, pr2, aspect, cmap, norm, bb, "prediction" if r == 0 else "")

    scored = {classes[c]: v for c, v in dice.items() if v is not None}
    md = float(np.mean(list(scored.values()))) if scored else 0.0
    pc = "  ".join(f"{k}:{v:.2f}" for k, v in scored.items())
    fig.suptitle(f"{task} · {case_id}   mean_dice={md:.3f}\n{pc}", fontsize=10, y=1.0)
    fig.tight_layout()
    if save_to:
        os.makedirs(os.path.dirname(save_to), exist_ok=True)
        fig.savefig(save_to, bbox_inches="tight", dpi=95)
        plt.close(fig)
        print(f"    saved {save_to}")
    else:
        plt.show()
    return md, scored


# %%
def run_task(task, backbone, dtype, rng):
    ts = get_seg_task(task)
    best = Path(BEST_PT.get(task,
               RUN_DIR / "downstream" / SEG_TREE / MODE / task / "best.pt"))
    if not best.is_file():
        print(f"[{task}] no checkpoint at {best} -- skipping")
        return None
    print(f"\n[{task}] classes={ts.classes}\n         ckpt={best}")

    # rebuild the split exactly as run_seg did (same seed -> same held-out cases)
    cases = cap_cases(ts.build(), 0, SEED, kind="seg")
    tr, va, te = group_split(cases, SEED, kind="seg")
    pool = {"train": tr + va, "val": va, "test": te}[SPLIT]
    picks = rng.sample(pool, min(N_SAMPLES, len(pool)))
    sample_cases = [cases[i] for i in picks]
    print(f"         n={len(cases)} {SPLIT}={len(pool)} -> showing {len(sample_cases)} case(s)")

    # finetuned model: SSL arch, then overwrite with the finetuned weights (incl. backbone)
    model = build_model(DECODER, backbone, ts.n_classes, ts.roi, freeze=False, dtype=dtype).to(DEVICE)
    model.load_state_dict(torch.load(best, map_location=DEVICE)["model"])
    model.eval()

    # val-side (deterministic) transforms + a tiny cache over just the sampled cases
    tf = build_transforms(ts.pixdim, ts.roi, is_train=False, n_classes=ts.n_classes,
                          binarize=ts.binarize)
    loader = DataLoader(CacheDataset(sample_cases, tf, cache_rate=1.0, num_workers=4),
                        batch_size=1, shuffle=False, num_workers=2)
    tta_axes = ts.flip_axes if USE_TTA else ()

    means = []
    for i, batch in enumerate(loader):
        case_id = sample_cases[i]["group"]
        img = batch["image"]                                       # (1,1,D,H,W) on net grid
        probs = _infer_probs(model, img, ts.roi, SW_BATCH, DEVICE, overlap=0.5, tta_axes=tta_axes)
        pred = probs[0].argmax(0)                                  # (D,H,W) int, net grid
        if NATIVE:
            lab_t, pred_t = _to_native(pred, img, batch["label"])  # score on native GT grid
        else:
            lab_t, pred_t = batch["label"][0, 0].long(), pred
        dice = per_class_dice(pred_t, lab_t, ts.n_classes)

        # visualise on the net grid (CT/GT/pred pixel-aligned regardless of NATIVE)
        ct = img[0, 0].cpu().numpy()
        gt = batch["label"][0, 0].long().cpu().numpy()
        pr = pred.cpu().numpy()
        save_to = os.path.join(SAVE_DIR, task, f"{str(case_id)[:40]}.png") if SAVE_DIR else None
        md, scored = render_case(ct, gt, pr, ts.pixdim, ts.n_classes, ts.classes,
                                 dice, case_id, task, save_to)
        means.append(md)
        print(f"    {case_id[:32]:32s} mean_dice={md:.3f}  " +
              "  ".join(f"{k}:{v:.2f}" for k, v in scored.items()))

    del model
    torch.cuda.empty_cache()
    agg = float(np.mean(means)) if means else 0.0
    print(f"[{task}] mean over {len(means)} shown case(s) = {agg:.3f}"
          f"  (grid-space{', native' if NATIVE else ''}{', TTA' if USE_TTA else ''})")
    return agg


# %%
def main():
    rng = random.Random(SEED)
    print(f"backbone <- {RUN_DIR/'config.yaml'} @ training_{CKPT}")
    backbone, dtype = load_backbone(RUN_DIR / "config.yaml",
                                    RUN_DIR / "eval" / f"training_{CKPT}" / "teacher_checkpoint.pth",
                                    DEVICE)
    for task in TASKS:
        run_task(task, backbone, dtype, rng)
    if SAVE_DIR:
        print(f"\nDone -> PNGs under {SAVE_DIR}/<task>/")


if __name__ == "__main__":
    main()

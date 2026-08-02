# %% [markdown]
# Visual QC for the normalized original-GT segmentation datasets.
#
# Samples a few random cases from every dataset under
# `$DATA_ROOT/original_gt/_normalized/<ds>/manifest.csv`. For each case it shows
# THREE orthogonal views — axial, coronal, sagittal — each at the slice where the label
# is largest in that plane, cropped around the segmentation, with the mask overlaid on
# the CT. One dataset therefore renders as an (N_SAMPLES x 3) grid.
#
# Run in Jupyter (`%run tests/viz_gt_check.py`) or cell-by-cell. Re-run for new random
# cases; set SEED for reproducibility. Env VIZ_SAVE=<dir> writes PNGs (headless).

# %%
import os, glob, csv, random
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt

# Dataset / repo roots are machine specific; override via the environment.
DATA_ROOT = os.environ.get("DATA_ROOT", "./data")

NORM      = f"{DATA_ROOT}/original_gt/_normalized"
N_SAMPLES = 3            # cases per dataset (rows); each gets 3 view-columns
SEED      = None         # int for reproducible picks; None = fresh each run
MARGIN    = 0.5          # crop padding as fraction of label bbox (min 24 px)
ONLY      =  ["acdc"]       # e.g. ["verse", "ts"] to restrict; None = all discovered
VIEWS     = ["axial", "coronal", "sagittal"]
SAVE_DIR  = os.environ.get("VIZ_SAVE")   # if set, savefig here instead of plt.show()

# slice axis per plane (volumes are (X, Y, Z); axis 2 = axial/through-plane)
_AXIS = {"axial": 2, "coronal": 1, "sagittal": 0}


# %%
def make_view(vol, lab, plane, zooms):
    """Return (image2d, label2d, aspect, idx) for the requested plane at the slice where
    the label is largest, oriented with the superior/through-plane axis vertical and the
    aspect corrected for anisotropic spacing."""
    ax = _AXIS[plane]
    other = [a for a in (0, 1, 2) if a != ax]
    fg = lab > 0
    counts = fg.sum(axis=tuple(other))
    idx = int(np.argmax(counts)) if counts.max() > 0 else vol.shape[ax] // 2
    si = np.rot90(np.take(vol, idx, axis=ax).astype(np.float32))
    sl = np.rot90(np.take(lab, idx, axis=ax))
    # after rot90, rows <- other[1], cols <- other[0]
    aspect = zooms[other[1]] / zooms[other[0]]
    return si, sl, aspect, idx


def bbox2d(sl_mask, margin=MARGIN, minpad=24):
    ys, xs = np.where(sl_mask > 0)
    if len(xs) == 0:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    py = max(int((y1 - y0) * margin), minpad)
    px = max(int((x1 - x0) * margin), minpad)
    return (max(y0 - py, 0), y1 + py + 1, max(x0 - px, 0), x1 + px + 1)


def draw(ax, si, sl, aspect, vmax_label, title):
    if bb := bbox2d(sl):
        y0, y1, x0, x1 = bb; si = si[y0:y1, x0:x1]; sl = sl[y0:y1, x0:x1]
    vmin, vmax = np.percentile(si, [1, 99]) if si.size else (0, 1)
    ax.imshow(si, cmap="gray", vmin=vmin, vmax=vmax, aspect=aspect, interpolation="nearest")
    ax.imshow(np.ma.masked_where(sl == 0, sl), cmap="nipy_spectral", alpha=0.5,
              vmin=1, vmax=vmax_label, aspect=aspect, interpolation="nearest")
    ax.set_title(title, fontsize=8)
    ax.axis("off")


# %%
rng = random.Random(SEED)
manifests = sorted(glob.glob(f"{NORM}/*/manifest.csv"))
if ONLY:
    _only = {o.lower() for o in ONLY}
    manifests = [m for m in manifests if os.path.basename(os.path.dirname(m)).lower() in _only]
if not manifests:
    avail = sorted(os.path.basename(os.path.dirname(m)) for m in glob.glob(f"{NORM}/*/manifest.csv"))
    if ONLY:
        print(f"None of ONLY={ONLY} have a manifest yet (still normalizing?). Available now: {avail or '(none)'}")
    else:
        print(f"No manifests under {NORM} yet — is normalize_gt.py finished?")

for mf in manifests:
    ds = os.path.basename(os.path.dirname(mf))
    rows = [r for r in csv.DictReader(open(mf)) if int(r.get("fg_voxels", "0") or 0) > 0]
    if not rows:
        print(f"[{ds}] no non-empty labels to show"); continue
    picks = rng.sample(rows, min(N_SAMPLES, len(rows)))
    fig, axes = plt.subplots(len(picks), 3, figsize=(12, 4.1 * len(picks)), squeeze=False)
    for r, row in enumerate(picks):
        img = np.asanyarray(nib.load(row["image"]).dataobj)
        lab = np.asanyarray(nib.load(row["label"]).dataobj)
        zooms = nib.load(row["label"]).header.get_zooms()[:3]
        vmax_label = max(2, int(lab.max()))
        if img.shape[:3] != lab.shape[:3]:
            for c in range(3):
                axes[r, c].set_title(f"{row['id'][:14]} SHAPE MISMATCH", color="red", fontsize=8)
                axes[r, c].axis("off")
            continue
        c = row.get("content", ""); c = f" c={c}" if c else ""
        for col, plane in enumerate(VIEWS):
            try:
                si, sl, asp, idx = make_view(img, lab, plane, zooms)
                tag = f"{row['id'][:14]} · {plane} · {idx}" + (c if col == 0 else "")
                draw(axes[r, col], si, sl, asp, vmax_label, tag)
            except Exception as e:
                axes[r, col].set_title(f"ERR: {e}", color="red", fontsize=7); axes[r, col].axis("off")
    fig.suptitle(f"{ds}   ({len(rows)} non-empty cases)   —   axial · coronal · sagittal",
                 fontsize=12, y=1.0)
    fig.tight_layout()
    if SAVE_DIR:
        os.makedirs(SAVE_DIR, exist_ok=True)
        fig.savefig(f"{SAVE_DIR}/{ds}.png", bbox_inches="tight", dpi=90); plt.close(fig)
        print(f"[{ds}] saved {SAVE_DIR}/{ds}.png")
    else:
        plt.show()

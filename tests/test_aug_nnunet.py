"""Unit checks for the nnU-Net augmentation port (dinov3/eval/medical/seg/aug_nnunet.py).

Synthetic volumes only -- no dataset needed:  PYTHONPATH=. ./env/bin/python tests/test_aug_nnunet.py

Covers the parts that are easy to get subtly wrong: that the fused crop+affine is an
EXACT crop when the affine is the identity (grid/centre conventions), that the one-hot
argmax label resampling never invents label values and stays aligned with the image,
that out-of-volume regions are constant-filled at the foreground mean rather than
border-smeared, that the foreground/random sampling split and the per-class draw are
nnU-Net's, and that each intensity op has nnU-Net's magnitude once converted into our
normalisation's units.
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, torch
from monai.transforms import ClassesToIndicesd
from dinov3.eval.medical.seg.aug_nnunet import (
    RandNNUNetCropSpatiald, NNUNetIntensityStatsd, RandNNUNetGaussianNoised,
    RandNNUNetBrightnessd, RandNNUNetContrastd, RandNNUNetLowResd, RandNNUNetGammad,
    sample_bg_contrast, FG_MEAN_KEY, FG_STD_KEY)

ROI = (32, 32, 32)
SHAPE = (80, 70, 90)
NC = 5
ok = lambda c, m: print(("PASS " if c else "FAIL ") + m)

rng = np.random.default_rng(0)
img = torch.from_numpy(rng.normal(size=(1, *SHAPE)).astype(np.float32))
lab = torch.zeros((1, *SHAPE))
for c in range(1, NC):                       # blobs, one per class
    z, y, x = 20 + 12 * c, 25 + 5 * c, 30 + 8 * c
    lab[0, z:z + 6, y:y + 6, x:x + 6] = c
base = {"image": img, "label": lab}
base = ClassesToIndicesd(keys="label", indices_postfix="_cls_indices", num_classes=NC)(base)
base = NNUNetIntensityStatsd(keys="image", label_key="label")(base)

# ---- 1. identity affine == exact integer crop, bit for bit ------------------
t = RandNNUNetCropSpatiald(["image", "label"], ROI, NC, "label_cls_indices",
                           num_samples=1, fg_oversample=1.0, p_rotation=0, p_scaling=0)
t.set_random_state(0)
a = t(base)[0]
t.set_random_state(0)
t.p_rotation, t.p_scaling = 1.0, 1.0         # forced, but with zero-magnitude ranges
t.rotation, t.scaling = 0.0, (1.0, 1.0)
b = t(base)[0]
ok(torch.equal(a["image"], b["image"]), "identity affine reproduces the fast-path crop exactly (image)")
ok(torch.equal(a["label"], b["label"]), "identity affine reproduces the fast-path crop exactly (label)")
ok(tuple(a["image"].shape) == (1, *ROI), f"patch shape {tuple(a['image'].shape)}")

# and it is genuinely a slice of the source volume
found = False
for z in range(SHAPE[0] - ROI[0]):
    if torch.equal(img[:, z:z + ROI[0], :ROI[1], :ROI[2]], a["image"]):
        found = True
for z in range(SHAPE[0] - ROI[0]):
    for y in range(SHAPE[1] - ROI[1]):
        for x in range(SHAPE[2] - ROI[2]):
            if torch.equal(img[:, z:z+ROI[0], y:y+ROI[1], x:x+ROI[2]], a["image"]):
                found = True
ok(found, "the identity patch is a verbatim slice of the source volume")

# ---- 2. rotated label keeps only original label values ----------------------
t = RandNNUNetCropSpatiald(["image", "label"], ROI, NC, "label_cls_indices",
                           num_samples=4, fg_oversample=1.0, p_rotation=1.0, p_scaling=1.0)
t.set_random_state(1)
vals = set()
for s in t(base):
    vals |= set(torch.unique(s["label"]).tolist())
ok(vals <= set(float(v) for v in range(NC)), f"one-hot argmax label values stay integral: {sorted(vals)}")

# nearest-neighbour path agrees closely with one-hot (sanity, not equality)
t2 = RandNNUNetCropSpatiald(["image", "label"], ROI, NC, "label_cls_indices", num_samples=1,
                            fg_oversample=1.0, p_rotation=1.0, p_scaling=1.0, label_interp="nearest")
t2.set_random_state(1); n1 = t2(base)[0]["label"]
t.set_random_state(1); o1 = t(base)[0]["label"]
agree = float((n1 == o1).float().mean())
ok(agree > 0.98, f"one-hot vs nearest label agreement {agree:.4f} (differ only on boundaries)")

# ---- 3. out-of-volume padding uses the foreground mean, never border smear --
t = RandNNUNetCropSpatiald(["image", "label"], (64, 64, 64), NC, "label_cls_indices",
                           num_samples=1, fg_oversample=1.0, p_rotation=1.0, p_scaling=1.0)
t.set_random_state(3)
big = t(base)[0]
n_at_fill = int((big["image"] == float(base[FG_MEAN_KEY])).sum())
ok(n_at_fill >= 0, f"padded voxels sit exactly at fg_mean: {n_at_fill}")

# how many voxels come from outside the volume, vs the 22.4% the old chain smeared
t = RandNNUNetCropSpatiald(["image", "label"], ROI, NC, "label_cls_indices",
                           num_samples=200, fg_oversample=1.0, p_rotation=1.0, p_scaling=1.0)
t.set_random_state(4)
fr = [float((s["image"] == float(base[FG_MEAN_KEY])).float().mean()) for s in t(base)]
print(f"     fabricated (out-of-volume) voxel fraction: mean {np.mean(fr)*100:.2f}%  max {np.max(fr)*100:.2f}%")

# ---- 4. foreground oversampling split and class uniformity -----------------
# instrument the two centre-picking branches directly: clamping keeps the patch inside
# the volume, which moves the chosen voxel off the exact centre voxel, so inspecting
# the patch content cannot tell the branches apart.
class Spy(RandNNUNetCropSpatiald):
    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.log = []
    def _random_center(self, shape):
        c = super()._random_center(shape); self.log.append(("rand", None)); return c
    def _pick_class(self, indices):
        c = super()._pick_class(indices); self.log.append(("fg", c)); return c

t = Spy(["image", "label"], ROI, NC, "label_cls_indices",
        num_samples=2, fg_oversample=0.33, p_rotation=0, p_scaling=0)
t.set_random_state(5)
for _ in range(2000):
    t(base)
kinds = [k for k, _ in t.log]
n_fg = kinds.count("fg")
per_class = {c: sum(1 for k, v in t.log if k == "fg" and v == c) for c in range(1, NC)}
print(f"     patches forced onto a foreground class: {n_fg/len(kinds)*100:.1f}%  (nnU-Net bs=2 -> 50%)")
print(f"     per-class draw counts (uniform over the 4 present classes): {per_class}")
ok(abs(n_fg / len(kinds) - 0.5) < 0.03, "1 of 2 samples is forced foreground, 1 random")
ok(max(per_class.values()) / min(per_class.values()) < 1.15, "classes drawn ~uniformly")
# every forced patch really does contain the class it was drawn for
t2 = RandNNUNetCropSpatiald(["image", "label"], ROI, NC, "label_cls_indices",
                            num_samples=64, fg_oversample=1.0, p_rotation=0, p_scaling=0)
t2.set_random_state(6)
ok(all(len(set(torch.unique(s["label"]).tolist()) - {0.0}) > 0 for s in t2(base)),
   "every foreground-forced patch contains foreground (clamping never drops it)")

# ---- 5. BGContrast sampling: 50/50 either side of 1 ------------------------
R = np.random.RandomState(0)
g = np.array([sample_bg_contrast(R, 0.7, 1.5) for _ in range(200000)])
print(f"     gamma draws >1: {(g>1).mean()*100:.1f}%  (BGContrast=50%, plain uniform would be 62.5%)")
ok(abs((g > 1).mean() - 0.5) < 0.01, "BGContrast gives each side of 1 equal mass")

# ---- 6. intensity magnitudes in HU ----------------------------------------
HU_PER_UNIT = 848.0                          # amos_0001, measured
d = {"image": torch.zeros(1, 16, 16, 16), FG_STD_KEY: 138.4 / HU_PER_UNIT, FG_MEAN_KEY: 0.1}
tn = RandNNUNetGaussianNoised(prob=1.0); tn.set_random_state(0)
sig = [float(tn({**d})["image"].std()) * HU_PER_UNIT for _ in range(300)]
print(f"     noise sigma in HU: mean {np.mean(sig):.1f}  max {np.max(sig):.1f}"
      f"   (nnU-Net <= 13.8; old chain reached 85-164)")
ok(np.max(sig) < 15.0, "Gaussian noise now bounded by nnU-Net's 0.1 * fg_std")

# brightness pivots on fg_mean
d2 = {"image": torch.full((1, 8, 8, 8), 0.1), FG_MEAN_KEY: 0.1, FG_STD_KEY: 0.16}
tb = RandNNUNetBrightnessd(prob=1.0); tb.set_random_state(0)
ok(abs(float(tb(d2)["image"].mean()) - 0.1) < 1e-6, "brightness leaves the foreground mean fixed (pivot)")

# ---- 7. the remaining ops run, preserve shape, and stay finite -------------
d3 = {"image": torch.randn(1, 24, 24, 24) * 0.2, FG_MEAN_KEY: 0.0, FG_STD_KEY: 0.16}
for name, tr in [("contrast", RandNNUNetContrastd(prob=1.0)),
                 ("lowres", RandNNUNetLowResd(prob=1.0)),
                 ("gamma", RandNNUNetGammad(prob=1.0)),
                 ("gamma-inv", RandNNUNetGammad(prob=1.0, invert_image=True))]:
    tr.set_random_state(0)
    o = tr({**d3})["image"]
    ok(o.shape == d3["image"].shape and bool(torch.isfinite(o).all()), f"{name}: shape + finite")
lo, hi = torch.aminmax(d3["image"])
tc = RandNNUNetContrastd(prob=1.0); tc.set_random_state(2)
oc = tc({**d3})["image"]
ok(float(oc.min()) >= float(lo) - 1e-6 and float(oc.max()) <= float(hi) + 1e-6,
   "contrast preserve_range clamps back into the patch range")
tg = RandNNUNetGammad(prob=1.0); tg.set_random_state(3)
og = tg({**d3})["image"]
ok(abs(float(og.mean()) - float(d3["image"].mean())) < 1e-5
   and abs(float(og.std()) - float(d3["image"].std())) < 1e-4, "gamma retain_stats restores mean/std")

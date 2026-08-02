"""nnU-Net v2.8 training augmentation, ported to the MONAI dict pipeline.

Reference: `nnUNetTrainer.get_training_transforms` (nnunetv2 2.8.1) + the
`batchgeneratorsv2` transforms it composes, as configured for a 3d_fullres CT plan
(`do_dummy_2d_data_aug=False`, so full 3D rotation and mirroring over all axes).

Everything here mirrors nnU-Net's *semantics*, not its literal constants, because the
two pipelines normalise intensities differently and a verbatim copy of the numbers
would be wrong:

    nnU-Net  CTNormalization: clip to the dataset's [0.5, 99.5] foreground HU
             percentiles, then subtract the dataset foreground mean and divide by the
             dataset foreground std. One unit == one foreground std (138.4 HU on
             AMOS), and 0 == the mean foreground HU (50.7). Identical map for every
             case in the dataset.

    ours     ScaleIntensityRangePercentiles 0.05/99.95 -> [-1,1] per volume (locked:
             it is what pretraining saw). One unit == half the volume's own percentile
             span, which on AMOS measures 848-1638 HU depending on the case, and 0 ==
             the midpoint of that span, which lands at -104 to -539 HU (lung/fat), not
             at soft tissue.

So a magnitude that nnU-Net expresses in std units (Gaussian noise) must be rescaled
per volume, and an operation nnU-Net pivots on its zero (multiplicative brightness)
must be pivoted on the foreground mean instead. `NNUNetIntensityStatsd` measures both
numbers once per volume in the cached deterministic prefix and stashes them in the
dict; the random transforms below read them from there. Ops that are already
scale-free in nnU-Net (contrast, gamma, low-res simulation -- all defined relative to
the patch's own statistics or range) need no conversion and are ported literally.

Two more things nnU-Net does that a naive MONAI chain gets wrong, both handled by
`RandNNUNetCropSpatiald`:

  * It samples a patch *larger* than the network input, transforms it, and centre-crops
    afterwards, so rotation corners are filled with real neighbouring anatomy. Applying
    an affine to an already-cropped patch instead border-replicates them: measured
    22.4% of voxels on average (p90 36%, max 53%) for a 128^3 crop under +-30deg
    rotation. We go one better and sample the rotated grid straight out of the full
    volume in a single interpolation, which needs no inflated crop at all.
  * It resamples the LABEL by interpolating one-hot channels and taking the argmax
    (`mode_seg='bilinear'`, `bg_style_seg_sampling=False`), not by nearest neighbour.
    That matters for the thin structures (adrenals, oesophagus, duodenum) where the
    AMOS gap against nnU-Net is largest.

Effective per-patch probabilities are nnU-Net's `RandomTransform` p multiplied by the
transform's own `p_per_channel` (we are single-channel), which is why e.g. blur is 0.1
here and not the 0.2 that appears in `get_training_transforms`.
"""
from __future__ import annotations

import math
from typing import Hashable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from monai.config import KeysCollection
from monai.transforms import MapTransform, Randomizable, RandomizableTransform

# nnU-Net 3d_fullres, non-anisotropic branch of
# configure_rotation_dummyDA_mirroring_and_inital_patch_size
ROTATION_RAD = 30.0 / 180.0 * math.pi          # +-30 deg, independently per axis
SCALING_RANGE = (0.7, 1.4)                     # >1 == smaller objects (grid is scaled)
P_ROTATION = 0.2
P_SCALING = 0.2
# intensity ops: (effective probability, parameters)
P_NOISE, NOISE_SIGMA = 0.1, (0.0, 0.1)         # sigma in foreground-std units
P_BLUR, BLUR_SIGMA = 0.1, (0.5, 1.0)           # per-axis, independent
P_BRIGHTNESS, BRIGHTNESS_RANGE = 0.15, (0.75, 1.25)
P_CONTRAST, CONTRAST_RANGE = 0.15, (0.75, 1.25)
P_LOWRES, LOWRES_ZOOM = 0.125, (0.5, 1.0)
P_GAMMA_INVERTED, P_GAMMA, GAMMA_RANGE = 0.1, 0.3, (0.7, 1.5)
P_MIRROR_PER_AXIS = 0.5
FG_OVERSAMPLE = 0.33                           # nnUNetTrainer.oversample_foreground_percent

FG_MEAN_KEY = "fg_mean"
FG_STD_KEY = "fg_std"
STATS_KEYS = (FG_MEAN_KEY, FG_STD_KEY)


def sample_bg_contrast(R: np.random.RandomState, lo: float, hi: float) -> float:
    """`batchgeneratorsv2.transforms.intensity.contrast.BGContrast.sample_contrast`.

    NOT a plain uniform draw: it flips a coin and samples either below or above 1, so
    the two sides get equal mass even when the range is lopsided. For gamma (0.7, 1.5)
    a uniform draw would put 62% of the mass above 1; this puts 50%.
    """
    if R.random_sample() < 0.5 and lo < 1:
        return float(R.uniform(lo, 1))
    return float(R.uniform(max(lo, 1.0), hi))


def _affine_matrix(angles: Sequence[float], scales: Sequence[float]) -> np.ndarray:
    """`batchgeneratorsv2.transforms.spatial.spatial.create_affine_matrix_3d`: Rz@Ry@Rx@S,
    acting on centred voxel-offset column vectors."""
    ax, ay, az = angles
    rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]])
    ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
    rz = np.array([[math.cos(az), -math.sin(az), 0], [math.sin(az), math.cos(az), 0], [0, 0, 1]])
    return rz @ ry @ rx @ np.diag(scales)


class NNUNetIntensityStatsd(MapTransform):
    """Record the foreground mean/std of the NORMALISED image, per volume.

    These are the two numbers CTNormalization bakes into nnU-Net's intensity scale (see
    module docstring), measured in OUR units so the intensity augmentations can be
    expressed in nnU-Net's magnitudes. Foreground is `label > 0`, the same definition
    nnU-Net's fingerprint uses for `foreground_intensity_properties_per_channel`; nnU-Net
    aggregates over the dataset, we do it per volume, which additionally cancels the
    case-to-case scale drift our per-volume percentile normalisation introduces.

    Deterministic -> belongs in the cached prefix, so this runs once per volume.

    `affine=(a, b)` maps the stored voxel values to the values the network will finally
    see (`v = a*x + b`), so the stats can be measured on a volume that has NOT been
    normalised yet. That is what lets the pre-resampled tasks keep their cached volumes
    as int16 HU and normalise per patch instead of per volume (574 -> 215 MB per cached
    volume): a CT window is a pointwise affine map, so mean/std convert exactly.
    Default `(1, 0)` = the volume is already in network units.
    """

    def __init__(self, keys: KeysCollection = "image", label_key: str = "label",
                 affine: tuple[float, float] = (1.0, 0.0), allow_missing_keys: bool = False):
        super().__init__(keys, allow_missing_keys)
        self.label_key = label_key
        self.affine = affine

    def __call__(self, data: Mapping[Hashable, torch.Tensor]) -> dict:
        d = dict(data)
        img = torch.as_tensor(d[self.first_key(d)]).as_subclass(torch.Tensor).float()
        lab = torch.as_tensor(d[self.label_key]).as_subclass(torch.Tensor)
        mask = lab > 0
        vals = img[mask] if bool(mask.any()) else img
        a, b = self.affine
        std = float(vals.std()) * abs(a)
        d[FG_MEAN_KEY] = float(vals.mean()) * a + b
        # a constant foreground (or a single voxel) would switch every intensity aug off
        d[FG_STD_KEY] = std if std > 1e-6 else max(float(img.std()) * abs(a), 1e-6)
        return d


class RandNNUNetCropSpatiald(Randomizable, MapTransform):
    """Patch sampling + rotation + scaling in one interpolation, straight from the volume.

    Replaces `RandCropByLabelClassesd` + `RandAffined`, and is the union of what
    nnU-Net's dataloader (`nnUNetDataLoader.get_bbox`) and `SpatialTransform` do:

    sampling  `num_samples` patches per volume. The first
              `round(num_samples * (1 - fg_oversample))` get a uniformly random
              location; the rest are centred on a voxel of a foreground class drawn
              uniformly from the classes PRESENT in this volume. That is nnU-Net's
              `oversample_foreground_percent` split, applied per index exactly like
              `_oversample_last_XX_percent`. (The previous MONAI ratios put ~98% of
              patches on a foreground class.)

    geometry  rotation fires with p_rotation and then draws an independent angle per
              axis; scaling fires with p_scaling and uses ONE factor for all axes
              (`p_synchronize_scaling_across_axes=1`), i.e. an isotropic zoom rather
              than the per-axis aspect-ratio distortion MONAI's `scale_range` gives.
              The two are independent, so 36% of patches get some spatial transform.

    resampling image trilinear; label one-hot-interpolated + argmax; regions outside
              the volume filled with the foreground mean (image) and background
              (label), which is what nnU-Net's zero-padding plus
              `RemoveLabelTransform(-1, 0)` amount to. When neither rotation nor
              scaling fires this degrades to a plain integer-offset crop with no
              interpolation at all -- nnU-Net's `grid is None` fast path.

    `indices_key` holds the per-class flat voxel indices from `ClassesToIndicesd`
    (cached, deterministic); index 0 is background and is never used for centring.
    """

    def __init__(self, keys: KeysCollection, roi: Sequence[int], num_classes: int,
                 indices_key: str, num_samples: int = 2, fg_oversample: float = FG_OVERSAMPLE,
                 image_key: str = "image", label_key: str = "label",
                 p_rotation: float = P_ROTATION, rotation: float = ROTATION_RAD,
                 p_scaling: float = P_SCALING, scaling: Sequence[float] = SCALING_RANGE,
                 label_interp: str = "onehot", allow_missing_keys: bool = False):
        super().__init__(keys, allow_missing_keys)
        self.roi = tuple(int(r) for r in roi)
        self.num_classes = int(num_classes)
        self.indices_key = indices_key
        self.num_samples = int(num_samples)
        self.image_key, self.label_key = image_key, label_key
        self.p_rotation, self.rotation = float(p_rotation), float(rotation)
        self.p_scaling, self.scaling = float(p_scaling), tuple(scaling)
        if label_interp not in ("onehot", "nearest"):
            raise ValueError(f"label_interp must be 'onehot' or 'nearest', got {label_interp}")
        self.label_interp = label_interp
        # nnUNetDataLoader._oversample_last_XX_percent: the first n_random samples of a
        # batch are random, every later one is forced onto a foreground class.
        self.n_random = int(round(self.num_samples * (1.0 - float(fg_oversample))))

    # ---- sampling -------------------------------------------------------------
    def _random_center(self, shape) -> np.ndarray:
        return np.array([self.R.randint(0, max(s - r, 0) + 1) + r // 2
                         for s, r in zip(shape, self.roi)])

    def _pick_class(self, indices) -> int | None:
        """Uniform over the foreground classes PRESENT in this volume, as
        nnUNetDataLoader.get_bbox does over `eligible_classes_or_regions`. None if the
        volume has no foreground at all."""
        eligible = [c for c in range(1, self.num_classes)
                    if indices is not None and c < len(indices) and len(indices[c]) > 0]
        if not eligible:
            return None
        return int(eligible[self.R.randint(len(eligible))])

    def _fg_center(self, d, shape) -> np.ndarray:
        indices = d.get(self.indices_key)
        cls = self._pick_class(indices)
        if cls is None:                        # volume has no foreground at all
            return self._random_center(shape)
        flat = indices[cls]
        pick = int(np.asarray(flat[self.R.randint(len(flat))]).reshape(-1)[0])
        center = np.array(np.unravel_index(pick, tuple(shape)))
        # keep the patch inside the volume; shifts the chosen voxel off-centre by the
        # minimum needed instead of padding, which is what MONAI's correct_crop_centers
        # does (nnU-Net lets the box hang off the edge and pads).
        return np.array([int(np.clip(c, r // 2, max(s - r + r // 2, r // 2)))
                         for c, s, r in zip(center, shape, self.roi)])

    def randomize(self, data=None) -> None:  # parameters are drawn per sample instead
        pass

    def _draw(self):
        angles = [0.0, 0.0, 0.0]
        if self.R.random_sample() < self.p_rotation:
            angles = [float(self.R.uniform(-self.rotation, self.rotation)) for _ in range(3)]
        scales = [1.0, 1.0, 1.0]
        if self.R.random_sample() < self.p_scaling:
            scales = [float(self.R.uniform(*self.scaling))] * 3   # synchronised across axes
        active = any(a != 0.0 for a in angles) or any(s != 1.0 for s in scales)
        return (_affine_matrix(angles, scales) if active else None)

    # ---- resampling -----------------------------------------------------------
    def _source_box(self, affine, center, shape):
        """Smallest voxel box of the volume the transformed patch can read from."""
        half = [sum(abs(affine[dd, j]) * (self.roi[j] - 1) / 2 for j in range(3))
                for dd in range(3)]
        lo = [int(math.floor(c - h)) - 1 for c, h in zip(center, half)]
        hi = [int(math.ceil(c + h)) + 2 for c, h in zip(center, half)]
        return ([max(0, l) for l in lo], [min(int(s), h) for s, h in zip(shape, hi)])

    def _grid(self, affine, center, lo, sub_shape):
        """grid_sample grid for one patch, in the sub-volume's normalised coordinates."""
        # centred voxel offsets, matching _create_centered_identity_grid2
        lin = [torch.linspace(-(s - 1) / 2.0, (s - 1) / 2.0, s) for s in self.roi]
        g = torch.stack(torch.meshgrid(*lin, indexing="ij"), -1)
        g = g @ torch.as_tensor(affine.T, dtype=torch.float32)
        for dd in range(3):
            # -0.5 on even sizes so an identity affine lands exactly on voxel centres
            shift = center[dd] - lo[dd] - (0.5 if self.roi[dd] % 2 == 0 else 0.0)
            g[..., dd] = (2.0 * (g[..., dd] + shift) + 1.0) / sub_shape[dd] - 1.0
        return torch.flip(g, (-1,))            # grid_sample wants (x, y, z)

    @staticmethod
    def _oob(grid, sub_shape):
        size = grid.new_tensor(list(reversed(sub_shape)))
        return ((grid < -1 + 1 / size) | (grid > 1 - 1 / size)).any(-1)

    def _resample_image(self, img, grid, oob, fill):
        out = F.grid_sample(img[None].float(), grid[None], mode="bilinear",
                            padding_mode="zeros", align_corners=False)[0]
        return out.masked_fill_(oob.unsqueeze(0), fill)

    def _resample_label(self, lab, grid, oob):
        if self.label_interp == "nearest":
            out = F.grid_sample(lab[None].float(), grid[None], mode="nearest",
                                padding_mode="zeros", align_corners=False)[0]
            return out.masked_fill_(oob.unsqueeze(0), 0.0)
        # one-hot linear interpolation + argmax, as SpatialTransform does with
        # mode_seg='bilinear' and bg_style_seg_sampling=False. Tracked incrementally so
        # the (n_labels, *roi) stack is never materialised.
        out = torch.zeros((lab.shape[0], *self.roi), dtype=torch.float32)
        for c in range(lab.shape[0]):
            best = None
            for u in torch.unique(lab[c]):
                cur = F.grid_sample(((lab[c] == u).float())[None, None], grid[None],
                                    mode="bilinear", padding_mode="zeros",
                                    align_corners=False)[0, 0]
                if best is None:
                    best = cur
                    out[c] = float(u)
                else:
                    better = cur > best
                    torch.maximum(best, cur, out=best)
                    out[c][better] = float(u)
        return out.masked_fill_(oob.unsqueeze(0), 0.0)

    @staticmethod
    def _crop(t, lo, roi, fill):
        """Integer crop with constant padding -- the no-interpolation fast path."""
        out = t.new_full((t.shape[0], *roi), fill, dtype=torch.float32)
        src = [slice(max(0, l), min(int(s), l + r)) for l, s, r in zip(lo, t.shape[1:], roi)]
        dst = [slice(sl.start - l, sl.start - l + (sl.stop - sl.start))
               for sl, l in zip(src, lo)]
        out[(slice(None), *dst)] = t[(slice(None), *src)].float()
        return out

    def __call__(self, data) -> list[dict]:
        d = dict(data)
        img = torch.as_tensor(d[self.image_key]).as_subclass(torch.Tensor)
        lab = torch.as_tensor(d[self.label_key]).as_subclass(torch.Tensor)
        shape = tuple(int(s) for s in img.shape[1:])
        fill = float(d.get(FG_MEAN_KEY, 0.0))

        out = []
        for i in range(self.num_samples):
            sample = {k: v for k, v in d.items() if k not in (self.image_key, self.label_key)}
            center = (self._random_center(shape) if i < self.n_random
                      else self._fg_center(d, shape))
            affine = self._draw()
            if affine is None:
                lo = [int(c) - r // 2 for c, r in zip(center, self.roi)]
                sample[self.image_key] = self._crop(img, lo, self.roi, fill)
                sample[self.label_key] = self._crop(lab, lo, self.roi, 0.0)
            else:
                lo, hi = self._source_box(affine, center, shape)
                sub = (slice(None), *[slice(l, h) for l, h in zip(lo, hi)])
                sub_shape = tuple(h - l for l, h in zip(lo, hi))
                grid = self._grid(affine, center, lo, sub_shape)
                oob = self._oob(grid, sub_shape)
                sample[self.image_key] = self._resample_image(img[sub], grid, oob, fill)
                sample[self.label_key] = self._resample_label(lab[sub], grid, oob)
            out.append(sample)
        return out


class _RandIntensityd(RandomizableTransform, MapTransform):
    """Shared plumbing: one probability, image keys only, in-place on a float copy."""

    def __init__(self, keys: KeysCollection, prob: float, allow_missing_keys: bool = False):
        MapTransform.__init__(self, keys, allow_missing_keys)
        RandomizableTransform.__init__(self, prob)

    def _apply(self, img: torch.Tensor, d: dict) -> torch.Tensor:
        raise NotImplementedError

    def __call__(self, data):
        d = dict(data)
        self.randomize(None)
        if not self._do_transform:
            return d
        for key in self.key_iterator(d):
            img = torch.as_tensor(d[key]).as_subclass(torch.Tensor).float().clone()
            d[key] = self._apply(img, d)
        return d


class RandNNUNetGaussianNoised(_RandIntensityd):
    """`GaussianNoiseTransform(noise_variance=(0, 0.1))` -- despite the name the sampled
    value is used directly as sigma, in foreground-std units. Rescaled into our units
    per volume, which on AMOS turns the literal 0.1 (85-164 HU, i.e. several times the
    ~20 HU that separates liver from pancreas) into ~0.016 (13.8 HU)."""

    def __init__(self, keys: KeysCollection = "image", prob: float = P_NOISE,
                 sigma_range: Sequence[float] = NOISE_SIGMA, allow_missing_keys: bool = False):
        super().__init__(keys, prob, allow_missing_keys)
        self.sigma_range = tuple(sigma_range)

    def _apply(self, img, d):
        sigma = float(self.R.uniform(*self.sigma_range)) * float(d.get(FG_STD_KEY, 1.0))
        return img.add_(torch.randn(img.shape, dtype=img.dtype) * sigma)


class RandNNUNetBrightnessd(_RandIntensityd):
    """`MultiplicativeBrightnessTransform(BGContrast((0.75, 1.25)))`. nnU-Net multiplies
    about its zero, which CTNormalization puts at the mean foreground HU; ours sits in
    lung/fat, so we pivot on the measured foreground mean instead."""

    def __init__(self, keys: KeysCollection = "image", prob: float = P_BRIGHTNESS,
                 multiplier_range: Sequence[float] = BRIGHTNESS_RANGE,
                 allow_missing_keys: bool = False):
        super().__init__(keys, prob, allow_missing_keys)
        self.multiplier_range = tuple(multiplier_range)

    def _apply(self, img, d):
        m = sample_bg_contrast(self.R, *self.multiplier_range)
        pivot = float(d.get(FG_MEAN_KEY, 0.0))
        return img.sub_(pivot).mul_(m).add_(pivot)


class RandNNUNetContrastd(_RandIntensityd):
    """`ContrastTransform(BGContrast((0.75, 1.25)), preserve_range=True)`: scale about the
    patch's own mean, then clamp back into the patch's original range. Scale-free, so
    ported literally."""

    def __init__(self, keys: KeysCollection = "image", prob: float = P_CONTRAST,
                 contrast_range: Sequence[float] = CONTRAST_RANGE,
                 preserve_range: bool = True, allow_missing_keys: bool = False):
        super().__init__(keys, prob, allow_missing_keys)
        self.contrast_range = tuple(contrast_range)
        self.preserve_range = preserve_range

    def _apply(self, img, d):
        m = sample_bg_contrast(self.R, *self.contrast_range)
        mean = img.mean()
        lo, hi = torch.aminmax(img)
        img.sub_(mean).mul_(m).add_(mean)
        return img.clamp_(lo, hi) if self.preserve_range else img


class RandNNUNetLowResd(_RandIntensityd):
    """`SimulateLowResolutionTransform(scale=(0.5, 1), synchronize_axes=True)`: nearest
    downsample by one factor shared across axes, then trilinear back up. Teaches
    robustness to the resolution loss resampling causes -- the one nnU-Net augmentation
    with no analogue at all in the old chain."""

    def __init__(self, keys: KeysCollection = "image", prob: float = P_LOWRES,
                 zoom_range: Sequence[float] = LOWRES_ZOOM, allow_missing_keys: bool = False):
        super().__init__(keys, prob, allow_missing_keys)
        self.zoom_range = tuple(zoom_range)

    def _apply(self, img, d):
        orig = tuple(img.shape[1:])
        s = float(self.R.uniform(*self.zoom_range))
        small = [max(1, round(i * s)) for i in orig]
        down = F.interpolate(img[None], size=small, mode="nearest-exact")
        return F.interpolate(down, size=orig, mode="trilinear", align_corners=False)[0]


class RandNNUNetGammad(_RandIntensityd):
    """`GammaTransform(BGContrast((0.7, 1.5)), p_retain_stats=1)`, in both nnU-Net's
    variants: one on the inverted image (p=0.1) and one on the image itself (p=0.3).
    Gamma is applied on the patch min-max-normalised range and the patch mean/std are
    restored afterwards (`retain_stats`), which is what keeps it scale-free -- and what
    MONAI's `RandAdjustContrastd` leaves off by default."""

    def __init__(self, keys: KeysCollection = "image", prob: float = P_GAMMA,
                 gamma: Sequence[float] = GAMMA_RANGE, invert_image: bool = False,
                 retain_stats: bool = True, allow_missing_keys: bool = False):
        super().__init__(keys, prob, allow_missing_keys)
        self.gamma = tuple(gamma)
        self.invert_image = invert_image
        self.retain_stats = retain_stats

    def _apply(self, img, d):
        g = sample_bg_contrast(self.R, *self.gamma)
        if self.invert_image:
            img.mul_(-1.0)
        if self.retain_stats:
            mean, std = img.mean(), img.std()
        lo, hi = torch.aminmax(img)
        rng = hi - lo
        img.sub_(lo).div_(rng.clamp_min(1e-7)).pow_(g).mul_(rng).add_(lo)
        if self.retain_stats:
            img.sub_(img.mean()).mul_(std / img.std().clamp_min(1e-7)).add_(mean)
        if self.invert_image:
            img.mul_(-1.0)
        return img

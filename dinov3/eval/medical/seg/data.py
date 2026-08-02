"""MONAI data pipeline for downstream 3D segmentation.

INTENSITY NORMALIZATION -- two schemes, chosen per task by `SegTaskSpec.normalization`:

  "ct_window"   clamp-free affine map of a FIXED HU window into [0,1]:
                v = (HU - lo) / (hi - lo), default window (-1000, 400).
                This is what PRETRAINING actually did, contrary to what this docstring
                used to claim: the alldata_ssl config sets `use_3d_augmentation: True`,
                which routes to `DataAugmentationDINO3D` with `ct_window: [-1000, 400]`
                and `ct_mean/ct_std: None`; `ct_volume.py` hands it raw HU and
                `transforms_3d.ct_window_and_normalize` clamps to the window and scales
                to [0,1]. Two differences from pretraining, both deliberate: no clamp
                (bone/metal keep their information above 1.0 instead of saturating), and
                it is only used for CT. Note the window is within 1.5% of nnU-Net's own
                AMOS fingerprint window (-986, 379).

  "percentile"  per-volume ScaleIntensityRangePercentiles 0.05/99.95 -> [-1,1], clip.
                The historical default, kept for MRI (a HU window is meaningless there)
                and for every task whose published numbers were produced with it. Its
                drawback on CT is that the HU->value map becomes case-dependent: on AMOS
                one unit measured 848-1638 HU across cases, which also made the intensity
                augmentation magnitudes case-dependent.

A CT window is pointwise, so for pre-resampled tasks it is applied to the extracted
PATCH rather than the whole volume. That lets cached volumes stay int16 HU + uint8 label
(215 MB/volume at AMOS/0.685mm instead of 574 MB as float32).

The TRAINING augmentation is a port of nnU-Net v2.8's `get_training_transforms`
(see `aug_nnunet.py` for the op-by-op mapping and for why the magnitudes are
converted rather than copied). Validation is untouched: deterministic chain only.
"""
from __future__ import annotations

import numpy as np
from monai.data import CacheDataset, DataLoader
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd, Spacingd,
    ScaleIntensityRangePercentilesd, CropForegroundd, SpatialPadd,
    ClassesToIndicesd, RandFlipd, RandGaussianSmoothd, Lambdad, EnsureTyped,
    DeleteItemsd, MapTransform,
)

from dinov3.eval.medical.seg.aug_nnunet import (
    NNUNetIntensityStatsd, RandNNUNetCropSpatiald, RandNNUNetGaussianNoised,
    RandNNUNetBrightnessd, RandNNUNetContrastd, RandNNUNetLowResd, RandNNUNetGammad,
    STATS_KEYS, FG_OVERSAMPLE, P_BLUR, BLUR_SIGMA, P_GAMMA, P_GAMMA_INVERTED,
    P_MIRROR_PER_AXIS,
)


CT_WINDOW = (-1000.0, 400.0)          # pretraining's window (crops.ct_window)


class CTWindowd(MapTransform):
    """v = (HU - lo) / (hi - lo), NOT clamped. See the module docstring.

    Pointwise, so it may be applied per patch or per volume interchangeably.
    """

    def __init__(self, keys, window=CT_WINDOW, allow_missing_keys=False):
        super().__init__(keys, allow_missing_keys)
        self.lo, self.width = float(window[0]), float(window[1]) - float(window[0])

    def __call__(self, data):
        d = dict(data)
        for key in self.key_iterator(d):
            d[key] = (d[key].float() - self.lo) / self.width
        return d


def ct_window_affine(window=CT_WINDOW):
    """(a, b) such that v = a*HU + b, for NNUNetIntensityStatsd on un-normalised HU."""
    lo, hi = float(window[0]), float(window[1])
    return 1.0 / (hi - lo), -lo / (hi - lo)


def build_transforms(pixdim, roi, is_train, n_classes, binarize=False,
                     fg_oversample=FG_OVERSAMPLE, flip_axes=(1,), num_samples=2,
                     label_interp="onehot", normalization="percentile",
                     ct_window=CT_WINDOW, presampled=False):
    """Deterministic chain (cached) + nnU-Net's random pipeline.

    The random half is `aug_nnunet`, in nnU-Net's own order:

        crop+rotate+scale -> noise -> blur -> brightness -> contrast
        -> low-res simulation -> gamma(inverted) -> gamma -> mirror

    `RandNNUNetCropSpatiald` fuses patch sampling with the affine, so the rotation
    reads real neighbouring anatomy out of the full volume instead of border-
    replicating the corners of an already-cropped patch (which cost 22% of voxels),
    and it resamples the label by one-hot-argmax rather than nearest neighbour.
    Per-class voxel indices for foreground-centred sampling are precomputed by
    ClassesToIndicesd in the CACHED part for speed.

    `fg_oversample`: fraction of patches centred on a foreground class (the rest get a
    uniformly random location), matching nnU-Net's `oversample_foreground_percent`.
    The class is drawn uniformly over the classes present in the volume, so rare
    structures still get exposure. NOTE the old pipeline used MONAI crop `ratios` that
    put ~98% of patches on a foreground class; nnU-Net's 0.33 leaves two thirds of
    them at random locations.

    `flip_axes`: which spatial axes to random-flip (p=0.5 each, nnU-Net mirrors all 3).
    After Orientationd RAS, axis0 = L<->R and axis2 = S<->I; a flip flips the LABEL
    with the image, so the mirrored volume stays self-consistent -- nnU-Net mirrors
    L<->R on AMOS and scores 0.948/0.945 on the left/right kidneys. It does bite when
    the anatomy that disambiguates a pair is usually OUTSIDE the patch: on
    TotalSegmentator, L<->R flips collapsed femur_left 0.57 vs femur_right 0.05. So
    paired-but-locally-ambiguous tasks (TotalSegmentator) and level-ordered ones
    (vertebrae, ribs) keep a restricted set in the registry; abdominal-organ tasks use
    all three.

    `label_interp`: "onehot" (nnU-Net) or "nearest" (cheaper, the old behaviour).

    `presampled`: the data on disk is ALREADY at the target spacing, in RAS, and already
    body-cropped (written by tools/preresample_seg.py). Skips Spacingd and
    CropForegroundd, and -- with "ct_window" -- keeps the volume in its stored int16 HU
    until a patch has been cut, which is what keeps the RAM bounded at 0.685 mm.
    """
    nc = 2 if binarize else n_classes
    ct = normalization == "ct_window"
    # keep the stored dtype (int16 HU / uint8 label) when we can normalise per patch
    lazy_norm = ct and presampled and is_train
    base = [
        # dtype=None preserves the file's int16/uint8; otherwise MONAI casts to float32
        LoadImaged(keys=["image", "label"], image_only=True,
                   dtype=None if lazy_norm else np.float32),
        EnsureChannelFirstd(keys=["image", "label"]),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
    ]
    if not presampled:
        base.append(Spacingd(keys=["image", "label"], pixdim=pixdim,
                             mode=("bilinear", "nearest")))
    if binarize:
        base.append(Lambdad(keys="label", func=lambda x: (x > 0).float()))
    if ct:
        if not lazy_norm:                    # val path: whole volume, one pointwise pass
            base.append(CTWindowd(keys="image", window=ct_window))
    else:
        base.append(ScaleIntensityRangePercentilesd(
            keys="image", lower=0.05, upper=99.95, b_min=-1.0, b_max=1.0, clip=True))
    if not presampled:                       # pre-resampled data is body-cropped offline
        base.append(CropForegroundd(keys=["image", "label"], source_key="image"))
    base.append(SpatialPadd(keys=["image", "label"], spatial_size=roi))
    if is_train:
        base += [  # cached (deterministic)
            NNUNetIntensityStatsd(keys="image", label_key="label",
                                  affine=ct_window_affine(ct_window) if lazy_norm else (1.0, 0.0)),
            ClassesToIndicesd(keys="label", indices_postfix="_cls_indices", num_classes=nc,
                              max_samples_per_class=10000),  # nnU-Net's class_locations cap
        ]
        base += [
            # --- spatial: sampling + rotation + scaling, one interpolation ---
            RandNNUNetCropSpatiald(
                keys=["image", "label"], roi=roi, num_classes=nc,
                indices_key="label_cls_indices", num_samples=num_samples,
                fg_oversample=fg_oversample, label_interp=label_interp),
            # normalise the PATCH, not the volume: pointwise, so identical result, but it
            # lets the cached volume stay int16 HU (see module docstring)
            *([CTWindowd(keys="image", window=ct_window)] if lazy_norm else []),
            # --- intensity (image only), nnU-Net order and probabilities ---
            RandNNUNetGaussianNoised(keys="image"),
            RandGaussianSmoothd(keys="image", prob=P_BLUR, sigma_x=BLUR_SIGMA,
                                sigma_y=BLUR_SIGMA, sigma_z=BLUR_SIGMA),
            RandNNUNetBrightnessd(keys="image"),
            RandNNUNetContrastd(keys="image"),
            RandNNUNetLowResd(keys="image"),
            RandNNUNetGammad(keys="image", prob=P_GAMMA_INVERTED, invert_image=True),
            RandNNUNetGammad(keys="image", prob=P_GAMMA, invert_image=False),
            # --- mirroring last, as in get_training_transforms ---
            *[RandFlipd(keys=["image", "label"], prob=P_MIRROR_PER_AXIS, spatial_axis=ax)
              for ax in flip_axes],
            DeleteItemsd(keys=["label_cls_indices", *STATS_KEYS]),
        ]
    base += [EnsureTyped(keys=["image", "label"])]
    return Compose(base)


def make_loaders(train_cases, val_cases, pixdim, roi, batch_size, num_workers,
                 n_classes, cache_rate=1.0, binarize=False,
                 cache_num=None, val_cache_num=None, flip_axes=(1,),
                 fg_oversample=FG_OVERSAMPLE, num_samples=2, label_interp="onehot",
                 normalization="percentile", ct_window=CT_WINDOW, presampled=False):
    """cache_num / val_cache_num cap the number of volumes held in RAM (MONAI caches
    min(cache_num, cache_rate*len)). None -> cache everything (old behaviour). These
    caps keep RAM bounded for large / whole-body datasets (e.g. TotalSegmentator's
    1000+ full-body CTs at 1.5mm would otherwise OOM the box).

    `num_samples` patches are drawn per volume, so the GPU batch is
    batch_size * num_samples. nnU-Net's batch of 2 is 2 DIFFERENT volumes
    (batch_size=2, num_samples=1); the default here keeps the historical 1x2.
    """
    import sys
    tn = sys.maxsize if not cache_num else int(cache_num)
    vn = sys.maxsize if not val_cache_num else int(val_cache_num)
    common = dict(normalization=normalization, ct_window=ct_window, presampled=presampled)
    train_ds = CacheDataset(train_cases,
                            build_transforms(pixdim, roi, True, n_classes, binarize,
                                             flip_axes=flip_axes,
                                             fg_oversample=fg_oversample,
                                             num_samples=num_samples,
                                             label_interp=label_interp, **common),
                            cache_rate=cache_rate, cache_num=tn, num_workers=num_workers)
    val_ds = CacheDataset(val_cases,
                          build_transforms(pixdim, roi, False, n_classes, binarize, **common),
                          cache_rate=cache_rate, cache_num=vn, num_workers=num_workers)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False,
                            num_workers=num_workers, pin_memory=True)
    return train_loader, val_loader

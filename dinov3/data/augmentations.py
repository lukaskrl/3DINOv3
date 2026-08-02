# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import logging

import numpy as np
import torch
from torch import nn

from torchvision import transforms
from torchvision.transforms import v2
from torch.nn.functional import interpolate

from dinov3.data.transforms import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD, GaussianBlur, make_normalize_transform
from monai.transforms import (
    Crop,
    Randomizable,
    RandFlip,
    Compose,
    RandRotate90,
    OneOf,
    RandAdjustContrast,
    RandGaussianSharpen,
    RandGaussianSmooth,
    RandGaussianNoise,
    RandHistogramShift,
    RandGibbsNoise,
    CropForeground,
    ToTensor,
)
from monai.data.utils import get_random_patch, get_valid_patch_size
import math


logger = logging.getLogger("dinov3")


class DataAugmentationDINO(object):
    def __init__(
        self,
        global_crops_scale,
        local_crops_scale,
        local_crops_number,
        global_crops_size=224,
        local_crops_size=96,
        gram_teacher_crops_size=None,
        gram_teacher_no_distortions=False,
        teacher_no_color_jitter=False,
        local_crops_subset_of_global_crops=False,
        patch_size=16,
        share_color_jitter=False,
        horizontal_flips=True,
        mean=IMAGENET_DEFAULT_MEAN,
        std=IMAGENET_DEFAULT_STD,
    ):
        self.global_crops_scale = global_crops_scale
        self.local_crops_scale = local_crops_scale
        self.local_crops_number = local_crops_number
        self.global_crops_size = global_crops_size
        self.local_crops_size = local_crops_size
        self.gram_teacher_crops_size = gram_teacher_crops_size
        self.gram_teacher_no_distortions = gram_teacher_no_distortions
        self.teacher_no_color_jitter = teacher_no_color_jitter
        self.local_crops_subset_of_global_crops = local_crops_subset_of_global_crops
        self.patch_size = patch_size
        self.share_color_jitter = share_color_jitter
        self.mean = mean
        self.std = std

        logger.info("###################################")
        logger.info("Using data augmentation parameters:")
        logger.info(f"global_crops_scale: {global_crops_scale}")
        logger.info(f"local_crops_scale: {local_crops_scale}")
        logger.info(f"local_crops_number: {local_crops_number}")
        logger.info(f"global_crops_size: {global_crops_size}")
        logger.info(f"local_crops_size: {local_crops_size}")
        logger.info(f"gram_crops_size: {gram_teacher_crops_size}")
        logger.info(f"gram_teacher_no_distortions: {gram_teacher_no_distortions}")
        logger.info(f"teacher_no_color_jitter: {teacher_no_color_jitter}")
        logger.info(f"local_crops_subset_of_global_crops: {local_crops_subset_of_global_crops}")
        logger.info(f"patch_size if local_crops_subset_of_global_crops: {patch_size}")
        logger.info(f"share_color_jitter: {share_color_jitter}")
        logger.info(f"horizontal flips: {horizontal_flips}")
        logger.info("###################################")

        # Global crops and gram teacher crops can have different sizes. We first take a crop of the maximum size
        # and then resize it to the desired size for global and gram teacher crops.
        global_crop_max_size = max(global_crops_size, gram_teacher_crops_size if gram_teacher_crops_size else 0)

        # random resized crop and flip
        self.geometric_augmentation_global = v2.Compose(
            [
                v2.RandomResizedCrop(
                    global_crop_max_size,
                    scale=global_crops_scale,
                    interpolation=v2.InterpolationMode.BICUBIC,
                ),
                v2.RandomHorizontalFlip(p=0.5 if horizontal_flips else 0.0),
            ]
        )

        resize_global = nn.Identity()  # Resize transform applied to global crops after random crop
        self.resize_global_post_transf = (
            nn.Identity()
        )  # Resize transform applied to global crops after all other transforms
        self.resize_gram_teacher = None  # Resize transform applied to crops for gram teacher
        if gram_teacher_crops_size is not None:
            # All resize transforms will do nothing if the crop size is already the desired size.
            if gram_teacher_no_distortions:
                # When there a no distortions for the gram teacher crop, we can resize before the distortions.
                # This is the preferred order, because it keeps the image size for the augmentations consistent,
                # which matters e.g. for GaussianBlur.
                resize_global = v2.Resize(
                    global_crops_size,
                    interpolation=v2.InterpolationMode.BICUBIC,
                )
            else:
                # When there a no distortions for the gram teacher crop, we need to resize after the distortions,
                # because the distortions are shared between global and gram teacher crops.
                self.resize_global_post_transf = v2.Resize(
                    global_crops_size,
                    interpolation=v2.InterpolationMode.BICUBIC,
                )

            self.resize_gram_teacher = v2.Resize(
                gram_teacher_crops_size,
                interpolation=v2.InterpolationMode.BICUBIC,
            )

        self.geometric_augmentation_local = v2.Compose(
            [
                v2.RandomResizedCrop(
                    local_crops_size,
                    scale=local_crops_scale,
                    interpolation=v2.InterpolationMode.BICUBIC,
                ),
                v2.RandomHorizontalFlip(p=0.5 if horizontal_flips else 0.0),
            ]
        )

        # color distortions / blurring
        color_jittering = v2.Compose(
            [
                v2.RandomApply(
                    [v2.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1)],
                    p=0.8,
                ),
                v2.RandomGrayscale(p=0.2),
            ]
        )

        global_transfo1_extra = GaussianBlur(p=1.0)

        global_transfo2_extra = v2.Compose(
            [
                GaussianBlur(p=0.1),
                v2.RandomSolarize(threshold=128, p=0.2),
            ]
        )

        local_transfo_extra = GaussianBlur(p=0.5)

        # normalization
        self.normalize = v2.Compose(
            [
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                make_normalize_transform(mean=mean, std=std),
            ]
        )

        if self.share_color_jitter:
            self.color_jittering = color_jittering
            self.global_transfo1 = v2.Compose([resize_global, global_transfo1_extra, self.normalize])
            self.global_transfo2 = v2.Compose([resize_global, global_transfo2_extra, self.normalize])
            self.local_transfo = v2.Compose([local_transfo_extra, self.normalize])
        else:
            self.global_transfo1 = v2.Compose(
                [resize_global, color_jittering, global_transfo1_extra, self.normalize]
            )
            self.global_transfo2 = v2.Compose(
                [resize_global, color_jittering, global_transfo2_extra, self.normalize]
            )
            self.local_transfo = v2.Compose([color_jittering, local_transfo_extra, self.normalize])

    def __call__(self, image):
        output = {}
        output["weak_flag"] = True  # some residual from mugs

        if self.share_color_jitter:
            image = self.color_jittering(image)

        # global crops:
        im1_base = self.geometric_augmentation_global(image)
        global_crop_1_transf = self.global_transfo1(im1_base)
        global_crop_1 = self.resize_global_post_transf(global_crop_1_transf)

        im2_base = self.geometric_augmentation_global(image)
        global_crop_2_transf = self.global_transfo2(im2_base)
        global_crop_2 = self.resize_global_post_transf(global_crop_2_transf)

        output["global_crops"] = [global_crop_1, global_crop_2]

        # global crops for teacher:
        if self.teacher_no_color_jitter:
            output["global_crops_teacher"] = [
                self.normalize(im1_base),
                self.normalize(im2_base),
            ]
        else:
            output["global_crops_teacher"] = [global_crop_1, global_crop_2]

        if self.gram_teacher_crops_size is not None:
            # crops for gram teacher:
            if self.gram_teacher_no_distortions:
                gram_crop_1 = self.normalize(self.resize_gram_teacher(im1_base))
                gram_crop_2 = self.normalize(self.resize_gram_teacher(im2_base))
            else:
                gram_crop_1 = self.resize_gram_teacher(global_crop_1_transf)
                gram_crop_2 = self.resize_gram_teacher(global_crop_2_transf)
            output["gram_teacher_crops"] = [gram_crop_1, gram_crop_2]

        # local crops:
        if self.local_crops_subset_of_global_crops:
            _local_crops = [self.local_transfo(im1_base) for _ in range(self.local_crops_number // 2)] + [
                self.local_transfo(im2_base) for _ in range(self.local_crops_number // 2)
            ]

            local_crops = []
            offsets = []
            gs = self.global_crops_size
            ls = self.local_crops_size
            for img in _local_crops:
                rx, ry = np.random.randint(0, (gs - ls) // self.patch_size, 2) * self.patch_size
                local_crops.append(img[:, rx : rx + ls, ry : ry + ls])
                offsets.append((rx, ry))

            output["local_crops"] = local_crops
            output["offsets"] = offsets
        else:
            local_crops = [
                self.local_transfo(self.geometric_augmentation_local(image)) for _ in range(self.local_crops_number)
            ]
            output["local_crops"] = local_crops
            output["offsets"] = ()

        return output


##############################################################################################################################

class RandomResizedCrop3d(Crop, Randomizable):
    def __init__(
        self,
        size,
        in_slice_scale,
        cross_slice_scale,
        interpolation='trilinear',
        aspect_ratio=(0.9, 1/0.9),
    ):
        """
        Adapting torch RandomResizedCrop to 3D data by separating in-slice/in-plane and cross-slice dimensions.

        Args:
            size: Size of output image.
            in_slice_scale: Range of the random size of the cropped in-slice/in-plane dimensions.
            cross_slice_scale: Range of the random size of the cropped cross-slice dimensions.
            interpolation: 3D interpolation method, defaults to 'trilinear'.
            aspect_ratio: Range of aspect ratios of the cropped in-slice/in-plane dimensions.
        """
        super().__init__()
        self.size = size
        self.in_slice_scale = in_slice_scale
        self.cross_slice_scale = cross_slice_scale
        self.interpolation = interpolation
        self.aspect_ratio = aspect_ratio
        self._slices: tuple[slice, ...] = ()

    def get_in_slice_crop(self, height, width):
        """
        Adapted from torchvision RandomResizedCrop, applied to the in-slice/in-plane dimensions
        """
        area = height * width

        log_ratio = math.log(self.aspect_ratio[0]), math.log(self.aspect_ratio[1])
        for _ in range(10):
            target_area = area * self.R.uniform(*self.in_slice_scale)
            aspect_ratio = math.exp(self.R.uniform(*log_ratio))

            w = int(round(math.sqrt(target_area * aspect_ratio)))
            h = int(round(math.sqrt(target_area / aspect_ratio)))

            if 0 < w <= width and 0 < h <= height:
                return h, w

        # Fallback to central crop
        in_ratio = float(width) / float(height)
        if in_ratio < min(self.aspect_ratio):
            w = width
            h = int(round(w / min(self.aspect_ratio)))
        elif in_ratio > max(self.aspect_ratio):
            h = height
            w = int(round(h * max(self.aspect_ratio)))
        else:  # whole image
            w = width
            h = height
        return h, w

    def randomize(self, img_size):
        # first two dimensions are dicom slice dims/in-plane dims, third is number of slices
        height, width, depth = img_size

        # get in-slice crop size
        crop_h, crop_w = self.get_in_slice_crop(height, width)

        # get cross-slice crop size
        crop_d = int(round(depth * self.R.uniform(*self.cross_slice_scale)))

        crop_size = (crop_h, crop_w, crop_d)
        valid_size = get_valid_patch_size(img_size, crop_size)
        self._slices = get_random_patch(img_size, valid_size, self.R)

    def crop_only(self, img):
        """Sample a crop box and return the raw (un-resized) region.

        Exposed so a single sampled region can be resized to several output
        sizes that share the exact same field of view -- e.g. a student global
        crop and a higher-resolution gram-teacher crop. Use `resize_to` on the
        returned tensor to obtain a fixed-size view.
        """
        self.randomize(img.shape[1:])
        return super().__call__(img=img, slices=self._slices)

    @staticmethod
    def resize_to(cropped, size, mode="trilinear"):
        """Resize a (C, *spatial) crop to `size` (int -> cube, or per-axis tuple)."""
        return interpolate(cropped.unsqueeze(0), size=size, mode=mode).squeeze(0)

    def __call__(self, img, lazy=False):
        cropped = self.crop_only(img)
        return self.resize_to(cropped, self.size, self.interpolation)


class CropForegroundSwapSliceDims(CropForeground):
    """
    Same functionality as CropForeground, but permutes in-plane dimensions to first two spatial dims for
    RandomResizedCrop3d.
    """
    @staticmethod
    def get_permutation(shape_or_spacing):
        # get permutation for how to swap slice axes, add small tolerance
        if abs(shape_or_spacing[0] - shape_or_spacing[1]) < 1e-2:
            permutation = (0, 1, 2, 3)
        elif abs(shape_or_spacing[0] - shape_or_spacing[2]) < 1e-2:
            permutation = (0, 1, 3, 2)
        elif abs(shape_or_spacing[1] - shape_or_spacing[2]) < 1e-2:
            permutation = (0, 2, 3, 1)
        else:
            permutation = None
        return permutation

    def __call__(self, img_dict, mode=None, lazy=None, **pad_kwargs):
        # get image spacing and spatial dims
        img_spacing = img_dict['spacing']
        img = img_dict['image']
        spatial_dims = img.shape[1:]

        # try getting from pixel spacing first, NOTE: verified that at least two dims have similar spacing in datasets
        if img_spacing is not None:
            perm = self.get_permutation(img_spacing)
        else:
            perm = self.get_permutation(spatial_dims)

        if perm is None:
            raise RuntimeError('Could not determine slice dimension permutation')

        # swap slice dims
        img = img.permute(*perm)

        # crop foreground
        return super().__call__(img, mode, lazy, **pad_kwargs)


class DataAugmentationDINO3d(object):

    def __init__(
        self,
        global_crops_in_slice_scale,
        global_crops_cross_slice_scale,
        local_crops_in_slice_scale,
        local_crops_cross_slice_scale,
        local_crops_number,
        global_crops_size=96,
        local_crops_size=48,
        gram_teacher_crops_size=None,
        gram_teacher_no_distortions=False,
    ):
        self.global_crops_in_slice_scale = global_crops_in_slice_scale
        self.global_crops_cross_slice_scale = global_crops_cross_slice_scale
        self.local_crops_in_slice_scale = local_crops_in_slice_scale
        self.local_crops_cross_slice_scale = local_crops_cross_slice_scale
        self.local_crops_number = local_crops_number
        self.global_crops_size = global_crops_size
        self.local_crops_size = local_crops_size
        # Gram anchoring (paper-faithful Stage 2): when set, each global crop also
        # yields a higher-resolution gram-teacher crop covering the SAME field of
        # view and orientation, so the two Gram matrices are spatially correspondent.
        self.gram_teacher_crops_size = gram_teacher_crops_size
        self.gram_teacher_no_distortions = gram_teacher_no_distortions

        logger.info("###################################")
        logger.info("Using 3d data augmentation parameters:")
        logger.info(f"global_crops_in_slice_scale: {global_crops_in_slice_scale}")
        logger.info(f"global_crops_cross_slice_scale: {global_crops_cross_slice_scale}")
        logger.info(f"local_crops_in_slice_scale: {local_crops_in_slice_scale}")
        logger.info(f"local_crops_cross_slice_scale: {local_crops_cross_slice_scale}")
        logger.info(f"local_crops_number: {local_crops_number}")
        logger.info(f"global_crops_size: {global_crops_size}")
        logger.info(f"local_crops_size: {local_crops_size}")
        logger.info("###################################")

        # random resized crop, flip and rot
        self.geometric_augmentation_global = Compose(
            [
                RandomResizedCrop3d(
                    global_crops_size,
                    in_slice_scale=global_crops_in_slice_scale,
                    cross_slice_scale=global_crops_cross_slice_scale
                ),
                RandFlip(prob=0.3, spatial_axis=[0]),
                RandFlip(prob=0.3, spatial_axis=[1]),
                RandFlip(prob=0.3, spatial_axis=[2]),
                RandRotate90(prob=0.3, spatial_axes=(0, 1)),
                RandRotate90(prob=0.3, spatial_axes=(1, 2)),
                RandRotate90(prob=0.3, spatial_axes=(0, 2))
            ]
        )

        self.geometric_augmentation_local = Compose(
            [
                RandomResizedCrop3d(
                    local_crops_size,
                    in_slice_scale=local_crops_in_slice_scale,
                    cross_slice_scale=local_crops_cross_slice_scale
                ),
                RandFlip(prob=0.3, spatial_axis=[0]),
                RandFlip(prob=0.3, spatial_axis=[1]),
                RandFlip(prob=0.3, spatial_axis=[2]),
                RandRotate90(prob=0.3, spatial_axes=(0, 1)),
                RandRotate90(prob=0.3, spatial_axes=(1, 2)),
                RandRotate90(prob=0.3, spatial_axes=(0, 2))
            ]
        )

        # noise, contrast, blurring
        gaussian_transforms = OneOf(
            [
                RandAdjustContrast(prob=0.8, gamma=(0.5, 2)),
                RandGaussianNoise(prob=0.8, std=0.002),
                RandHistogramShift(num_control_points=10, prob=0.8),
            ]
        )

        global_transfo1_extra = OneOf(
            [
                RandGaussianSmooth(prob=1.0),
                RandGaussianSharpen(prob=1.0),
            ]
        )

        global_transfo2_extra = transforms.Compose(
            [
                OneOf(
                    [
                        RandGaussianSmooth(prob=0.1),
                        RandGaussianSharpen(prob=0.1),
                    ]
                ),
                RandGibbsNoise(prob=0.2)
            ]
        )

        local_transfo_extra = RandGaussianSmooth(prob=0.5)

        self.global_transfo1 = Compose([gaussian_transforms, global_transfo1_extra, ToTensor()])
        self.global_transfo2 = Compose([gaussian_transforms, global_transfo2_extra, ToTensor()])
        self.local_transfo = Compose([gaussian_transforms, local_transfo_extra, ToTensor()])

        # Gram-anchoring crop machinery. We sample the global region ONCE, apply
        # the (resolution-independent) flips/rotations, then resize that single
        # oriented region to both the student size and the gram-teacher size.
        # This guarantees the student crop and its gram-teacher crop share the
        # exact same field of view and orientation -- only the resolution differs.
        if self.gram_teacher_crops_size is not None:
            self._gram_global_crop = RandomResizedCrop3d(
                global_crops_size,
                in_slice_scale=global_crops_in_slice_scale,
                cross_slice_scale=global_crops_cross_slice_scale,
            )
            self._gram_global_orient = Compose(
                [
                    RandFlip(prob=0.3, spatial_axis=[0]),
                    RandFlip(prob=0.3, spatial_axis=[1]),
                    RandFlip(prob=0.3, spatial_axis=[2]),
                    RandRotate90(prob=0.3, spatial_axes=(0, 1)),
                    RandRotate90(prob=0.3, spatial_axes=(1, 2)),
                    RandRotate90(prob=0.3, spatial_axes=(0, 2)),
                ]
            )
            self._gram_to_tensor = ToTensor()
            logger.info(f"gram_teacher_crops_size: {gram_teacher_crops_size} (no_distortions={gram_teacher_no_distortions})")

    def _make_global_pair(self, image, transfo):
        """Produce one (student_crop, gram_teacher_crop) pair sharing FOV + orientation.

        The gram-teacher crop is the same oriented region resized to a higher
        resolution; with `gram_teacher_no_distortions` it skips the photometric
        distortions (paper default) so the anchor target stays clean.
        """
        raw = self._gram_global_crop.crop_only(image)      # raw region (no resize)
        raw = self._gram_global_orient(raw)                 # flips/rot90 (resolution independent)
        # Student global crop: resize to student size, then photometric distortions.
        student = transfo(self._gram_global_crop.resize_to(raw, self.global_crops_size))
        # Gram-teacher crop: same region at higher resolution.
        gram = self._gram_global_crop.resize_to(raw, self.gram_teacher_crops_size)
        gram = self._gram_to_tensor(gram) if self.gram_teacher_no_distortions else transfo(gram)
        return student, gram

    def __call__(self, image):
        output = {}
        # image = self.load_and_normalize(image_path)

        if self.gram_teacher_crops_size is None:
            # global crops:
            im1_base = self.geometric_augmentation_global(image)
            global_crop_1 = self.global_transfo1(im1_base)

            im2_base = self.geometric_augmentation_global(image)
            global_crop_2 = self.global_transfo2(im2_base)
        else:
            # Gram anchoring: student + gram-teacher crops share FOV + orientation.
            global_crop_1, gram_crop_1 = self._make_global_pair(image, self.global_transfo1)
            global_crop_2, gram_crop_2 = self._make_global_pair(image, self.global_transfo2)
            output["gram_teacher_crops"] = [gram_crop_1, gram_crop_2]

        output["global_crops"] = [global_crop_1, global_crop_2]

        # global crops for teacher:
        output["global_crops_teacher"] = [global_crop_1, global_crop_2]

        # local crops:
        local_crops = [
            self.local_transfo(self.geometric_augmentation_local(image)) for _ in range(self.local_crops_number)
        ]
        output["local_crops"] = local_crops
        output["offsets"] = ()
        # "label" expected, but return nothing
        return output, None
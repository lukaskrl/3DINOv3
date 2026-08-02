"""nnU-Net v2.8's resampling, ported.

Reference: `nnunetv2/preprocessing/resampling/default_resampling.py` (+ the
`resize_segmentation` it borrows from batchgenerators). Ported rather than imported
because nnunetv2 lives in a separate venv (`env_nnunet/`) and installing it into `env/`
would fight over torch/batchgenerators.

The part that matters, and that MONAI's `Spacingd` cannot express: when a volume is
anisotropic by more than `ANISO_THRESHOLD` (3), nnU-Net resamples the two in-plane axes
and the through-plane axis SEPARATELY, with a different interpolation order for each.
For AMOS's median spacing [5.0, 0.685, 0.685] the anisotropy is 7.3, so:

    image  order-3 spline in-plane, order-0 (NEAREST) along the slice axis
    label  one-hot -> order-1 in-plane -> threshold at 0.5, order-0 along the slice axis

i.e. it deliberately does NOT smoothly interpolate between 5 mm slices; it replicates
them. Trilinear resampling (what `Spacingd(mode="bilinear")` does) invents a smooth
gradient between slices that the scanner never measured. The decision is per volume from
that volume's own spacing, so genuinely thin-slice cases still resample fully in 3D.

Axis order is irrelevant here: the low-res axis is found from the spacing vector, so this
works equally on nnU-Net's slice-first layout and on our RAS (in-plane, in-plane, slice).
"""
from __future__ import annotations

from typing import List, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates
from skimage.transform import resize

ANISO_THRESHOLD = 3  # nnunetv2.configuration.ANISO_THRESHOLD


def get_do_separate_z(spacing, anisotropy_threshold: float = ANISO_THRESHOLD) -> bool:
    return bool((np.max(spacing) / np.min(spacing)) > anisotropy_threshold)


def get_lowres_axis(new_spacing) -> np.ndarray:
    """Axes whose spacing equals the largest spacing (usually one: the slice axis)."""
    return np.where(max(new_spacing) / np.array(new_spacing) == 1)[0]


def determine_do_sep_z_and_axis(
    force_separate_z: Union[bool, None],
    current_spacing,
    new_spacing,
    separate_z_anisotropy_threshold: float = ANISO_THRESHOLD,
) -> Tuple[bool, Union[int, None]]:
    if force_separate_z is not None:
        do_separate_z = force_separate_z
        axis = get_lowres_axis(current_spacing) if force_separate_z else None
    else:
        if get_do_separate_z(current_spacing, separate_z_anisotropy_threshold):
            do_separate_z, axis = True, get_lowres_axis(current_spacing)
        elif get_do_separate_z(new_spacing, separate_z_anisotropy_threshold):
            do_separate_z, axis = True, get_lowres_axis(new_spacing)
        else:
            do_separate_z, axis = False, None

    if axis is not None:
        if len(axis) == 3:                 # isotropic after all
            do_separate_z, axis = False, None
        elif len(axis) == 2:
            # spacings like (0.24, 1.25, 1.25): two axes tie for "lowest res", so there
            # is no single out-of-plane axis -> do not separate
            do_separate_z, axis = False, None
        else:
            axis = int(axis[0])
    return do_separate_z, axis


def compute_new_shape(old_shape, old_spacing, new_spacing) -> np.ndarray:
    assert len(old_spacing) == len(old_shape) == len(new_spacing)
    return np.array([int(round(i / j * k))
                     for i, j, k in zip(old_spacing, new_spacing, old_shape)])


def resize_segmentation(segmentation: np.ndarray, new_shape, order: int = 3) -> np.ndarray:
    """batchgenerators' one-hot resize: resize each label mask and threshold at 0.5, so
    interpolation can never invent a label that was not there ([0,0,2] -> [0,1,2])."""
    tpe = segmentation.dtype
    assert len(segmentation.shape) == len(new_shape)
    if order == 0:
        return resize(segmentation.astype(float), new_shape, order, mode="edge",
                      clip=True, anti_aliasing=False).astype(tpe)
    reshaped = np.zeros(new_shape, dtype=segmentation.dtype)
    for c in np.sort(pd.unique(segmentation.ravel())):
        mask = segmentation == c
        reshaped_multihot = resize(mask.astype(float), new_shape, order, mode="edge",
                                   clip=True, anti_aliasing=False)
        reshaped[reshaped_multihot >= 0.5] = c
    return reshaped


def _lowres_axis_coords(orig_dim: int, new_dim: int) -> np.ndarray:
    """align_corners=False sample positions along the resampled axis, as nnU-Net builds
    them (`dim_scale * (i + 0.5) - 0.5`)."""
    scale = float(orig_dim) / new_dim
    return scale * (np.arange(new_dim) + 0.5) - 0.5


def _take_nearest(vol: np.ndarray, axis: int, coords: np.ndarray) -> np.ndarray:
    """order-0 `map_coordinates(..., mode='nearest')` along a single axis, without
    materialising the full 3-D coordinate map (which for a 54 Mvox volume is 1.3 GB).
    Equivalence to scipy is asserted in tests/test_resample_nnunet.py."""
    idx = np.floor(coords + 0.5).astype(np.intp)
    np.clip(idx, 0, vol.shape[axis] - 1, out=idx)
    return np.take(vol, idx, axis=axis)


def resample_data_or_seg(
    data: np.ndarray,
    new_shape: Sequence[int],
    is_seg: bool = False,
    axis: Union[None, int] = None,
    order: int = 3,
    do_separate_z: bool = False,
    order_z: int = 0,
    dtype_out=None,
) -> np.ndarray:
    """`data` is (C, X, Y, Z); `new_shape` is the target spatial shape."""
    assert data.ndim == 4, "data must be (c, x, y, z)"
    assert len(new_shape) == data.ndim - 1

    resize_fn = resize_segmentation if is_seg else resize
    kwargs = {} if is_seg else {"mode": "edge", "anti_aliasing": False}
    shape = np.array(data[0].shape)
    new_shape = np.array(new_shape)
    if dtype_out is None:
        dtype_out = data.dtype
    if not np.any(shape != new_shape):
        return data.astype(dtype_out, copy=False)

    out = np.zeros((data.shape[0], *new_shape), dtype=dtype_out)
    data = data.astype(float, copy=False)

    if not do_separate_z:
        for c in range(data.shape[0]):
            out[c] = resize_fn(data[c], new_shape, order, **kwargs)
        return out

    assert axis is not None, "do_separate_z needs the anisotropic axis"
    new_shape_2d = np.delete(new_shape, axis)
    for c in range(data.shape[0]):
        # 1) resample the two in-plane axes, slice by slice, at the original slice count
        inter_shape = new_shape.copy()
        inter_shape[axis] = shape[axis]
        inter = np.zeros(inter_shape)
        for s in range(shape[axis]):
            sl = [slice(None)] * 3
            sl[axis] = s
            inter[tuple(sl)] = resize_fn(data[c][tuple(sl)], new_shape_2d, order, **kwargs)
        # 2) then the anisotropic axis on its own, at order_z
        if shape[axis] == new_shape[axis]:
            out[c] = inter
            continue
        coords = _lowres_axis_coords(int(shape[axis]), int(new_shape[axis]))
        if not is_seg or order_z == 0:
            out[c] = _take_nearest(inter, axis, coords) if order_z == 0 else \
                _map_axis(inter, axis, coords, order_z)
        else:
            res = np.zeros(new_shape)
            for cl in np.sort(pd.unique(inter.ravel())):
                hit = np.round(_map_axis((inter == cl).astype(float), axis, coords, order_z)) > 0.5
                res[hit] = cl
            out[c] = res
    return out


def _map_axis(vol: np.ndarray, axis: int, coords: np.ndarray, order: int) -> np.ndarray:
    """Interpolate along one axis at `order` (only used for order_z > 0)."""
    moved = np.moveaxis(vol, axis, -1)
    flat = moved.reshape(-1, moved.shape[-1])
    rows = np.arange(flat.shape[0])
    grid = np.array([np.repeat(rows, len(coords)),
                     np.tile(coords, flat.shape[0])])
    res = map_coordinates(flat, grid, order=order, mode="nearest")
    return np.moveaxis(res.reshape(*moved.shape[:-1], len(coords)), -1, axis)


def resample_to_spacing(
    data: np.ndarray,
    current_spacing,
    new_spacing,
    is_seg: bool = False,
    order: int = None,
    order_z: int = 0,
    force_separate_z: Union[bool, None] = None,
    separate_z_anisotropy_threshold: float = ANISO_THRESHOLD,
) -> Tuple[np.ndarray, bool, Union[int, None]]:
    """(C, X, Y, Z) -> resampled, using nnU-Net's plan defaults.

    Defaults mirror `nnUNetPlans` 3d_fullres: `resampling_fn_data_kwargs` is
    {order: 3, order_z: 0, force_separate_z: None} and `resampling_fn_seg_kwargs` is
    {order: 1, order_z: 0, force_separate_z: None}. Returns the separate-z decision too,
    so callers can record what was actually done.
    """
    if order is None:
        order = 1 if is_seg else 3
    do_separate_z, axis = determine_do_sep_z_and_axis(
        force_separate_z, current_spacing, new_spacing, separate_z_anisotropy_threshold)
    new_shape = compute_new_shape(data[0].shape, current_spacing, new_spacing)
    out = resample_data_or_seg(data, new_shape, is_seg=is_seg, axis=axis, order=order,
                               do_separate_z=do_separate_z, order_z=order_z,
                               dtype_out=np.float32 if not is_seg else data.dtype)
    return out, do_separate_z, axis

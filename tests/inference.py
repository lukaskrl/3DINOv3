# %% Imports
import os
from pathlib import Path
import random
import json

import sys

# Resolve the project root robustly so relative paths work regardless of the
# current working directory (e.g. when run as a Jupyter / VS Code interactive
# cell, where the kernel cwd is usually not the project root).
try:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
except NameError:
    # __file__ is not defined in some interactive kernels; fall back to cwd and
    # walk up until we find the project marker (the top-level ``dinov3`` package).
    PROJECT_ROOT = Path.cwd().resolve()
    while not (PROJECT_ROOT / "dinov3").is_dir() and PROJECT_ROOT != PROJECT_ROOT.parent:
        PROJECT_ROOT = PROJECT_ROOT.parent

sys.path.append(str(PROJECT_ROOT))
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from monai.transforms import Compose, CropForeground, Lambda, LoadImage, Resize, ScaleIntensityRangePercentiles, Spacing

import nibabel as nib
from scipy import ndimage

import dinov3.distributed as distributed
from dinov3.configs import DinoV3SetupArgs, setup_config

from dinov3.eval.setup import get_autocast_dtype
from dinov3.models import build_model_for_eval

# Dataset / repo roots are machine specific; override via the environment.
REPO_ROOT = os.environ.get("REPO_ROOT", str(Path(__file__).resolve().parents[1]))
DATA_ROOT = os.environ.get("DATA_ROOT", "./data")


#Paths and basic config
# Path to a single distributed checkpoint directory (integer‑named subdir).
# Relative paths are resolved against the project root (see PROJECT_ROOT above)
# so this works whether run from the CLI or as a Jupyter/interactive cell.
path_to_checkpoint = f"{REPO_ROOT}/work_dir/alldata_ssl/eval/training_59999/teacher_checkpoint.pth"
# path_to_checkpoint = f"{REPO_ROOT}/work_dir/mri_full_training_centering/mri_full_training_centering.pth"

if not os.path.isabs(path_to_checkpoint):
    path_to_checkpoint = str(PROJECT_ROOT / path_to_checkpoint)


# Select which GPU to use (0-based index). Must be set before any CUDA ops.
gpu_id = 1
os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

# Training config is inferred from checkpoint parent directory: <checkpoint_parent>/config.yaml
# (override by editing infer_config_path_from_checkpoint if needed)

# Optional resizing for more fine-grained features
# sample_path = f"{DATA_ROOT}/brain-t1-dataset/a9e965db61d02e2772f4819290c2362f.nii.gz"
sample_path = None
sample_index = 10  # If None, choose a random entry from the dataset JSON: 50 brain ~~~ 
# ct chest 306300, brain 10, knee MR 328649, PET 332551, headneck 322766, prostate mri 328583
resize_shape = None #(1024, 1024, 1024)  # If set, must be a tuple of (D, H, W) for the desired input size. Overrides resize_scale if both are set.
resize_scale = None

# Resample to a physical voxel size instead of a fixed voxel count. Set to a
# (D, H, W) tuple in millimetres, e.g. (1.0, 1.0, 1.0), or a single number for
# isotropic. Mutually exclusive with resize_shape / resize_scale.
#
# Prefer this when comparing different scans: a fixed resize_shape gives every
# volume the same token grid but a *different* physical size per token, so
# features are not comparable across subjects. A fixed spacing gives every
# volume the same mm-per-token, at the cost of a variable grid size.
# The resulting shape is padded up to a multiple of the patch size by
# CropForeground(k_divisible=...), which runs after the resample.
target_spacing = 0.25  # e.g. 1.0 or (1.0, 1.0, 1.0), in mm
# sample_path = f"{DATA_ROOT}/OASIS/nifti_converted/OAS1_0001_MR1/PROCESSED/MPRAGE/T88_111/OAS1_0001_MR1_mpr_n4_anon_111_t88_gfc.nii.gz"  # If set, must be a .npy or .nii.gz file path to a single volume for testing instead of dataset
head_mask_threshold = -0.7
use_head_mask_for_pca = True  # If True: fit PCA on masked feature voxels and visualize PCA maps only within mask.

# --- Border trim -------------------------------------------------------------
# Blank a margin on each of the 6 faces of the preprocessed volume before the
# head mask is built. Bright edge artifacts (scanner table, coil, wall/FOV line)
# pass the foreground threshold, and because they are high-contrast and unlike
# any tissue they can capture a whole PCA component.
#
# One entry per face, so you can tune a single side per image. Values are a
# PERCENTAGE of that axis (0-100), so they keep meaning the same thing when
# resize_shape changes. Fractions are fine: 2.5 == 2.5% of the axis.
# Axes are (D, H, W) of the preprocessed volume: in the plots below, "start" is
# the top/left edge of each view and "end" is the bottom/right edge.
border_trim = {
    "d_start": 0, "d_end": 0,   # depth / slice direction, % of D
    "h_start": 0, "h_end": 0,   # rows, % of H
    "w_start": 5, "w_end": 0,   # columns, % of W  <-- left-corner line is usually w_start
}
border_trim_preview = True  # show what gets removed (red bands on the MIPs)

def load_backbone_from_checkpoint(
    config_file: str,
    ckpt_dir: str,
):
    """
    Build the 3D DINOv3 backbone and load weights from a distributed checkpoint.
    Returns the model in eval mode on CUDA, the autocast dtype, and the config.
    """
    # Ensure the DINOv3 distributed utilities are initialized, even for single‑GPU.
    if not distributed.is_enabled():
        distributed.enable()

    setup_args = DinoV3SetupArgs(
        config_file=config_file,
        pretrained_weights=ckpt_dir,
        shard_unsharded_model=False,
        output_dir="",
        opts=[],
    )
    config = setup_config(setup_args, strict_cfg=False)
    model = build_model_for_eval(config, setup_args.pretrained_weights)
    model.cuda()
    model.eval()

    autocast_dtype = get_autocast_dtype(config)
    return model, autocast_dtype, config


def infer_config_path_from_checkpoint(checkpoint_path: str, max_levels: int = 4) -> str:
    """
    Locate the training ``config.yaml`` for a checkpoint by walking up the
    directory tree from the checkpoint's parent.

    This handles both layouts:
      * config next to the checkpoint (e.g. ``<run>/model.pth``)
      * training-eval checkpoints such as
        ``<run>/eval/training_59999/teacher_checkpoint.pth`` where the config
        lives at the run root (``<run>/config.yaml``).
    """
    checkpoint_parent = Path(checkpoint_path).resolve().parent
    searched = []
    for directory in [checkpoint_parent, *checkpoint_parent.parents[:max_levels]]:
        candidate = directory / "config.yaml"
        searched.append(str(candidate))
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError(
        "Could not infer config path from checkpoint. Searched:\n  "
        + "\n  ".join(searched)
    )


def _as_spacing_tuple(spacing) -> tuple[float, float, float]:
    """Accept a scalar (isotropic) or a 3-tuple, return a (D, H, W) mm tuple."""
    values = (float(spacing),) * 3 if np.isscalar(spacing) else tuple(float(s) for s in spacing)
    if len(values) != 3:
        raise ValueError(f"voxel spacing must be a scalar or 3 values, got {spacing}")
    if any(v <= 0 for v in values):
        raise ValueError(f"voxel spacing must be positive, got {spacing}")
    return values


def _spacing_from_affine(affine) -> tuple[float, float, float] | None:
    """Voxel size per axis = column norms of the affine's 3x3 direction block."""
    if affine is None:
        return None
    matrix = np.asarray(affine, dtype=np.float64)
    if matrix.shape[-2:] != (4, 4):
        return None
    return tuple(float(np.linalg.norm(matrix[:3, i])) for i in range(3))


def get_voxel_spacing(volume, original: bool = False, file_path: str | None = None):
    """
    Voxel size in mm of a MONAI ``MetaTensor``, per array axis.

    ``original=True`` reports the on-disk spacing (MONAI stores the source
    affine as ``original_affine``); otherwise the current, post-transform
    spacing. Falls back to the NIfTI header if the metadata did not survive.
    Returns None when the spacing cannot be determined (e.g. a .npy input).
    """
    meta = getattr(volume, "meta", None) or {}
    key = "original_affine" if original else "affine"
    spacing = _spacing_from_affine(meta.get(key))
    if spacing is None and not original:
        spacing = _spacing_from_affine(getattr(volume, "affine", None))
    if spacing is None and original and file_path and str(file_path).endswith((".nii", ".nii.gz")):
        try:
            spacing = tuple(float(z) for z in nib.load(str(file_path)).header.get_zooms()[:3])
        except Exception:  # unreadable header is not worth failing the run over
            spacing = None
    return spacing


def _format_spacing(spacing) -> str:
    return "unknown" if spacing is None else " x ".join(f"{s:.3f}" for s in spacing) + " mm"


def report_spacing(volume, file_path: str | None = None) -> None:
    """Print the on-disk vs. post-preprocessing voxel size and extent."""
    before = get_voxel_spacing(volume, original=True, file_path=file_path)
    after = get_voxel_spacing(volume, original=False)
    shape = tuple(int(s) for s in volume.shape[1:])

    print("\n=== Voxel geometry ===")
    print(f"  original voxel size : {_format_spacing(before)}")
    print(f"  resampled voxel size: {_format_spacing(after)}")
    print(f"  preprocessed shape  : {shape}")
    if after is not None:
        extent = tuple(n * s for n, s in zip(shape, after))
        print(f"  physical extent     : " + " x ".join(f"{e:.1f}" for e in extent) + " mm")
    if before is not None and after is not None:
        ratio = tuple(a / b for a, b in zip(after, before))
        direction = "upsampled" if max(ratio) < 1 else ("downsampled" if min(ratio) > 1 else "mixed")
        print(f"  resample factor     : " + " x ".join(f"{r:.2f}" for r in ratio) + f"  ({direction})")


def make_inference_transform(
    patch_size_hw: int,
    patch_size_d: int,
    resize_spatial_size: tuple[int, int, int] | None = None,
    voxel_spacing: float | tuple[float, float, float] | None = None,
):
    """
    Build the preprocessing pipeline.

    Exactly one of ``resize_spatial_size`` (fixed voxel count) or
    ``voxel_spacing`` (fixed physical size, in mm) should be given. The spacing
    resample runs before the foreground crop, so ``k_divisible`` still pads the
    result up to a whole number of patches.
    """
    if resize_spatial_size is not None and voxel_spacing is not None:
        raise ValueError("Set only one of resize_spatial_size or voxel_spacing.")

    def random_select_time(x):
        if x.shape[0] > 1:
            t = random.randint(0, x.shape[0] - 1)
            x = x[t:t + 1]
        return x

    transform_list = [
        LoadImage(ensure_channel_first=True),
        Lambda(func=random_select_time),
        Lambda(func=lambda x: torch.nan_to_num(x, torch.nanmean(x).item())),
    ]

    if voxel_spacing is not None:
        transform_list.append(Spacing(pixdim=_as_spacing_tuple(voxel_spacing), mode="trilinear"))

    transform_list += [
        ScaleIntensityRangePercentiles(lower=0.05, upper=99.95, b_min=-1, b_max=1, clip=True),
        CropForeground(
            select_fn=lambda x: x > -1,
            k_divisible=(int(patch_size_d), int(patch_size_hw), int(patch_size_hw)),
        ),
    ]

    if resize_spatial_size is not None:
        transform_list.append(Resize(spatial_size=resize_spatial_size, mode="trilinear"))

    return Compose(transform_list)


def pick_volume_path_from_dataset_json(dataset_json_path: str, sample_index: int | None = None) -> str:
    """
    Helper to pick a sample image path from a MONAI-style datalist JSON.
    """
    dataset_path = Path(dataset_json_path)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset JSON not found: {dataset_json_path}")

    with dataset_path.open("r") as handle:
        datalist = json.load(handle)

    if not isinstance(datalist, list) or len(datalist) == 0:
        raise RuntimeError(f"Dataset JSON is empty or invalid: {dataset_json_path}")

    if sample_index is None:
        sample_index = random.randrange(len(datalist))
        print(f"Randomly selected sample_index={sample_index} from dataset of size {len(datalist)}")
    elif sample_index < 0 or sample_index >= len(datalist):
        raise IndexError(
            f"sample_index={sample_index} is out of range for dataset of size {len(datalist)}"
        )

    sample = datalist[sample_index]
    if not isinstance(sample, dict) or "image" not in sample:
        raise KeyError(
            f"Dataset sample must be a dict with an 'image' key. Got: {type(sample)}"
        )

    image_path = sample["image"]
    if not isinstance(image_path, str) or not image_path:
        raise ValueError("First sample 'image' entry is not a valid path string")
    if not Path(image_path).is_file():
        raise FileNotFoundError(f"Image path from dataset JSON does not exist: {image_path}")
    return image_path


def _strip_nii_gz_suffix(path_str: str) -> str:
    name = Path(path_str).name
    return name[:-7] if name.endswith(".nii.gz") else Path(path_str).stem


def load_single_volume_from_file(
    file_path: str,
    transform,
) -> torch.Tensor:
    """
    Load a single volume from a .npy or .nii.gz file and apply the transform.
    
    Args:
        file_path: Path to the .npy or .nii.gz file
        transform: Transform function to apply (e.g., ct_window_and_normalize)
    
    Returns:
        volume: Tensor of shape (C, D, H, W)
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Volume file not found: {file_path}")
    
    # Load the volume
    if path.suffix == '.npy':
        arr = np.load(file_path)
    elif file_path.endswith('.nii.gz') or path.suffix == '.gz':
        nii = nib.load(file_path)
        arr = nii.get_fdata()
        arr = arr.astype(np.float32)
    else:
        raise ValueError(f"Unsupported file format: {file_path}. Expected .npy or .nii.gz")
    
    arr = arr.squeeze()
    # Convert to tensor and add channel dimension if needed
    if arr.ndim == 3:
        # Single channel: (D, H, W) -> (1, D, H, W)
        volume = torch.from_numpy(arr).float().unsqueeze(0)
    elif arr.ndim == 4:
        # Already has channel dimension: (C, D, H, W)
        volume = torch.from_numpy(arr).float()
    else:
        raise ValueError(f"Expected 3D or 4D array, got shape {arr.shape}")
    
    # Apply transform
    volume = transform(volume)
    print(f"Loaded volume from {file_path} with shape {volume.shape} after transform")
    return volume


def _show_activation_visuals(activation_volume: np.ndarray) -> None:
    """
    Save center slices and MIP views for a 3D activation volume.
    activation_volume: (D, H, W) numpy array
    """
    d, h, w = activation_volume.shape
    d_mid, h_mid, w_mid = d // 2, h // 2, w // 2


    axial = activation_volume[d_mid, :, :]
    coronal = activation_volume[:, h_mid, :]
    sagittal = activation_volume[:, :, w_mid]

    mip_d = activation_volume.max(axis=0)
    mip_h = activation_volume.max(axis=1)
    mip_w = activation_volume.max(axis=2)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(axial, cmap="viridis")
    axes[0].set_title("Center axial (D)")
    axes[1].imshow(coronal, cmap="viridis")
    axes[1].set_title("Center coronal (H)")
    axes[2].imshow(sagittal, cmap="viridis")
    axes[2].set_title("Center sagittal (W)")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    plt.show()

    fig = plt.figure(figsize=(6, 4))
    plt.hist(activation_volume.ravel(), bins=100, color="#4C78A8", alpha=0.9)
    plt.title("Activation magnitude histogram")
    plt.xlabel("Activation magnitude")
    plt.ylabel("Count")
    fig.tight_layout()
    plt.show()


def _show_input_visuals(volume: np.ndarray, title_prefix: str = "Input") -> None:
    """
    Visualize center slices and MIP views for the input 3D volume.
    volume: (D, H, W) numpy array
    """
    d, h, w = volume.shape
    d_mid, h_mid, w_mid = d // 2, h // 2, w // 2

    axial = volume[d_mid, :, :]
    coronal = volume[:, h_mid, :]
    sagittal = volume[:, :, w_mid]

    mip_d = volume.max(axis=0)
    mip_h = volume.max(axis=1)
    mip_w = volume.max(axis=2)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(axial, cmap="gray")
    axes[0].set_title(f"{title_prefix} center axial (D)")
    axes[1].imshow(coronal, cmap="gray")
    axes[1].set_title(f"{title_prefix} center coronal (H)")
    axes[2].imshow(sagittal, cmap="gray")
    axes[2].set_title(f"{title_prefix} center sagittal (W)")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    plt.show()

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(mip_d, cmap="gray")
    axes[0].set_title(f"{title_prefix} MIP over D")
    axes[1].imshow(mip_h, cmap="gray")
    axes[1].set_title(f"{title_prefix} MIP over H")
    axes[2].imshow(mip_w, cmap="gray")
    axes[2].set_title(f"{title_prefix} MIP over W")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    plt.show()

def _show_mask_overlay(volume: np.ndarray, mask: np.ndarray, title_prefix: str = "Head mask") -> None:
    d, h, w = volume.shape
    d_mid, h_mid, w_mid = d // 2, h // 2, w // 2

    views = [
        (volume[d_mid, :, :], mask[d_mid, :, :], f"{title_prefix} axial (D={d_mid})"),
        (volume[:, h_mid, :], mask[:, h_mid, :], f"{title_prefix} coronal (H={h_mid})"),
        (volume[:, :, w_mid], mask[:, :, w_mid], f"{title_prefix} sagittal (W={w_mid})"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (img, msk, title) in zip(axes, views):
        ax.imshow(img, cmap="gray")
        ax.imshow(np.ma.masked_where(~msk, msk), cmap="autumn", alpha=0.35, interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    plt.show()


def _resolve_trim_amount(amount, extent: int) -> int:
    """A trim spec (percent of the axis, 0-100) -> voxel count."""
    if amount is None:
        return 0
    percent = float(amount)
    if not 0.0 <= percent < 100.0:
        raise ValueError(f"border_trim values are percentages in [0, 100), got {amount}")
    return int(round(percent / 100.0 * extent))


def _preview_border_trim(volume: np.ndarray, trims: dict, fill_value: float) -> None:
    """Show MIPs before/after the trim, with the removed bands shaded red.

    MIPs (not center slices) because a thin bright line only shows up reliably
    in a maximum projection -- a center slice will usually miss it.
    """
    d, h, w = volume.shape
    trimmed = _trim_borders_np(volume, trims, fill_value)

    # (view, before, after, bands as (orientation, start, stop) in display coords)
    views = [
        ("MIP over D (H x W)", volume.max(axis=0), trimmed.max(axis=0),
         [("h", 0, trims["h_start"]), ("h", h - trims["h_end"], h),
          ("v", 0, trims["w_start"]), ("v", w - trims["w_end"], w)]),
        ("MIP over H (D x W)", volume.max(axis=1), trimmed.max(axis=1),
         [("h", 0, trims["d_start"]), ("h", d - trims["d_end"], d),
          ("v", 0, trims["w_start"]), ("v", w - trims["w_end"], w)]),
        ("MIP over W (D x H)", volume.max(axis=2), trimmed.max(axis=2),
         [("h", 0, trims["d_start"]), ("h", d - trims["d_end"], d),
          ("v", 0, trims["h_start"]), ("v", h - trims["h_end"], h)]),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for col, (title, before, after, bands) in enumerate(views):
        axes[0, col].imshow(before, cmap="gray")
        axes[0, col].set_title(f"{title}\nbefore (red = trimmed)", fontsize=9)
        for orientation, lo, hi in bands:
            if hi <= lo:
                continue
            if orientation == "h":
                axes[0, col].axhspan(lo - 0.5, hi - 0.5, color="red", alpha=0.35, lw=0)
            else:
                axes[0, col].axvspan(lo - 0.5, hi - 0.5, color="red", alpha=0.35, lw=0)
        axes[1, col].imshow(after, cmap="gray")
        axes[1, col].set_title(f"{title}\nafter", fontsize=9)
    for row in axes:
        for ax in row:
            ax.axis("off")
    fig.tight_layout()
    plt.show()


def _trim_borders_np(volume: np.ndarray, trims: dict, fill_value: float) -> np.ndarray:
    """Set the configured margins of a (D, H, W) array to ``fill_value``."""
    out = volume.copy()
    if trims["d_start"]:
        out[: trims["d_start"], :, :] = fill_value
    if trims["d_end"]:
        out[out.shape[0] - trims["d_end"] :, :, :] = fill_value
    if trims["h_start"]:
        out[:, : trims["h_start"], :] = fill_value
    if trims["h_end"]:
        out[:, out.shape[1] - trims["h_end"] :, :] = fill_value
    if trims["w_start"]:
        out[:, :, : trims["w_start"]] = fill_value
    if trims["w_end"]:
        out[:, :, out.shape[2] - trims["w_end"] :] = fill_value
    return out


def apply_border_trim(
    volume: torch.Tensor,
    trim_spec: dict,
    fill_value: float | None = None,
    visualize: bool = True,
) -> torch.Tensor:
    """
    Blank the configured margin on each face of a (C, D, H, W) preprocessed volume.

    ``fill_value`` defaults to the volume's own minimum, which is the background
    level produced by ``ScaleIntensityRangePercentiles(b_min=-1, clip=True)``.
    Filling with background (rather than cropping) keeps the array shape intact,
    so the downstream foreground crop and head mask handle the rest.
    """
    if volume.ndim != 4:
        raise ValueError(f"Expected (C, D, H, W), got {tuple(volume.shape)}")
    extents = tuple(int(s) for s in volume.shape[1:])
    trims = {
        f"{axis}_{side}": _resolve_trim_amount(trim_spec.get(f"{axis}_{side}", 0), extent)
        for axis, extent in zip("dhw", extents)
        for side in ("start", "end")
    }
    for axis, extent in zip("dhw", extents):
        total = trims[f"{axis}_start"] + trims[f"{axis}_end"]
        if total >= extent:
            raise ValueError(
                f"border_trim removes the whole {axis.upper()} axis "
                f"({total} of {extent} voxels)"
            )

    if not any(trims.values()):
        print("Border trim: nothing configured, volume unchanged.")
        return volume

    if fill_value is None:
        fill_value = float(volume.min())
    print(f"Border trim (fill={fill_value:+.3f}): " + ", ".join(
        f"{key}={float(trim_spec.get(key, 0)):g}% ({voxels} vox)"
        for key, voxels in trims.items() if voxels
    ))

    volume_np = volume[0].detach().cpu().numpy()
    if visualize:
        _preview_border_trim(volume_np, trims, fill_value)

    out = volume.clone()
    if trims["d_start"]:
        out[:, : trims["d_start"], :, :] = fill_value
    if trims["d_end"]:
        out[:, extents[0] - trims["d_end"] :, :, :] = fill_value
    if trims["h_start"]:
        out[:, :, : trims["h_start"], :] = fill_value
    if trims["h_end"]:
        out[:, :, extents[1] - trims["h_end"] :, :] = fill_value
    if trims["w_start"]:
        out[:, :, :, : trims["w_start"]] = fill_value
    if trims["w_end"]:
        out[:, :, :, extents[2] - trims["w_end"] :] = fill_value
    return out


def make_head_mask_and_crop(
    volume: np.ndarray,
    threshold: float,
    closing_iterations: int = 2,
    closing_kernel_size: int = 5,
    visualize: bool = True,
):
    mask = volume > threshold
    structure = np.ones((closing_kernel_size, closing_kernel_size, closing_kernel_size), dtype=bool)
    mask = ndimage.binary_closing(mask, structure=structure, iterations=closing_iterations)
    mask = ndimage.binary_fill_holes(mask)

    labeled, num_labels = ndimage.label(mask)
    if num_labels == 0:
        raise RuntimeError("Head mask is empty. Try lowering head_mask_threshold.")

    component_sizes = np.bincount(labeled.ravel())
    component_sizes[0] = 0
    largest_component = int(component_sizes.argmax())
    head_mask = labeled == largest_component

    d_idx, h_idx, w_idx = np.where(head_mask)
    d0, d1 = int(d_idx.min()), int(d_idx.max()) + 1
    h0, h1 = int(h_idx.min()), int(h_idx.max()) + 1
    w0, w1 = int(w_idx.min()), int(w_idx.max()) + 1
    crop_slices = (slice(d0, d1), slice(h0, h1), slice(w0, w1))

    if visualize:
        _show_mask_overlay(volume, head_mask, title_prefix="Head mask overlay")

    return volume[crop_slices], head_mask, crop_slices



# %% Script entry point (optional when used in Jupyter)
#%%
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is required for this 3D DINOv3 inference script.")



# After setting CUDA_VISIBLE_DEVICES, the selected GPU is cuda:0

# --- Load model ---
path_to_config = infer_config_path_from_checkpoint(path_to_checkpoint)
print(f"Loading model from config={path_to_config} and checkpoint={path_to_checkpoint}")
model, autocast_dtype, config = load_backbone_from_checkpoint(
    config_file=path_to_config,
    ckpt_dir=path_to_checkpoint,
)
#%%
# --- Load data ---
patch_size_hw = int(getattr(config.student, "patch_size", 16))
patch_size_d = int(getattr(config.student, "patch_size_d", patch_size_hw))

if target_spacing is not None and (resize_shape is not None or resize_scale is not None):
    raise ValueError(
        "target_spacing resamples to a physical voxel size, so it cannot be combined "
        "with resize_shape / resize_scale. Set the others to None."
    )

effective_resize_shape = None if target_spacing is not None else resize_shape
if target_spacing is not None:
    print(f"Resampling to a fixed voxel size of {_format_spacing(_as_spacing_tuple(target_spacing))} "
          "(output shape will vary per volume)")

transform = make_inference_transform(
    patch_size_hw=patch_size_hw,
    patch_size_d=patch_size_d,
    resize_spatial_size=effective_resize_shape,
    voxel_spacing=target_spacing,
)

if sample_path is not None and Path(sample_path).is_file():
    volume_path = sample_path
    print(f"Loading specific volume from: {volume_path}")
else:
    dataset_json_path = getattr(config.train, "dataset_path", None)
    if dataset_json_path is None:
        raise RuntimeError("Config does not contain train.dataset_path")
    volume_path = pick_volume_path_from_dataset_json(dataset_json_path, sample_index=sample_index)
    print(
        f"Using sample index {sample_index if sample_index is not None else 'random'} from dataset JSON ({dataset_json_path}): {volume_path}"
    )

volume = transform(volume_path)
print(f"Preprocessed volume shape: {tuple(volume.shape)}")
if volume.ndim != 4:
    raise RuntimeError(f"Expected preprocessed volume shape [C, D, H, W], got {tuple(volume.shape)}")

report_spacing(volume, file_path=volume_path)
_token_grid = tuple(
    s // p for s, p in zip(volume.shape[1:], (patch_size_d, patch_size_hw, patch_size_hw))
)
print(f"  token grid          : {_token_grid}  ({int(np.prod(_token_grid)):,} tokens)")


# Remove bright edge artifacts (table/coil/wall line) before the head mask sees them.
volume = apply_border_trim(volume, border_trim, visualize=border_trim_preview)

# Visualize input volume (center slices + MIPs) before moving to GPU
input_volume_np = volume[0].detach().cpu().numpy()
_show_input_visuals(input_volume_np, title_prefix="Input")


if head_mask_threshold is not None:
    cropped_np, head_mask_np, crop_slices = make_head_mask_and_crop(
        input_volume_np,
        threshold=head_mask_threshold,
        closing_iterations=2,
        closing_kernel_size=5,
        visualize=True,
    )
    d_slice, h_slice, w_slice = crop_slices
    volume = volume[:, d_slice, h_slice, w_slice]
    input_volume_np = cropped_np
    cropped_head_mask_np = head_mask_np[d_slice, h_slice, w_slice]
    _show_input_visuals(input_volume_np, title_prefix="Cropped head")



if resize_shape is not None and resize_scale is not None:
    raise ValueError("Set only one of resize_shape or resize_scale.")

if resize_scale is not None:
    volume = F.interpolate(
        volume.unsqueeze(0),
        scale_factor=resize_scale,
        mode="trilinear",
        align_corners=False,
    )[0]
    
# Add batch dim and move to GPU: (1, C, D, H, W)
volume = volume.unsqueeze(0).cuda(non_blocking=True)
#%%
# --- Forward pass to get feature maps ---
model_requires_kwargs = {"is_training": False} if "is_training" in model.forward.__code__.co_varnames else {}

with torch.no_grad(), torch.cuda.amp.autocast(dtype=autocast_dtype):
    # For DINOv3 backbones, it's more informative to use forward_features
    feats = model.forward_features(volume)

    # Also fetch last-layer volumetric feature map via get_intermediate_layers (reshaped)
    last_vol_feats_tuple = model.get_intermediate_layers(
        volume,
        n=1,
        reshape=True,
        return_class_token=True,
        return_extra_tokens=False,
        norm=True,
    )

# feats is a dict with keys like:
#   "x_norm_clstoken": (B, C)
#   "x_storage_tokens": (B, S, C)
#   "x_norm_patchtokens": (B, N, C)
cls_token = feats["x_norm_clstoken"]  # (1, C)
patch_tokens = feats["x_norm_patchtokens"]  # (1, N, C)

# last_vol_feats_tuple is a tuple with one element because n=1
(vol_feats, vol_cls_token) = last_vol_feats_tuple[0]
# vol_feats: (B, C, D', H', W')

print("\n=== Inference statistics ===")
print(f"Input volume shape (B, C, D, H, W): {tuple(volume.shape)}")
print(f"CLS token shape: {tuple(cls_token.shape)}")
print(f"Patch tokens shape (B, N, C): {tuple(patch_tokens.shape)}")
print(f"Last-layer volumetric feature map shape (B, C, D', H', W'): {tuple(vol_feats.shape)}")

# CLS token stats
cls_mean = cls_token.mean().item()
cls_std = cls_token.std().item()
cls_min = cls_token.min().item()
cls_max = cls_token.max().item()
print("\nCLS token stats:")
print(f"  mean={cls_mean:.6f}, std={cls_std:.6f}, min={cls_min:.6f}, max={cls_max:.6f}")

# Patch token stats (flatten over tokens and channels)
patch_mean = patch_tokens.mean().item()
patch_std = patch_tokens.std().item()
patch_min = patch_tokens.min().item()
patch_max = patch_tokens.max().item()
print("\nPatch token stats (all tokens, all channels):")
print(f"  mean={patch_mean:.6f}, std={patch_std:.6f}, min={patch_min:.6f}, max={patch_max:.6f}")

# Volumetric feature map stats
vol_mean = vol_feats.mean().item()
vol_std = vol_feats.std().item()
vol_min = vol_feats.min().item()
vol_max = vol_feats.max().item()
print("\nLast-layer volumetric feature map stats:")
print(f"  mean={vol_mean:.6f}, std={vol_std:.6f}, min={vol_min:.6f}, max={vol_max:.6f}")


# make another set of 3 images with only the sagital slices with one slice up and down from the cetner



#%%
# --- 3D feature map statistics & visualizations ---
pca_component_offset = 0  # Which PCA component to start from (0=components 0-2, 3=components 3-5, etc.)

# Comparing PCA-RGB across input resolutions requires a *shared* colour mapping:
# a PCA refit per volume gives a new eigenbasis (arbitrary component signs, and
# PC2/PC3 may swap when their eigenvalues are close), and per-run min-max
# normalization rescales each channel differently. Both change the colours even
# when the underlying features are unchanged. With this flag on, the first run
# fits the basis + colour range and every later run reuses them, so any colour
# difference you see is genuinely due to the features.
# Set `reset_reference_pca = True` (or re-run after changing the sample) to refit.
reuse_reference_pca = True
reset_reference_pca = False

# Colour mapping for the PCA-RGB image. "sigmoid" reproduces the upstream DINOv3
# notebook (notebooks/pca.ipynb): PCA is whitened so all three components carry
# unit variance -- otherwise PC1 dominates and the image collapses to one hue --
# and the projection is mapped through sigmoid(gain * z). That mapping is
# absolute (no per-run statistics), so outliers saturate instead of compressing
# everything else into mid-grey, and two resolutions are directly comparable.
# "minmax" is the older per-channel stretch, kept for comparison.
pca_color_mode = "sigmoid"  # "sigmoid" (upstream DINOv3) | "minmax"
pca_sigmoid_gain = 2.0  # upstream uses 2.0; raise for more saturation
pca_whiten = pca_color_mode == "sigmoid"

# Masked-out voxels are painted this colour. Upstream uses black, but then a
# region whose components are all strongly negative (sigmoid -> 0) is
# indistinguishable from background. "white" or "grey" disambiguates.
pca_background = "black"  # "black" (upstream) | "white" | "grey"
_PCA_BACKGROUND_LEVELS = {"black": 0.0, "white": 1.0, "grey": 0.5}

# Survives re-running this cell (unlike a plain assignment) so the basis is
# fitted once and shared by every subsequent resolution.
_EMPTY_REFERENCE_PCA = {"pca": None, "lo": None, "hi": None, "whiten": None}
_reference_pca: dict = globals().get("_reference_pca") or dict(_EMPTY_REFERENCE_PCA)
if reset_reference_pca:
    _reference_pca = dict(_EMPTY_REFERENCE_PCA)

with torch.no_grad():
    feat_cpu = vol_feats.detach().float().cpu()[0]  # (C, D, H, W)
    c, d_f, h_f, w_f = feat_cpu.shape

    # Bring cropped input mask to feature-map resolution
    if head_mask_threshold is not None:
        feature_mask = F.interpolate(
            torch.from_numpy(cropped_head_mask_np.astype(np.float32))[None, None, ...],
            size=(d_f, h_f, w_f),
            mode="nearest",
        )[0, 0] > 0.5
        feature_mask_np = feature_mask.numpy()

    feats_flat = feat_cpu.permute(1, 2, 3, 0).reshape(-1, c)  # (N, C)
    feats_np_all = feats_flat.numpy().astype(np.float32)

    if use_head_mask_for_pca:
        mask_flat_np = feature_mask_np.reshape(-1)

        feats_np_fit = feats_np_all[mask_flat_np]
        print(f"Using masked PCA fit on {feats_np_fit.shape[0]} / {feats_np_all.shape[0]} feature voxels")
    else:
        feats_np_fit = feats_np_all
        if use_head_mask_for_pca:
            print("Mask is empty at feature resolution. Falling back to full-volume PCA fit.")
        else:
            print("Using full-volume PCA fit.")

    # PCA over channel dimension using scikit-learn
    # Compute enough components to accommodate the offset
    n_components_needed = min(pca_component_offset + 3, feats_np_fit.shape[1])

    cached_pca = _reference_pca["pca"] if reuse_reference_pca else None
    if cached_pca is not None and _reference_pca["whiten"] != pca_whiten:
        # A basis fitted without whitening has projections on the raw singular-value
        # scale (+-10s). Pushed through sigmoid(gain * z) that saturates to 0/1, so
        # the foreground renders solid black -- identical to the masked background.
        print(f"Colour mode changed (whiten {_reference_pca['whiten']} -> {pca_whiten}); "
              "refitting the reference PCA.")
        cached_pca = None
    if cached_pca is not None and cached_pca.n_components_ >= n_components_needed:
        pca = cached_pca
        print(f"Reusing reference PCA basis fitted on an earlier volume ({pca.n_components_} components)")
    else:
        pca = PCA(n_components=n_components_needed, whiten=pca_whiten)
        pca.fit(feats_np_fit)
        # Pin the sign of each eigenvector: sklearn's convention depends on the
        # data, so an otherwise identical basis can come back negated (which
        # shows up as an inverted colour channel).
        signs = np.sign(pca.components_.sum(axis=1))
        signs[signs == 0] = 1.0
        pca.components_ *= signs[:, None]
        if reuse_reference_pca:
            # Freeze the per-component colour range too, from the fit voxels.
            proj_fit = pca.transform(feats_np_fit)
            _reference_pca["pca"] = pca
            _reference_pca["whiten"] = pca_whiten
            _reference_pca["lo"] = np.percentile(proj_fit, 1, axis=0)
            _reference_pca["hi"] = np.percentile(proj_fit, 99, axis=0)
            print(f"Fitted reference PCA basis ({n_components_needed} components); "
                  "later runs at other resolutions will reuse it")

    pca_proj = pca.transform(feats_np_all)  # (N, n_components)

    # First component as activation map
    activation = pca_proj[:, 0].reshape(d_f, h_f, w_f)
    if use_head_mask_for_pca:
        activation = np.where(feature_mask_np, activation, 0.0)

    # RGB visualization: 3 PCA components starting from pca_component_offset normalized to [0, 1]
    background_level = _PCA_BACKGROUND_LEVELS[pca_background]
    rgb_channels = []
    rgb_diagnostics = []
    for i in range(3):
        component_idx = pca_component_offset + i
        if component_idx < pca_proj.shape[1]:
            ch = pca_proj[:, component_idx].reshape(d_f, h_f, w_f)
            if pca_color_mode == "sigmoid":
                # Upstream DINOv3 mapping: whitened components -> sigmoid(gain * z).
                # Absolute, so no per-run min/max and no outlier squashing.
                ch_norm = 1.0 / (1.0 + np.exp(-pca_sigmoid_gain * ch))
                if use_head_mask_for_pca and mask_flat_np.any():
                    inside = ch_norm[feature_mask_np]
                    rgb_diagnostics.append((
                        component_idx, float(ch[feature_mask_np].mean()),
                        float(ch[feature_mask_np].std()), float(inside.mean()),
                        float((inside < 0.02).mean()), float((inside > 0.98).mean()),
                    ))
                if use_head_mask_for_pca:
                    ch_norm = np.where(feature_mask_np, ch_norm, background_level)
                rgb_channels.append(ch_norm)
                continue
            if reuse_reference_pca and _reference_pca["lo"] is not None:
                # Fixed colour range shared by every resolution.
                ch_min = float(_reference_pca["lo"][component_idx])
                ch_max = float(_reference_pca["hi"][component_idx])
            elif use_head_mask_for_pca and mask_flat_np.any():
                ch_masked = ch[feature_mask_np]
                ch_min, ch_max = ch_masked.min(), ch_masked.max()
            else:
                ch_min, ch_max = ch.min(), ch.max()
            ch_norm = np.clip((ch - ch_min) / (ch_max - ch_min + 1e-8), 0.0, 1.0)
            if use_head_mask_for_pca:
                ch_norm = np.where(feature_mask_np, ch_norm, background_level)
            rgb_channels.append(ch_norm)
        else:
            # If we don't have this component, fill with the background level
            rgb_channels.append(np.full((d_f, h_f, w_f), background_level))
    pca_rgb = np.stack(rgb_channels, axis=-1)  # (D, H, W, 3)


    # Cosine similarity to center feature vector
    d_mid_f, h_mid_f, w_mid_f = d_f // 2, h_f // 2, w_f // 2
    center_feat = feat_cpu[:, d_mid_f, h_mid_f, w_mid_f]  # (C,)
    feat_norm = F.normalize(feat_cpu, dim=0)
    center_norm = F.normalize(center_feat, dim=0)
    sim_map = (feat_norm * center_norm[:, None, None, None]).sum(dim=0)
    sim_map = (sim_map - sim_map.min()) / (sim_map.max() - sim_map.min() + 1e-8)

    # Upsample similarity map to input resolution for overlay
    sim_map_up = F.interpolate(
        sim_map[None, None, ...],
        size=input_volume_np.shape,
        mode="trilinear",
        align_corners=False,
    )[0, 0]
    sim_map_np = sim_map_up.cpu().numpy()

    activation_np = activation  # already numpy from PCA
    if use_head_mask_for_pca and mask_flat_np.any():
        activation_values = activation_np[feature_mask_np]
    else:
        activation_values = activation_np.reshape(-1)

    a_mean = float(activation_values.mean())
    a_std = float(activation_values.std())
    a_min = float(activation_values.min())
    a_max = float(activation_values.max())
    p1, p5, p50, p95, p99 = np.percentile(activation_values, [1, 5, 50, 95, 99])
    high_activity_ratio = float((activation_values > p95).mean())

    channel_mean = feat_cpu.abs().mean(dim=(1, 2, 3))
    topk = min(5, channel_mean.numel())
    topk_vals, topk_idx = torch.topk(channel_mean, k=topk)

print("\nFeature map activation stats (PCA-1 projection):")
print(
    "  mean={:.6f}, std={:.6f}, min={:.6f}, max={:.6f}, p1={:.6f}, p5={:.6f}, p50={:.6f}, p95={:.6f}, p99={:.6f}".format(
        a_mean, a_std, a_min, a_max, p1, p5, p50, p95, p99
    )
)
print(f"  high-activity ratio (>p95): {high_activity_ratio:.4f}")

print("\nTop channels by mean |activation|:")
for rank, (idx, val) in enumerate(zip(topk_idx.tolist(), topk_vals.tolist()), start=1):
    print(f"  {rank:02d}. channel={idx} mean|act|={val:.6f}")

_show_activation_visuals(activation_np)

print(f"\nPCA explained variance ratio (components {pca_component_offset}-{pca_component_offset+2}):")
for i in range(3):
    component_idx = pca_component_offset + i
    if component_idx < len(pca.explained_variance_ratio_):
        var = pca.explained_variance_ratio_[component_idx]
        print(f"  PC{component_idx+1}: {var:.4f}")
    else:
        print(f"  PC{component_idx+1}: N/A (not computed)")

# Visualize PCA-RGB at center slices

print(f"\nPCA-RGB visualization (components {pca_component_offset}-{pca_component_offset+2} as RGB)...")
d_mid, h_mid, w_mid = d_f // 2, h_f // 2, w_f // 2
axial_rgb = pca_rgb[d_mid, :, :]
coronal_rgb = pca_rgb[:, h_mid, :, :]
sagittal_rgb = pca_rgb[:, :, w_mid, :]

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
axes[0].imshow(axial_rgb, interpolation="nearest")
axes[0].set_title(f"PCA-RGB center axial (PC{pca_component_offset+1}-{pca_component_offset+3})")
axes[1].imshow(coronal_rgb, interpolation="nearest")
axes[1].set_title(f"PCA-RGB center coronal (PC{pca_component_offset+1}-{pca_component_offset+3})")
axes[2].imshow(sagittal_rgb, interpolation="nearest")
axes[2].set_title(f"PCA-RGB center sagittal (PC{pca_component_offset+1}-{pca_component_offset+3})")
for ax in axes:

    ax.axis("off")
fig.tight_layout()
plt.show()

plt.imshow(sagittal_rgb, interpolation="nearest")
plt.axis("off")
plt.show()


#%%
# --- Cosine similarity visualization based on point coordinates ---
print("\n=== Cosine similarity to point feature ===")
point_coordinates = (32, 32, 32)  # (D, H, W) in feature space


# Clamp coordinates to valid range
point_d = min(max(point_coordinates[0], 0), d_f - 1)
point_h = min(max(point_coordinates[1], 0), h_f - 1)
point_w = min(max(point_coordinates[2], 0), w_f - 1)
print(f"Using point coordinates: ({point_d}, {point_h}, {point_w})")

# Extract feature at the point and compute cosine similarity to all features
point_feat = feat_cpu[:, point_d, point_h, point_w]  # (C,)
feat_norm = F.normalize(feat_cpu, dim=0)  # (C, D, H, W)
point_norm = F.normalize(point_feat, dim=0)  # (C,)

# Cosine similarity: dot product of normalized features
similarity = (feat_norm * point_norm[:, None, None, None]).sum(dim=0)  # (D, H, W)
similarity_np = similarity.cpu().numpy()

# Normalize to [0, 1] for visualization
sim_min, sim_max = similarity_np.min(), similarity_np.max()
similarity_norm = (similarity_np - sim_min) / (sim_max - sim_min + 1e-8)

print(f"Cosine similarity range: [{sim_min:.6f}, {sim_max:.6f}]")

# Map selected feature-space point to the corresponding location in input-space
in_d = int(round(point_d * (input_volume_np.shape[0] - 1) / max(d_f - 1, 1)))
in_h = int(round(point_h * (input_volume_np.shape[1] - 1) / max(h_f - 1, 1)))
in_w = int(round(point_w * (input_volume_np.shape[2] - 1) / max(w_f - 1, 1)))
print(f"Mapped input-space point: ({in_d}, {in_h}, {in_w})")

# Visualize similarity and original image side-by-side for each anatomical view
print("\nVisualizing cosine similarity and original image slices...")
axial_sim = similarity_norm[point_d, :, :]
coronal_sim = similarity_norm[:, point_h, :]
sagittal_sim = similarity_norm[:, :, point_w]

axial_img = input_volume_np[in_d, :, :]
coronal_img = input_volume_np[:, in_h, :]
sagittal_img = input_volume_np[:, :, in_w]

fig, axes = plt.subplots(3, 2, figsize=(10, 12))

# Axial row
sim_im = axes[0, 0].imshow(axial_sim, cmap="coolwarm")
axes[0, 0].plot(point_w, point_h, "r.", markersize=15)
axes[0, 0].set_title(f"Cosine similarity axial (D={point_d})")
axes[0, 1].imshow(axial_img, cmap="gray")
axes[0, 1].plot(in_w, in_h, "r.", markersize=15)
axes[0, 1].set_title(f"Original axial (D={in_d})")

# Coronal row
axes[1, 0].imshow(coronal_sim, cmap="coolwarm")
axes[1, 0].plot(point_w, point_d, "r.", markersize=15)
axes[1, 0].set_title(f"Cosine similarity coronal (H={point_h})")
axes[1, 1].imshow(coronal_img, cmap="gray")
axes[1, 1].plot(in_w, in_d, "r.", markersize=15)
axes[1, 1].set_title(f"Original coronal (H={in_h})")

# Sagittal row
axes[2, 0].imshow(sagittal_sim, cmap="coolwarm")
axes[2, 0].plot(point_h, point_d, "r.", markersize=15)
axes[2, 0].set_title(f"Cosine similarity sagittal (W={point_w})")
axes[2, 1].imshow(sagittal_img, cmap="gray")
axes[2, 1].plot(in_h, in_d, "r.", markersize=15)
axes[2, 1].set_title(f"Original sagittal (W={in_w})")

for row in axes:
    for ax in row:
        ax.axis("off")

fig.tight_layout()
plt.show()

# Upsample similarity map to input resolution for overlay
similarity_up = F.interpolate(
    torch.from_numpy(similarity_norm).unsqueeze(0).unsqueeze(0).float(),
    size=input_volume_np.shape,
    mode="trilinear",
    align_corners=False,
)[0, 0].numpy()

plt.imshow(coronal_sim, cmap="coolwarm")
plt.axis("off")
plt.show()

plt.imshow(coronal_img, cmap="gray")
plt.axis("off")
plt.show()

#%%
# --- Feature separability of a marked lesion ROI across input resolutions ---
#
# "Extremely fine" PCA maps look nice, but the real question for small tumors /
# cysts is: do the lesion's feature vectors form a cluster that is *distinct*
# from the surrounding normal tissue? A crisper map is only useful if it is also
# more discriminative. This cell answers that quantitatively:
#   1) run the backbone at several input resolutions (e.g. 1x and 2x),
#   2) take the mean feature of a small lesion ROI as a prototype,
#   3) score every voxel by cosine similarity to that prototype, and
#   4) measure how well that score separates lesion voxels from a shell of
#      adjacent normal tissue.
# Metrics per resolution:
#   AUC      ROC-AUC of similarity separating lesion vs. neighbouring tissue.
#            ~1.0 => lesion cleanly separable; ~0.5 => indistinguishable.
#   Fisher   (mean_les - mean_bg)^2 / (var_les + var_bg): class-separation ratio.
#   contrast mean_les_sim - mean_bg_sim (sign/size of the gap).
#   n_les    number of feature voxels the lesion covers (shows the resolution win).
#
# The two scales use the SAME content (one base volume, only trilinearly
# upsampled), so any change in separability is due to resolution alone.

# from sklearn.metrics import roc_auc_score
# from matplotlib.patches import Circle

# # ----- ROI config: all radii/centers in *base*-resolution voxels (D, H, W) -----
# sep_base_size = (256, 256, 256)      # reference "1x" input size (D, H, W), voxels
# sep_scales = [1.0, 1.0]              # input-resolution multipliers to compare
# sep_lesion_center = (250, 180, 180)  # lesion center in base voxels  <-- EDIT to the lesion
# sep_lesion_radius = 6                # lesion radius in base voxels
# sep_bg_inner = 10                    # inner radius of the normal-tissue shell
# sep_bg_outer = 22                    
# # outer radius of the normal-tissue shell



# def _sep_extract_vol_feats(vol_4d: torch.Tensor) -> torch.Tensor:
#     """Run the backbone on a (C, D, H, W) volume; return the (C, D', H', W') map."""
#     v = vol_4d.unsqueeze(0).cuda(non_blocking=True)
#     with torch.no_grad(), torch.cuda.amp.autocast(dtype=autocast_dtype):
#         out = model.get_intermediate_layers(
#             v, n=1, reshape=True, return_class_token=True,
#             return_extra_tokens=False, norm=True,
#         )
#     (vf, _) = out[0]
#     return vf.detach().float().cpu()[0]  # (C, D', H', W')


# def _sep_roi_masks(grid_shape):
#     """Lesion (sphere) and background-shell masks on a feature grid.

#     Distances are measured in *base* voxels (grid coords rescaled back to the
#     base frame), so the ROI covers the same physical region at every resolution.
#     """
#     df, hf, wf = grid_shape
#     # per-axis scale from base frame -> this feature grid
#     sz = (df / sep_base_size[0], hf / sep_base_size[1], wf / sep_base_size[2])
#     zc = sep_lesion_center[0] * sz[0]
#     yc = sep_lesion_center[1] * sz[1]
#     xc = sep_lesion_center[2] * sz[2]
#     z, y, x = np.ogrid[:df, :hf, :wf]
#     # rescale grid-voxel offsets back to base voxels so radii are comparable
#     dist_base = np.sqrt(
#         ((z - zc) / sz[0]) ** 2 + ((y - yc) / sz[1]) ** 2 + ((x - xc) / sz[2]) ** 2
#     )
#     lesion = dist_base <= sep_lesion_radius
#     background = (dist_base > sep_bg_inner) & (dist_base <= sep_bg_outer)
#     if not lesion.any():
#         # Lesion is sub-voxel at this resolution: fall back to the nearest voxel
#         # (this is itself the signal that 1x is too coarse for this lesion).
#         zi = int(np.clip(round(zc), 0, df - 1))
#         yi = int(np.clip(round(yc), 0, hf - 1))
#         xi = int(np.clip(round(xc), 0, wf - 1))
#         lesion[zi, yi, xi] = True
#     return lesion, background


# def _sep_draw_roi(ax, center_yx, r_lesion, r_bg_in, r_bg_out):
#     """Draw lesion (solid lime) and background-shell (dashed cyan) circles."""
#     cy, cx = center_yx
#     ax.add_patch(Circle((cx, cy), r_lesion, fill=False, edgecolor="lime", lw=1.5))
#     ax.add_patch(Circle((cx, cy), r_bg_in, fill=False, edgecolor="cyan", lw=1.0, ls="--"))
#     ax.add_patch(Circle((cx, cy), r_bg_out, fill=False, edgecolor="cyan", lw=1.0, ls="--"))


# # --- Build a canonical base volume (normalize + foreground-crop + resize) ---
# _sep_base_transform = make_inference_transform(
#     patch_size_hw=patch_size_hw,
#     patch_size_d=patch_size_d,
#     resize_spatial_size=sep_base_size,
# )
# _sep_base_vol = _sep_base_transform(volume_path)  # (C, D, H, W)
# if _sep_base_vol.ndim != 4:
#     raise RuntimeError(f"Expected base volume [C, D, H, W], got {tuple(_sep_base_vol.shape)}")
# _sep_base_shape = tuple(int(s) for s in _sep_base_vol.shape[1:])
# # fractional center (0-1) for mapping onto each resolution's input slice
# _sep_center_frac = tuple(c / s for c, s in zip(sep_lesion_center, _sep_base_shape))
# print(f"Base volume shape (D,H,W): {_sep_base_shape}; lesion center frac: "
#       f"({_sep_center_frac[0]:.3f}, {_sep_center_frac[1]:.3f}, {_sep_center_frac[2]:.3f})")

# # --- Run the sweep ---
# sep_results = []
# for scale in sep_scales:
#     target = tuple(max(int(round(d * scale)), 1) for d in _sep_base_shape)
#     vol_s = F.interpolate(
#         _sep_base_vol.unsqueeze(0), size=target, mode="trilinear", align_corners=False
#     )[0]
#     try:
#         feat = _sep_extract_vol_feats(vol_s)
#     except RuntimeError as exc:  # noqa: PERF203
#         if "out of memory" in str(exc).lower():
#             torch.cuda.empty_cache()
#             print(f"[scale {scale}x] OOM at input {target} -> skipping.")
#             continue
#         raise

#     _, df, hf, wf = feat.shape
#     lesion, background = _sep_roi_masks((df, hf, wf))

#     proto = feat[:, lesion].mean(dim=1)                    # (C,) lesion prototype
#     proto_n = F.normalize(proto, dim=0)
#     feat_n = F.normalize(feat, dim=0)
#     sim = (feat_n * proto_n[:, None, None, None]).sum(dim=0).numpy()  # (D',H',W')

#     les_scores = sim[lesion]
#     bg_scores = sim[background]
#     if les_scores.size and bg_scores.size:
#         labels = np.concatenate([np.ones(les_scores.size), np.zeros(bg_scores.size)])
#         scores = np.concatenate([les_scores, bg_scores])
#         auc = float(roc_auc_score(labels, scores))
#         fisher = float((les_scores.mean() - bg_scores.mean()) ** 2
#                        / (les_scores.var() + bg_scores.var() + 1e-8))
#         contrast = float(les_scores.mean() - bg_scores.mean())
#     else:
#         auc = fisher = contrast = float("nan")

#     sep_results.append({
#         "scale": scale, "target": target, "feat_grid": (df, hf, wf),
#         "n_les": int(lesion.sum()), "n_bg": int(background.sum()),
#         "auc": auc, "fisher": fisher, "contrast": contrast,
#         "sim": sim, "vol": vol_s[0].numpy(),
#     })
#     print(f"[scale {scale}x] input={target} feat_grid={(df, hf, wf)} "
#           f"n_les={int(lesion.sum())} n_bg={int(background.sum())} "
#           f"AUC={auc:.3f} Fisher={fisher:.3f} contrast={contrast:+.3f}")

# # --- Visualize: axial/coronal/sagittal through the lesion, input vs sim, per scale ---
# # Each triplet of orthogonal views (cut through the lesion center) is its own
# # figure with a single title. Lime circle = lesion ROI, dashed cyan = tissue shell.
# def _sep_show_triplet(panels, suptitle, *, sim=False):
#     fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
#     im = None
#     for ax, (name, sl, cyx, rr) in zip(axes, panels):
#         r_les, r_in, r_out = sep_lesion_radius * rr, sep_bg_inner * rr, sep_bg_outer * rr
#         if sim:
#             im = ax.imshow(sl, cmap="coolwarm", vmin=-1, vmax=1)
#         else:
#             ax.imshow(sl, cmap="gray")
#         _sep_draw_roi(ax, cyx, r_les, r_in, r_out)
#         ax.axis("off")
#     if sim and im is not None:
#         fig.colorbar(im, ax=axes.tolist(), fraction=0.02, pad=0.01, label="cos sim")
#     fig.suptitle(suptitle)
#     plt.show()


# if sep_results:
#     for r in sep_results:
#         td, th, tw = r["target"]
#         # lesion center in this input's voxel coords
#         in_d = int(np.clip(round(_sep_center_frac[0] * td), 0, td - 1))
#         in_h = int(np.clip(round(_sep_center_frac[1] * th), 0, th - 1))
#         in_w = int(np.clip(round(_sep_center_frac[2] * tw), 0, tw - 1))
#         # base-voxel -> this input's voxels, per axis (isotropic base -> per-view mean)
#         sd = td / _sep_base_shape[0]
#         sh = th / _sep_base_shape[1]
#         sw = tw / _sep_base_shape[2]

#         vol = r["vol"]
#         sim_up = F.interpolate(
#             torch.from_numpy(r["sim"])[None, None].float(),
#             size=r["target"], mode="trilinear", align_corners=False,
#         )[0, 0].numpy()

#         img_panels = [
#             ("axial",    vol[in_d, :, :], (in_h, in_w), 0.5 * (sh + sw)),
#             ("coronal",  vol[:, in_h, :], (in_d, in_w), 0.5 * (sd + sw)),
#             ("sagittal", vol[:, :, in_w], (in_d, in_h), 0.5 * (sd + sh)),
#         ]
#         sim_panels = [
#             ("axial",    sim_up[in_d, :, :], (in_h, in_w), 0.5 * (sh + sw)),
#             ("coronal",  sim_up[:, in_h, :], (in_d, in_w), 0.5 * (sd + sw)),
#             ("sagittal", sim_up[:, :, in_w], (in_d, in_h), 0.5 * (sd + sh)),
#         ]
#         _sep_show_triplet(img_panels, f"{r['scale']}x input  (axial | coronal | sagittal)")
#         _sep_show_triplet(
#             sim_panels,
#             f"{r['scale']}x similarity-to-lesion  |  AUC={r['auc']:.3f}  "
#             f"Fisher={r['fisher']:.2f}  n_les={r['n_les']}",
#             sim=True,
#         )

#     # --- Summary curves: separability vs. resolution ---
#     scales = [r["scale"] for r in sep_results]
#     fig, ax1 = plt.subplots(figsize=(6, 4))
#     ax1.plot(scales, [r["auc"] for r in sep_results], "o-", color="#4C78A8", label="AUC")
#     ax1.axhline(0.5, color="gray", ls=":", lw=1)
#     ax1.set_xlabel("input resolution (x base)")
#     ax1.set_ylabel("lesion-vs-tissue AUC", color="#4C78A8")
#     ax1.set_ylim(0.4, 1.02)
#     ax2 = ax1.twinx()
#     ax2.plot(scales, [r["fisher"] for r in sep_results], "s--", color="#E45756", label="Fisher")
#     ax2.set_ylabel("Fisher ratio", color="#E45756")
#     ax1.set_title("Lesion feature separability vs. input resolution")
#     fig.tight_layout()
#     plt.show()

#     print("\n=== Separability summary (higher = lesion better isolated) ===")
#     print(f"{'scale':>6} {'feat_grid':>16} {'n_les':>6} {'AUC':>7} {'Fisher':>8} {'contrast':>9}")
#     for r in sep_results:
#         print(f"{r['scale']:>5}x {str(r['feat_grid']):>16} {r['n_les']:>6} "
#               f"{r['auc']:>7.3f} {r['fisher']:>8.3f} {r['contrast']:>+9.3f}")
# else:
#     print("No resolutions completed (all skipped/OOM). Lower sep_base_size or sep_scales.")


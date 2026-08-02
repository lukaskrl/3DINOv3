"""Build a JSON datalist for 3D SSL training by scanning a directory of volumes.

The datalist is what `make_dataset_3d` (dinov3/data/loaders.py) feeds to MONAI. One
entry per volume:

    [{"shape":   [d0, d1, d2],          # spatial dims only, 4D time axis dropped
      "image":   "/abs/path/vol.nii.gz",
      "spacing": [s0, s1, s2],          # voxel size, same axis order as shape
      "dataset": "<group>",             # optional, see --group-depth
      "segmentation_dir": "/abs/path"   # optional, see --seg-subdir
     }, ...]

Who reads which field:
  * `shape`   — the `train.data_min_axis_size` filter drops volumes whose smallest
                spatial axis is at or below it, before any data is loaded.
  * `spacing` — `CropForegroundSwapSliceDims` orients the slice axis by finding the
                two near-equal in-plane spacings. It RAISES when all three differ,
                so such volumes are filtered out here by default (--keep-unorientable
                to keep them, at the cost of a dataloader crash at training time).
  * `dataset` — the grouping key for balanced sampling (`train.sampling_mode:
                balanced_sqrt`). The name must match `train.sampling_group_key`.
  * `segmentation_dir` — read by the segmentation task registry, not by SSL training.

Only headers are read (never voxel data), so scanning a large collection is cheap;
reads are spread over a process pool.

Tailor it to your layout with --pattern, --group-depth and --seg-subdir:

    # every volume below root, one group per top-level directory
    python dinov3/data/datasets/create_medical_json.py \
        --root $DATA_ROOT/my_corpus --output $DATA_ROOT/my_corpus.json

    # a flat directory of volumes, no grouping
    python dinov3/data/datasets/create_medical_json.py \
        --root $DATA_ROOT/flat --output $DATA_ROOT/flat.json \
        --pattern "*.nii.gz" --group-depth 0

    # <root>/<group>/images/<stem>_0000.nii.gz  paired with
    # <root>/<group>/segmentations/<stem>/
    python dinov3/data/datasets/create_medical_json.py \
        --root $DATA_ROOT/paired --output $DATA_ROOT/paired.json \
        --pattern "*/images/*.nii.gz" --seg-subdir segmentations
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib

try:
    import SimpleITK as sitk
    _SITK_AVAILABLE = True
except ImportError:
    _SITK_AVAILABLE = False

# Dataset roots are machine specific; override via the environment.
DATA_ROOT = os.environ.get("DATA_ROOT", "./data")

# Must match CropForegroundSwapSliceDims.get_permutation in dinov3/data/augmentations.py
SPACING_TOL = 1e-2

ITK_SUFFIXES = (".mhd", ".mha", ".nrrd")


def is_orientable(spacing) -> bool:
    """True iff two of the three spacings are near-equal (the in-plane pair).

    Mirrors CropForegroundSwapSliceDims.get_permutation, which returns None and
    raises when no pair matches, so such volumes must be filtered out here.
    """
    s0, s1, s2 = spacing[0], spacing[1], spacing[2]
    return (
        abs(s0 - s1) < SPACING_TOL
        or abs(s0 - s2) < SPACING_TOL
        or abs(s1 - s2) < SPACING_TOL
    )


def read_header(path: str):
    """(shape, spacing) from the file header alone, as (d0, d1, d2) triples."""
    if path.endswith(ITK_SUFFIXES):
        if not _SITK_AVAILABLE:
            raise RuntimeError(f"SimpleITK required to read {os.path.splitext(path)[1]} files")
        img = sitk.ReadImage(path)
        # SimpleITK reports (W, H, D); reverse it to match nibabel's axis order
        return list(reversed(img.GetSize())), list(reversed(img.GetSpacing()))

    img = nib.load(path)
    zooms = img.header.get_zooms()
    return list(img.shape), [float(z) for z in zooms]


def probe(path: str):
    """('ok', path, shape, spacing) or ('skip'|'error', path, reason).

    Runs in a worker process, so it returns tuples rather than raising.
    """
    try:
        shape, spacing = read_header(path)
        if len(shape) < 3:
            return ("skip", path, f"not 3D (shape={tuple(shape)})")
        shape = [int(v) for v in shape[:3]]      # drop the time axis of 4D series
        if min(shape) <= 1:
            return ("skip", path, f"degenerate spatial shape ({tuple(shape)})")
        if len(spacing) < 3:
            return ("skip", path, f"missing spacing (zooms={tuple(spacing)})")
        return ("ok", path, shape, [float(s) for s in spacing[:3]])
    except Exception as e:                        # corrupt file, unreadable header, ...
        return ("error", path, repr(e))


def group_of(path: str, root: str, depth: int):
    """Path components 1..depth below root, joined — or None when depth is 0.

    depth=1 on <root>/<collection>/<case>/vol.nii.gz gives "<collection>".
    """
    if depth <= 0:
        return None
    parts = Path(path).relative_to(root).parts[:-1]      # directories only
    return "/".join(parts[:depth]) if parts else None


def stem_of(path: str, strip_suffix: str) -> str:
    """Filename with its extension and an optional trailing suffix removed."""
    name = Path(path).name
    for ext in (".nii.gz", *ITK_SUFFIXES, ".nii"):
        if name.endswith(ext):
            name = name[: -len(ext)]
            break
    else:
        name = os.path.splitext(name)[0]
    if strip_suffix and name.endswith(strip_suffix):
        name = name[: -len(strip_suffix)]
    return name


def find_segmentation(path: str, seg_subdir: str, strip_suffix: str):
    """Locate a label for one image, in a directory that is a SIBLING of its own.

    For <...>/<images>/<stem>_0000.nii.gz and --seg-subdir <segs>, this looks in
    <...>/<segs>/ for either a directory named <stem> (returned as
    "segmentation_dir", the form the segmentation task registry reads) or a single
    file starting with <stem> (returned as "label"). Returns {} when neither exists.
    """
    seg_root = Path(path).parent.parent / seg_subdir
    if not seg_root.is_dir():
        return {}
    stem = stem_of(path, strip_suffix)
    as_dir = seg_root / stem
    if as_dir.is_dir():
        return {"segmentation_dir": str(as_dir)}
    for ext in (".nii.gz", ".nii", *ITK_SUFFIXES):
        as_file = seg_root / f"{stem}{ext}"
        if as_file.is_file():
            return {"label": str(as_file)}
    return {}


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="directory to scan")
    ap.add_argument("--output", required=True, help="datalist JSON to write")
    ap.add_argument("--pattern", default="**/*.nii.gz",
                    help="glob relative to --root; '**' recurses (default: %(default)s)")
    ap.add_argument("--group-depth", type=int, default=1,
                    help="path components below --root to use as the group key "
                         "(0 = no group field; default: %(default)s)")
    ap.add_argument("--group-key", default="dataset",
                    help="name of the group field; must match train.sampling_group_key "
                         "(default: %(default)s)")
    ap.add_argument("--seg-subdir", default=None,
                    help="sibling directory holding labels, e.g. 'segmentations' "
                         "(default: no label lookup)")
    ap.add_argument("--seg-strip-suffix", default="_0000",
                    help="suffix stripped from the image stem before matching a label "
                         "(default: %(default)s)")
    ap.add_argument("--min-axis-size", type=int, default=0,
                    help="drop volumes whose smallest spatial axis is <= this. Training "
                         "applies train.data_min_axis_size again at load time")
    ap.add_argument("--keep-unorientable", action="store_true",
                    help="keep volumes whose three spacings are all distinct (they will "
                         "crash CropForegroundSwapSliceDims at training time)")
    ap.add_argument("--workers", type=int, default=os.cpu_count(),
                    help="header-reading processes (default: all cores)")
    args = ap.parse_args()

    root = str(Path(args.root).resolve())
    print(f"Scanning {root} for '{args.pattern}' ...")
    # sorted: the datalist order feeds downstream splits, so keep it deterministic
    paths = sorted(str(p) for p in Path(root).glob(args.pattern) if p.is_file())
    if not paths:
        raise SystemExit(f"no files matched '{args.pattern}' under {root}")
    print(f"Found {len(paths)} files; reading headers with {args.workers} workers ...")

    samples, skipped = [], []
    n_error = n_skip = n_unorientable = n_small = 0
    total = len(paths)

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, result in enumerate(ex.map(probe, paths, chunksize=64), 1):
            status = result[0]
            if status == "ok":
                _, path, shape, spacing = result
                if min(shape) <= args.min_axis_size:
                    n_small += 1
                    skipped.append({"image": path, "reason": f"smallest axis {min(shape)}"})
                elif not args.keep_unorientable and not is_orientable(spacing):
                    n_unorientable += 1
                    skipped.append({"image": path, "reason": f"unorientable spacing {spacing}"})
                else:
                    entry = {"shape": shape, "image": path, "spacing": spacing}
                    group = group_of(path, root, args.group_depth)
                    if group:
                        entry[args.group_key] = group
                    if args.seg_subdir:
                        entry.update(find_segmentation(path, args.seg_subdir,
                                                       args.seg_strip_suffix))
                    samples.append(entry)
            else:
                n_skip += status == "skip"
                n_error += status == "error"
                skipped.append({"image": result[1], "reason": result[2]})

            if i % 10000 == 0 or i == total:
                print(f"  {i}/{total}  kept={len(samples)}  small={n_small}  "
                      f"unorientable={n_unorientable}  skip={n_skip}  error={n_error}",
                      flush=True)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(samples, f, indent=2)

    print(f"\nSaved {len(samples)} samples -> {args.output}")
    if args.group_depth > 0:
        groups = sorted({s[args.group_key] for s in samples if args.group_key in s})
        print(f"{len(groups)} group(s) under '{args.group_key}': "
              f"{', '.join(groups[:8])}{' ...' if len(groups) > 8 else ''}")
    if args.seg_subdir:
        n_seg = sum("segmentation_dir" in s or "label" in s for s in samples)
        print(f"{n_seg}/{len(samples)} samples paired with a label")
    if skipped:
        skipped_path = os.path.splitext(args.output)[0] + "_skipped.json"
        with open(skipped_path, "w") as f:
            json.dump(skipped, f, indent=2)
        print(f"Skipped {len(skipped)} files ({n_small} too small, {n_unorientable} "
              f"unorientable, {n_skip} non-3D/degenerate, {n_error} read errors) "
              f"-> {skipped_path}")


if __name__ == "__main__":
    main()

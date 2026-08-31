#!/usr/bin/env python3
"""
Preprocess Zhang_Lingfeng_2022_PPMR_Dataset:
- Unzip the dataset
- Combine coronal JPG slices into NIfTI volumes (RAS orientation)
- Create Task_5 with preprocessed/ and labels/ subfolders
- Label 0 for controls (PMGControlsEditedDec2021), 1 for cases (PMGstudycaseslabelled)
- For controls, each subject folder contains multiple distinct control
  subjects in subfolders (control1, control2, control3 are different people,
  not repeat scans). We take only ONE subfolder per main control folder so
  that the final dataset has a 50/50 case/control split. Among the available
  subfolders we prefer the most recent one whose JPEG matrix matches a
  thesis-documented native size (260Ã—320 Skyra or 512Ã—512 Cigna), falling
  back to the most recent valid subfolder otherwise. This is our own
  convention for this project, not the authors' selection.

Acquisition parameters (Table 5.3, Zhang 2022):
  3T Skyra:      native matrix 260Ã—320 (WÃ—H in PIL), FOV 200Ã—230 mm (LRÃ—SI)
  1.5T Cigna GE: native matrix 512Ã—512 (WÃ—H in PIL), FOV 220Ã—270 mm (LRÃ—SI)
  Both scanners: slice thickness 1.2 mm

Scanner assignment for cases (per direct correspondence with the authors):
  Skyra cases: 9, 12, 13, 14, 16, 17, 20, 22, 28, 29, 34
               sequence coronal T1 3D MPRAGE, 1.2 mm isotropic
  Cigna cases: 2, 3, 4, 5, 6, 8, 10, 18, 19, 23, 30, 31, 33
               sequence coronal T1 FSPGR BRAVO, 1.2 mm isotropic
  For cases NOT in either list, scanner is inferred from JPEG aspect ratio.
  For controls, scanner is always inferred from JPEG aspect ratio.

Note on isotropy: although acquisition is nominally 1.2 mm isotropic, the
JPEGs on disk are at the reconstructed/display matrix (260Ã—320 / 512Ã—512),
which gives sub-millimetre in-plane spacing once mapped to the documented
FOVs. We therefore keep FOV/native_matrix for in-plane voxel sizes (these
match what is actually present on disk) and use the scanner default vox_ap
unless overridden in AP_OVERRIDES below for subjects whose exported AP
spacing was determined empirically (combined SynthStrip + SynthSeg QC) to
differ.

Resolution strategy:
  The PACS exports JPEGs at arbitrary display resolutions (e.g. sub28 cases
  are 1508Ã—1727 px with jfif_unit=0, i.e. no physical pixel size encoded).
  The only reliable approach is to resize every slice to the scanner's NATIVE
  reconstructed matrix before stacking. This gives all subjects consistent,
  physically correct voxel sizes:
    Skyra:  vox_lr = 200/260 = 0.769 mm,  vox_si = 230/320 = 0.719 mm
    Cigna:  vox_lr = 220/512 = 0.430 mm,  vox_si = 270/512 = 0.527 mm

Filename conventions:
  Controls: 14control3_cor_0_044.jpg  â†’ sort key = last number (044)
  Cases:    14cor_1_100_1.jpg         â†’ sort key = second-to-last (100);

Logging:
  Quiet by default â€” one line per subject plus warnings/errors.
  --verbose  adds dataset-discovery and configuration messages.
  --debug    adds per-step internals (scanner detection, marker removal,
             slice resize messages, dedup/exclusion counts, etc).
"""

import argparse
import json
import logging
import os
import zipfile
import glob
import re
from pathlib import Path

import numpy as np
from PIL import Image
import nibabel as nib
from scipy.ndimage import binary_dilation


log = logging.getLogger("preprocess")


# ---------------------------------------------------------------------------
# Scanner native acquisition parameters (Table 5.3, Zhang 2022 thesis)
# native_w = cols = LR direction, native_h = rows = SI direction
# ---------------------------------------------------------------------------
SKYRA = dict(native_w=260, native_h=320, fov_lr=200.0, fov_si=230.0,
             vox_lr=200.0/260, vox_si=230.0/320, vox_ap=1.2)
CIGNA = dict(native_w=512, native_h=512, fov_lr=220.0, fov_si=270.0,
             vox_lr=220.0/512, vox_si=270.0/512, vox_ap=0.85)

# ---------------------------------------------------------------------------
# Author-provided scanner assignment for cases (label 1).
# Per direct correspondence with the dataset authors.
# Keys are the orig_id strings (folder-name prefixes, e.g. "9" for "9cor_1").
# ---------------------------------------------------------------------------
SKYRA_CASES = {'9', '12', '13', '14', '16', '17', '20', '22', '28', '29', '34'}
CIGNA_CASES = {'2', '3', '4', '5', '6', '8', '10', '18', '19', '23', '30', '31', '33'}

# ---------------------------------------------------------------------------
# Per-subject AP voxel size overrides (mm).
# Some subjects were exported with a different effective slice spacing than
# the scanner default. Determined by combined SynthStrip + SynthSeg QC:
# brain volume from SynthStrip and per-structure shape ratios from SynthSeg
# were used to identify subjects whose AP spacing differed from default and
# to choose the value that brought structure shapes into the cohort range.
# Key: (label, orig_id) where label 0=control, 1=case, and orig_id matches
# the raw folder name prefix (e.g. "10" for 10control3 or 10cor_1).
# ---------------------------------------------------------------------------
AP_OVERRIDES = {
    # Controls (folder name of the specific control subject)
    '23control3': 1.2, '28control2': 1.2, '30control3': 1.2, '31control3': 1.2,
    '4control3':  1.2, '2control3':  1.2, '9control3':  1.2, '18control3': 1.2,
    # Cases
    '19cor_1': 0.7,  '10cor_1': 0.7,  '3cor_1': 0.7,   '8cor_1': 0.75,
    '4cor_1':  0.85, '5cor_1':  1.0,  '30cor_1': 1.2,  '23cor_1': 1.2,
    '6cor_1':  1.2,  '18cor_1': 1.2,  '2cor_1':  1.2,  '31cor_1': 1.2,
}

# ---------------------------------------------------------------------------
# Per-subject file exclusions.
#
# EMPTY, deliberately. The previous build dropped 14 `_2`-suffixed files from
# case 30 as "duplicate-position label-2 slices". They are not duplicates:
# measured over all 24 case folders there is **not one** repeated slice index,
# so `dedup_by_slice_idx` was a no-op that only ever deleted real data. The
# trailing digit is a slice-content code (3 = noise/air, 2 = face/orbit/vertex,
# 1 = central cerebrum), verified by rendering case 14 -- not a duplicate marker
# and not a polymicrogyria label. Dropping those 14 slices is why the old
# sub_40 had the smallest anterior-posterior extent of any case.
#
# `build_subjects` asserts the no-duplicates property rather than trusting this
# comment.
# ---------------------------------------------------------------------------
FILE_EXCLUSIONS = {}

# Burned-in annotation removal
# PACS burns orientation markers ("R", "L") into JPEG slices at moderate-to-high
# intensity. The marker is static: same position, same intensity on every slice.
# Detection uses three criteria:
#   1. Intensity >= MARKER_THRESH on >= MARKER_SLICE_FRAC of slices
#   2. Low variance across slices (marker is constant; brain tissue varies)
#   3. Always non-zero across slices (marker never disappears)
MARKER_THRESH = 55        # intensity threshold for marker pixels
MARKER_SLICE_FRAC = 0.90  # pixel must be >= thresh on 90%+ of slices
MARKER_MAX_STD = 3.0      # max std-dev across slices (marker is near-constant)


def build_marker_mask(arrays):
    """
    Build a 2D boolean mask of burned-in marker pixels.

    A pixel is flagged as marker if:
      - intensity >= MARKER_THRESH on at least 90% of slices
      - standard deviation across slices is low (<= MARKER_MAX_STD)
      - minimum intensity across slices >= 20 (always "on")
    The detected mask is then dilated by a few pixels to catch
    marker edges affected by JPEG compression / anti-aliasing.
    """
    stack = np.stack(arrays, axis=0)                        # (n_slices, H, W)
    bright_count = np.sum(stack >= MARKER_THRESH, axis=0)   # (H, W)
    min_count = max(1, int(len(arrays) * MARKER_SLICE_FRAC))

    # Criterion 1: consistently above threshold
    bright_mask = bright_count >= min_count

    # Criterion 2: low variance (static overlay vs changing anatomy)
    std_map = np.std(stack, axis=0)                         # (H, W)
    low_var_mask = std_map <= MARKER_MAX_STD

    # Criterion 3: always non-zero (marker never disappears)
    min_map = np.min(stack, axis=0)
    always_on_mask = min_map >= 20

    # All three criteria
    core_mask = bright_mask & low_var_mask & always_on_mask

    # Dilate to catch anti-aliased edges around the marker
    mask = binary_dilation(core_mask, iterations=2)

    return mask


def remove_burned_annotations(arrays):
    """
    Detect and zero out burned-in PACS annotation pixels across all slices.
    Modifies arrays in-place.
    """
    mask = build_marker_mask(arrays)
    n_pixels = np.sum(mask)
    if n_pixels > 0:
        log.debug("  Marker removal: zeroing %d pixels (%.2f%% of slice)",
                  n_pixels, n_pixels / mask.size * 100)
        for arr in arrays:
            arr[mask] = 0

# Montage detection thresholds
MIN_SLICES = 5      # real scans have 100+ slices; montage screenshots have 1-3
MAX_SLICE_PX = 4096 # hard upper bound; anything above this is surely not a single MRI slice


def extract_zip(zip_path, extract_to="."):
    """
    Extract zip and return the list of top-level entries it created in
    extract_to. Used so cleanup can remove exactly what was added.
    """
    log.info("Extracting %s ...", zip_path)
    before = set(os.listdir(extract_to))
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_to)
    after = set(os.listdir(extract_to))
    new_entries = sorted(after - before)
    log.info("Extraction complete (%d new top-level %s).",
             len(new_entries),
             "entry" if len(new_entries) == 1 else "entries")
    return new_entries


def get_sorted_slices(folder):
    """Return the folder's JPEG paths in anterior-posterior slice order.

    Controls: `14control3_cor_0_044.jpg` -> tokens [.., 0, 44]; the 0 is the
    class digit and 44 is the slice index, so the key is the LAST number.
    Cases:    `14cor_1_100_1.jpg`        -> tokens [.., 100, 1]; 100 is the slice
    index and the trailing 1 is a slice-content code, so the key is the
    SECOND-TO-LAST number.

    Sorting by (second-to-last, last) gets both right: for controls the
    second-to-last is always 0 so the tie breaks on the real index.

    The trailing digit on case files is *not* a duplicate marker and *not* a
    polymicrogyria label. Sorted by slice it reads 3..3 2..2 1..1 2..2 3..3, and
    rendering case 14 shows 3 = noise/air, 2 = face/orbit/vertex, 1 = central
    cerebrum. There is therefore no de-duplication to do here, and no free
    slice-level supervision to harvest; `assert_no_duplicate_slices` checks the
    first half of that claim on every run.
    """
    jpgs = glob.glob(os.path.join(folder, "*.jpg"))
    if not jpgs:
        return []

    def slice_key(path):
        nums = re.findall(r"(\d+)", os.path.basename(path))
        return (int(nums[-2]), int(nums[-1]))

    return sorted(jpgs, key=slice_key)


def identify_scanner_by_aspect(sample_path):
    """
    Identify scanner from JPEG aspect ratio H/W (invariant to PACS scaling).
      H/W < 1.08  â†’ Cigna (square native matrix 512Ã—512)
      H/W >= 1.08 â†’ Skyra (portrait native matrix 320Ã—260, ratio=1.231)
    Returns (scanner_dict, aspect_ratio).
    """
    w, h = Image.open(sample_path).size
    aspect = h / w
    if aspect < 1.08:
        return CIGNA, aspect
    else:
        return SKYRA, aspect


def identify_scanner(sample_path, label, orig_id):
    """
    Pick scanner. For cases listed by the authors, use that assignment.
    Otherwise fall back to JPEG aspect ratio. Logs a warning whenever the
    author-provided assignment disagrees with the aspect-ratio guess.

    Returns (scanner_dict, aspect_ratio, source) where source is one of
    'authors', 'aspect', or 'aspect (case not in author list)'.
    """
    aspect_scanner, aspect = identify_scanner_by_aspect(sample_path)

    if label == 1:  # cases
        if orig_id in SKYRA_CASES:
            chosen = SKYRA
            if chosen is not aspect_scanner:
                log.debug("author list says Skyra for case %s, aspect "
                          "H/W=%.3f suggested Cigna; using authors'",
                          orig_id, aspect)
            return chosen, aspect, 'authors'
        if orig_id in CIGNA_CASES:
            chosen = CIGNA
            if chosen is not aspect_scanner:
                log.debug("author list says Cigna for case %s, aspect "
                          "H/W=%.3f suggested Skyra; using authors'",
                          orig_id, aspect)
            return chosen, aspect, 'authors'
        # Case not in either author list â€” fall back to aspect ratio.
        log.warning("case %s is not in the author-provided Skyra/Cigna lists; "
                    "falling back to aspect-ratio detection", orig_id)
        return aspect_scanner, aspect, 'aspect (case not in author list)'

    # Controls: aspect ratio only (no author list provided).
    return aspect_scanner, aspect, 'aspect'


def slices_to_nifti(slice_paths, output_path, label, orig_id, vox_ap_override=None):
    """
    Stack coronal JPG slices into a 3D NIfTI volume in RAS orientation.

    All slices are resized to the scanner's NATIVE acquisition matrix before
    stacking. This ensures consistent, physically correct voxel sizes regardless
    of what resolution the PACS chose to export at.

    If vox_ap_override is provided, it replaces the scanner's default vox_ap
    (for subjects with non-standard slice spacing).

    Input layout (coronal JPEG, confirmed by Figure 5.4, thesis):
      rows (H) â†’ Superiorâ†’Inferior  (top of image = superior)
      cols (W) â†’ Leftâ†’Right
      slice order â†’ Anteriorâ†’Posterior (ascending index)

    Stack shape: (H, W, n_slices) = (SI, LR, AP)
    Transpose (1,2,0) â†’ (W, n_slices, H) = (LR, AP, SI)
    Flip axis 1 (AP): make Anterior the positive direction (RAS)
    Flip axis 2 (SI): make Superior the positive direction (RAS)
    Affine: diag([vox_lr, vox_ap, vox_si, 1])

    Returns a one-line summary string for the caller to log at INFO level.
    """
    scanner, aspect, source = identify_scanner(slice_paths[0], label, orig_id)
    native_w = scanner["native_w"]
    native_h = scanner["native_h"]
    vox_lr   = scanner["vox_lr"]
    vox_si   = scanner["vox_si"]
    vox_ap   = vox_ap_override if vox_ap_override is not None else scanner["vox_ap"]

    scanner_name = 'Cigna 1.5T' if scanner is CIGNA else 'Skyra 3T'
    override_note = f" [OVERRIDE {vox_ap:.3f}mm]" if vox_ap_override is not None else ""

    # Check whether the input JPEG matrix size matches the thesis-documented
    # native acquisition matrix (Table 5.3, Zhang 2022):
    #   Skyra 3T      â†’ 260Ã—320 (WÃ—H)
    #   Cigna GE 1.5T â†’ 512Ã—512 (WÃ—H)
    # PACS exports often differ from native (e.g. sub28 is 1508Ã—1727), in
    # which case slices get resized to native before stacking.
    in_w, in_h = Image.open(slice_paths[0]).size
    if (in_w, in_h) == (native_w, native_h):
        log.debug("  Scanner: %s [%s] (H/W=%.3f), input %dÃ—%dpx â€” MATCHES "
                  "thesis native %dÃ—%d%s",
                  scanner_name, source, aspect, in_w, in_h,
                  native_w, native_h, override_note)
    else:
        log.debug("  Scanner: %s [%s] (H/W=%.3f), input %dÃ—%dpx â€” DOES NOT "
                  "match thesis native %dÃ—%d, will resize%s",
                  scanner_name, source, aspect, in_w, in_h,
                  native_w, native_h, override_note)
    log.debug("  Vox: LR=%.4f mm  AP=%.4f mm  SI=%.4f mm",
              vox_lr, vox_ap, vox_si)

    arrays = []
    for p in slice_paths:
        try:
            img = Image.open(p).convert("L")
            if img.size != (native_w, native_h):
                img = img.resize((native_w, native_h), Image.LANCZOS)
            arrays.append(np.array(img, dtype=np.float32))
        except Exception as e:
            log.warning("skipping %s: %s", os.path.basename(p), e)

    if not arrays:
        raise RuntimeError("No valid slices loaded.")

    # Remove burned-in PACS markers (e.g. "R") across all slices (in-place)
    remove_burned_annotations(arrays)

    # Stack â†’ (SI, LR, AP), transpose â†’ (LR, AP, SI)
    volume = np.stack(arrays, axis=-1)           # (native_h, native_w, n_slices)
    volume = np.transpose(volume, (1, 2, 0))     # (native_w, n_slices, native_h)

    # Flip to RAS
    volume = np.flip(volume, axis=1)             # AP: anterior-first â†’ flip to A+
    volume = np.flip(volume, axis=2)             # SI: superior-at-top â†’ flip to S+
    volume = np.ascontiguousarray(volume)

    log.debug("  Volume (LR, AP, SI): (%d, %d, %d)  â†’ %.1f Ã— %.1f Ã— %.1f mm",
              native_w, len(arrays), native_h,
              native_w*vox_lr, len(arrays)*vox_ap, native_h*vox_si)

    affine = np.diag([vox_lr, vox_ap, vox_si, 1.0])
    nii = nib.Nifti1Image(volume, affine)
    nii.header.set_zooms((vox_lr, vox_ap, vox_si))
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    nib.save(nii, output_path)

    # Concise per-subject summary for INFO level
    return (f"{scanner_name} {len(arrays)} slices "
            f"vox={vox_lr:.2f}Ã—{vox_ap:.2f}Ã—{vox_si:.2f}mm{override_note}")


def is_raw_slice_folder(folder_path):
    """True if folder looks like a real scan (>= MIN_SLICES JPEGs, none absurdly large)."""
    jpgs = glob.glob(os.path.join(folder_path, "*.jpg"))
    if len(jpgs) < MIN_SLICES:
        return False
    for p in jpgs[:3] + jpgs[-2:]:
        try:
            if max(Image.open(p).size) > MAX_SLICE_PX:
                return False
        except Exception:
            return False
    return True


def build_subjects(group_dir, label):
    """Collect every usable scan folder under `group_dir`.

    Returns a list of dicts with `orig_id`, `folder` (the source subfolder name,
    which is the key into AP_OVERRIDES), `path`, `label` and `group`.

    **This takes all three controls per folder, not one.** The previous build
    kept a single control subfolder so the finished set would be 50/50, which
    discarded 48 of the 72 available control subjects -- two thirds of the
    negative class -- for a class-balance property that AUROC does not reward
    and that the official 92-case set (23 cases + 69 controls, 3 per case) does
    not have. `control1/2/3` under one folder are three different people, age-
    and sex-matched to that folder's case, not repeat scans.

    `group` is the numeric folder id, shared by a case and its three matched
    controls. Cross-validation must split on it: a control matched to a case on
    age, sex and scanner leaks that case if the two land on opposite sides.
    """
    results = []
    if not os.path.isdir(group_dir):
        log.warning("%s not found, skipping.", group_dir)
        return results

    for subj_name in sorted(os.listdir(group_dir), key=_numeric_key):
        subj_path = os.path.join(group_dir, subj_name)
        if not os.path.isdir(subj_path):
            continue
        subfolders = sorted(d for d in os.listdir(subj_path)
                            if os.path.isdir(os.path.join(subj_path, d)))
        valid = [d for d in subfolders
                 if is_raw_slice_folder(os.path.join(subj_path, d))]
        if not valid:
            log.warning("no valid scan for '%s' (%s) -- subfolders: %s", subj_name,
                        'controls' if label == 0 else 'cases', subfolders or 'none')
            continue
        for d in valid:
            results.append(dict(orig_id=extract_orig_id(subj_name), folder=d,
                                path=os.path.join(subj_path, d), label=label,
                                group=extract_orig_id(subj_name)))
    return results


def _numeric_key(name):
    m = re.match(r"(\d+)", name)
    return (int(m.group(1)) if m else 10**9, name)


def assert_no_duplicate_slices(subjects):
    """Fail loudly if any folder holds two files at the same slice index.

    The old `dedup_by_slice_idx` path and the `FILE_EXCLUSIONS` entry for case 30
    both assumed duplicates existed. They do not, and acting on the assumption
    silently deleted 14 real slices. Checked rather than commented.
    """
    bad = []
    for s in subjects:
        seen = {}
        for path in glob.glob(os.path.join(s["path"], "*.jpg")):
            nums = re.findall(r"(\d+)", os.path.basename(path))
            key = int(nums[-2]) if s["label"] == 1 else int(nums[-1])
            seen.setdefault(key, []).append(os.path.basename(path))
        dups = {k: v for k, v in seen.items() if len(v) > 1}
        if dups:
            bad.append((s["folder"], dups))
    if bad:
        for folder, dups in bad:
            log.error("duplicate slice indices in %s: %s", folder, list(dups)[:5])
        raise AssertionError(f"{len(bad)} folder(s) contain duplicate slice indices")
    log.info("verified: no duplicate slice indices in any of %d folders", len(subjects))


def extract_orig_id(subj_name):
    """
    Extract the numeric prefix used as orig_id from a subject folder name.
    Folder names are like '14control' or '14cor_1' â€” orig_id is the leading
    digit run, '14' in both examples.
    """
    m = re.match(r"(\d+)", subj_name)
    return m.group(1) if m else subj_name


def setup_logging(verbose: bool, debug: bool):
    """
    Quiet by default: WARNING+ only. --verbose adds INFO. --debug adds DEBUG.
    """
    if debug:
        level = logging.DEBUG
    elif verbose:
        level = logging.INFO
    else:
        level = logging.WARNING
    logging.basicConfig(level=level, format="%(message)s")


def main():
    parser = argparse.ArgumentParser(
        description="Reconstruct the PPMR JPEG exports into NIfTI volumes (Task 5)."
    )
    parser.add_argument("--root", default=str(Path.home() / "data" / "FOMO300K-eval"),
                        help="directory holding the extracted PPMR/ tree and Task_5/ output")
    parser.add_argument("--out", default=None, help="output Task dir (default <root>/Task_5)")
    parser.add_argument("--ap-overrides", action="store_true",
                        help="apply the QC-derived per-subject AP slice spacings. "
                             "OFF by default: the QC covered 50%% of cases but only "
                             "15%% of controls, so the correction is itself "
                             "class-correlated (AUROC 0.675) and leaves a "
                             "through-plane sharpness signature at 0.649.")
    parser.add_argument("--verbose", "-v", action="store_true")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    setup_logging(args.verbose or True, args.debug)

    root = Path(args.root)
    task_dir = Path(args.out) if args.out else root / "Task_5"

    ppmr_root = None
    for cand in root.rglob("PMGstudycaseslabelled"):
        ppmr_root = cand.parent
        break
    if ppmr_root is None:
        log.error("could not find PMGstudycaseslabelled under %s (unzip the dataset first)", root)
        return 1
    log.info("source: %s", ppmr_root)

    subjects = (build_subjects(str(ppmr_root / "PMGControlsEditedDec2021"), label=0) +
                build_subjects(str(ppmr_root / "PMGstudycaseslabelled"), label=1))
    n_ctrl = sum(1 for s in subjects if s["label"] == 0)
    n_case = sum(1 for s in subjects if s["label"] == 1)
    log.info("found %d controls + %d cases = %d subjects in %d groups",
             n_ctrl, n_case, len(subjects), len({s["group"] for s in subjects}))
    assert_no_duplicate_slices(subjects)

    (task_dir / "preprocessed").mkdir(parents=True, exist_ok=True)
    (task_dir / "labels").mkdir(parents=True, exist_ok=True)

    # Cases first, then controls, each in numeric group order, so the numbering
    # is stable if the source is re-extracted. The manifest is the source of
    # truth for label/group -- never infer either from the sub id.
    subjects.sort(key=lambda s: (-s["label"], int(s["group"]), s["folder"]))
    pad = max(2, len(str(len(subjects))))
    manifest = {}

    for idx, s in enumerate(subjects, start=1):
        sub = f"sub_{idx:0{pad}d}"
        slices = get_sorted_slices(s["path"])
        if not slices:
            log.warning("no slices for %s (%s), skipping", sub, s["folder"])
            continue
        nii_path = task_dir / "preprocessed" / sub / "ses_01" / "t1.nii.gz"
        lab_path = task_dir / "labels" / sub / "ses_01" / "labels.txt"
        vox_ap_override = AP_OVERRIDES.get(s["folder"]) if args.ap_overrides else None
        summary = slices_to_nifti(slices, str(nii_path), label=s["label"],
                                  orig_id=s["orig_id"], vox_ap_override=vox_ap_override)
        lab_path.parent.mkdir(parents=True, exist_ok=True)
        lab_path.write_text(f"{s['label']}\n")
        manifest[sub] = dict(label=s["label"], group=s["group"], folder=s["folder"],
                             orig_id=s["orig_id"], n_slices=len(slices),
                             ap_override=vox_ap_override, source=s["path"])
        log.info("[%s] %-4s group=%-3s %-14s %s", sub,
                 "case" if s["label"] else "ctrl", s["group"], s["folder"], summary)

    (task_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    n_over = sum(1 for v in manifest.values() if v["ap_override"] is not None)
    log.info("wrote %d subjects to %s", len(manifest), task_dir)
    log.info("manifest: %s", task_dir / "manifest.json")
    log.warning("AP slice spacing is QC-derived for only %d of %d subjects; the rest "
                "use the scanner default. The anterior-posterior extent of the control "
                "exports is truncated, so it cannot be calibrated from anatomy -- train "
                "with anterior-posterior scale augmentation and treat the overrides as "
                "an A/B arm.", n_over, len(manifest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

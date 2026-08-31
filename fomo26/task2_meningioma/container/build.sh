#!/usr/bin/env bash
# Build the FOMO26 Task 2 submission container.
#
#   fomo26/task2_meningioma/container/build.sh work_dir/fomo26_task2/methods_v1 [out.sif]
#
# Must run from the REPO ROOT: Apptainer's %files paths are relative to the
# build context, and the container needs both fomo26/ and dinov3/.
set -euo pipefail

RUN_DIR="${1:?usage: build.sh <cv_run_dir> [out.sif]}"
OUT="${2:-task2_meningioma.sif}"
HERE="fomo26/task2_meningioma/container"

if [[ ! -d dinov3 || ! -d fomo26 ]]; then
    echo "error: run this from the repository root" >&2; exit 1
fi

echo ">> packaging model from ${RUN_DIR}"
PYTHONPATH=. ./env/bin/python "${HERE}/package.py" --run_dir "${RUN_DIR}" "${@:3}"

echo ">> building ${OUT}"
# --arch amd64 is required by the challenge: the evaluation hosts are x86.
apptainer build --fakeroot "${OUT}" "${HERE}/Apptainer.def" --arch amd64

cat <<EOF

Built ${OUT}

Next:
  1. Validate (the segmentation check is stricter than task 1's -- it asserts the
     mask shape matches the input AND that np.unique(mask) == [0, 1]):
        git clone https://github.com/fomo25/container-validator
        python container-validator/main.py --task task2 \\
            --container ${OUT} --data-dir <fake_data> --output-dir out/
  2. Time it: must finish within 120 s/case on one H100.
     Measured on an A6000: 29 s (5-fold, overlap 0.5) / 65 s (with flip TTA).
  3. Upload to your Synapse project, then File Tools -> Submit File to Challenge.
     REMEMBER: submit as a TEAM, never as an individual (individual = auto-INVALID).
     Only 3 valid submissions per task per track.
EOF

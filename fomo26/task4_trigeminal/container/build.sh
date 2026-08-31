#!/usr/bin/env bash
# Build the FOMO26 Task 4 submission container.
#
#   fomo26/task4_trigeminal/container/build.sh work_dir/fomo26_task4/methods_v1 [out.sif]
#
# Must run from the REPO ROOT: Apptainer's %files paths are relative to the build
# context, and the container needs both fomo26/ and dinov3/.
set -euo pipefail

RUN_DIR="${1:?usage: build.sh <cv_run_dir> [out.sif]}"
OUT="${2:-task4_trigeminal.sif}"
HERE="fomo26/task4_trigeminal/container"

if [[ ! -d dinov3 || ! -d fomo26 ]]; then
    echo "error: run this from the repository root" >&2; exit 1
fi

# The repo venv is a symlink to the DEV CONTAINER's interpreter and dangles on the
# build host, where apptainer --fakeroot actually has the privileges to run. Fall back
# to whatever python is present, and allow skipping packaging entirely: the staged
# tree under container/build/ is a complete, self-contained artefact, so it is normal
# to package where the GPUs and torch live and build where the privileges live.
PY_BIN="${PY_BIN:-}"
if [[ -z "${PY_BIN}" ]]; then
    for c in ./env/bin/python python3 python; do
        if command -v "$c" >/dev/null 2>&1 && "$c" -c "import sys" >/dev/null 2>&1; then
            PY_BIN="$c"; break
        fi
    done
fi

if [[ "${SKIP_PACKAGE:-0}" == "1" ]]; then
    echo ">> SKIP_PACKAGE=1 -- building from the already-staged ${HERE}/build/"
    [[ -f "${HERE}/build/model/meta.json" ]] || {
        echo "error: nothing staged at ${HERE}/build/model" >&2; exit 1; }
elif [[ -z "${PY_BIN}" ]]; then
    echo "error: no usable python found for packaging." >&2
    echo "       Package where torch lives, then rebuild here with SKIP_PACKAGE=1." >&2
    exit 1
else
    echo ">> packaging model from ${RUN_DIR} (using ${PY_BIN})"
    PYTHONPATH=. "${PY_BIN}" "${HERE}/package.py" --run_dir "${RUN_DIR}" "${@:3}"
fi

echo ">> building ${OUT}"
# apptainer build takes FLAGS BEFORE the two positionals (<image> <def>); a trailing
# option is parsed as a third positional and fails with "accepts 2 arg(s), received 4".
# The evaluation hosts are x86 and so is this one, so the image is amd64 without
# asking -- `--arch` only means anything for --remote builds. Set ARCH=amd64 to pass
# it explicitly if you ever cross-build.
ARCH_FLAG=()
[[ -n "${ARCH:-}" ]] && ARCH_FLAG=(--arch "${ARCH}")
apptainer build --fakeroot "${ARCH_FLAG[@]}" "${OUT}" "${HERE}/Apptainer.def"

cat <<EOF

Built ${OUT}

Next:
  1. Validate. The task4 suite checks shape-matches-input, integer dtype and
     labels in [0, 2] -- and it feeds a 32x32x16 SYNTHETIC volume with no head in
     it, so this is a real test of the degenerate-input path, not a formality:
        git clone https://github.com/fomo26/container-validator
        pip install -r container-validator/requirements.txt
        python3 container-validator/container_validator/validate.py \\
            --task task4 --sif ${OUT}
  2. Time it: must finish within 120 s/case on one H100.
  3. Upload to your Synapse project, then File Tools -> Submit File to Challenge.
     REMEMBER: submit as a TEAM, never as an individual (individual = auto-INVALID).
     Only 3 valid submissions per task per track.
EOF

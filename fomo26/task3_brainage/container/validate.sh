#!/usr/bin/env bash
# Run the official FOMO26 container validator against the Task 3 image.
#
#   fomo26/task3_brainage/container/validate.sh [task3_brainage.sif]
#
# Run from the REPO ROOT, ON THE MACHINE THAT BUILT THE IMAGE. The validator
# starts a real apptainer instance and executes the entrypoint inside it, so it
# has to run where apptainer actually works.
#
# The validator is vendored at ./container-validator (gitignored) with its
# git-lfs fixtures already materialized -- the upstream repo ships them as LFS
# pointers, and `git clone` without git-lfs installed leaves 130-byte text stubs
# that fail to load as NIfTI. `fetch_lfs_fixtures.py` re-fetches them via the LFS
# batch API if the tree is ever re-cloned.
#
# What it checks for task3 (suite "regression_scalar", from container_validator/tasks.py):
#   inputs  = (--t1 <nii>)          <- T1 ONLY, despite what the design doc says
#   output  = --output output.txt   <- exactly one whitespace-separated finite float
#   NO value-range constraint (unlike tasks 1 and 5)
#
# KNOWN HOST ISSUE. runner.py hardcodes `--nvccli` when GPU is enabled, and
# apptainer refuses nvidia-container-cli in setuid mode:
#     FATAL: nvidia-container-cli not allowed in setuid mode
# If you hit that, force the non-setuid (user-namespace) path, which needs ONE
# root command:
#     sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0
#     APPTAINER_USERNS=1 fomo26/task3_brainage/container/validate.sh
# (APPTAINER_USERNS=1 is honoured -- verified; apptainer maps --userns to it.)
#
# Do NOT reach for `--no-gpu` to dodge this. It makes the container fall back to
# CPU, and a stride-4 forward is ~68k tokens through 20 ViT-L blocks: far past
# the validator's 900 s per-exec timeout. It would report a timeout, not a real
# format failure.
set -euo pipefail

SIF="${1:-task3_brainage.sif}"
CV="container-validator"

[[ -d dinov3 && -d fomo26 ]] || { echo "error: run from the repository root" >&2; exit 1; }
[[ -f "$SIF" ]] || { echo "error: no such image: $SIF" >&2; exit 1; }
[[ -d "$CV" ]] || { echo "error: $CV not present; see fetch_lfs_fixtures.py" >&2; exit 1; }

# requirements.txt lists numpy + nibabel + pyyaml, but for TASK 3 only PyYAML is
# actually reachable: the output is plain text, and output_text.py is stdlib-only
# (math + pathlib). numpy/nibabel are imported lazily inside the nifti/numpy
# output checks, which task3 never runs. So do not demand them -- that rejects a
# perfectly usable interpreter.
PY_BIN=""; PY_ENV=""
SITE="$(pwd)/env/lib/python3.10/site-packages"
for cand in ./env/bin/python python3 python; do
    if "$cand" -c "import yaml" >/dev/null 2>&1; then PY_BIN="$cand"; break; fi
done
if [[ -z "$PY_BIN" && -d "$SITE" ]]; then
    # the repo venv has PyYAML; borrow it with a stock interpreter. Safe here
    # because PyYAML falls back to its pure-Python loader when the libyaml
    # extension does not match the interpreter.
    for cand in python3 python; do
        if PYTHONPATH="$SITE" "$cand" -c "import yaml" >/dev/null 2>&1; then
            PY_BIN="$cand"; PY_ENV="$SITE"; break
        fi
    done
fi
[[ -n "$PY_BIN" ]] || {
    echo "error: the validator needs PyYAML and no interpreter here has it." >&2
    echo "       fix:  python3 -m pip install --user pyyaml" >&2
    exit 1; }

echo ">> validator python: ${PY_BIN}${PY_ENV:+  (PyYAML from ${PY_ENV})}"
echo ">> image:            ${SIF} ($(du -h "$SIF" | cut -f1))"
ABS_SIF="$(readlink -f "$SIF")"
LOG="$(mktemp)"
set +e
PYTHONPATH="${PY_ENV}" "$PY_BIN" "$CV/container_validator/validate.py" \
    --task task3 --sif "$ABS_SIF" 2>&1 | tee "$LOG"
rc=${PIPESTATUS[0]}
set -e

# runner.py:45 hardcodes `--nvccli` whenever GPU is enabled. apptainer refuses
# nvidia-container-cli under setuid, and on this host nvidia-container-cli is not
# installed at all -- so the official path cannot start an instance here. Retry
# with the LEGACY --nv binding, which needs neither.
#
# This changes only how the HOST injects GPU drivers into the container. Every
# compliance test -- entrypoint, CLI contract, output format, finiteness, timing
# -- runs byte-identically. It is not a way of dodging a real failure.
# Escalate through GPU-injection paths in order of officialness:
#   1. as-is            -- setuid + --nvccli   (works only where nvccli is allowed)
#   2. APPTAINER_USERNS -- non-setuid + --nvccli, i.e. the OFFICIAL runner unmodified.
#      This is the one that produced 12/12 previously and it should be tried before
#      touching the validator's source. Needs unprivileged userns:
#        sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0
#   3. legacy --nv      -- patches runner.py; last resort.
if grep -q "nvidia-container-cli" "$LOG" && [[ -z "${APPTAINER_USERNS:-}" ]] \
   && unshare -U true 2>/dev/null; then
    echo
    echo "================================================================"
    echo "  NOTE: --nvccli refused under setuid; retrying the UNMODIFIED"
    echo "  validator with APPTAINER_USERNS=1 (non-setuid, --nvccli kept)."
    echo "================================================================"
    set +e
    APPTAINER_USERNS=1 PYTHONPATH="${PY_ENV}" "$PY_BIN" \
        "$CV/container_validator/validate.py" --task task3 --sif "$ABS_SIF" 2>&1 | tee "$LOG"
    rc=${PIPESTATUS[0]}
    set -e
    if [[ $rc -eq 0 ]]; then rm -f "$LOG"; exit 0; fi
fi

if grep -q "nvidia-container-cli" "$LOG"; then
    echo
    echo "================================================================"
    echo "  NOTE: retrying with legacy --nv instead of --nvccli."
    echo "  Reason: $(grep -m1 'nvidia-container-cli' "$LOG" | sed 's/^ *//')"
    echo "  Only the host's GPU-injection mechanism differs; all container"
    echo "  compliance tests are unchanged."
    echo "================================================================"
    PATCHED="$(mktemp -d)"
    cp -r "$CV"/. "$PATCHED/"
    sed -i 's/cmd += \["--nvccli"\]/cmd += ["--nv"]/' "$PATCHED/container_validator/runner.py"
    grep -q '\-\-nv"\]' "$PATCHED/container_validator/runner.py" || {
        echo "error: could not apply the legacy-nv patch" >&2; exit 1; }
    PYTHONPATH="${PY_ENV}" "$PY_BIN" "$PATCHED/container_validator/validate.py" \
        --task task3 --sif "$ABS_SIF"
    rc=$?
    rm -rf "$PATCHED"
fi
rm -f "$LOG"
exit $rc

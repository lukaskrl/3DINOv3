#!/usr/bin/env bash
# Build the tasks 6+7 .sif. Run this ON THE HOST, not in the dev container.
#
# The dev container has /proc/sys read-only and unprivileged user namespaces
# blocked, so `apptainer build` cannot run %post and cannot even exec an existing
# .sif. The host can. The repo directory is shared between both, so nothing needs
# copying -- but the venv's interpreter symlink dangles on the host, which is why
# packaging (needs numpy) and building (needs privileges) are separate steps.
#
#   in the dev container:   SKIP_BUILD=1 bash fomo26/task67_embedding/container/build.sh <bundle.npz>
#   on the host:            SKIP_PACKAGE=1 bash fomo26/task67_embedding/container/build.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
BUNDLE="${1:-}"
OUT="${OUT:-task67_embedding.sif}"

if [[ "${SKIP_PACKAGE:-0}" != "1" ]]; then
    [[ -n "$BUNDLE" ]] || { echo "usage: build.sh <bundle.npz>"; exit 2; }
    PY=./env/bin/python; [[ -x "$PY" ]] || PY=python3
    "$PY" fomo26/task67_embedding/container/package.py --bundle "$BUNDLE"
fi
[[ "${SKIP_BUILD:-0}" == "1" ]] && { echo "packaged only (SKIP_BUILD=1)"; exit 0; }

# User-owned tmp/cache on the storage LVM: a previous `sudo apptainer build` leaves
# root-owned cache blobs that make later unprivileged builds fail reading their own
# cache, and / is ~90% full.
export APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-$PWD/build/.aptmp}"
export APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-$PWD/build/.apcache}"
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"

# NOTE: flags go BEFORE the two positionals. A trailing flag gives
# `accepts 2 arg(s), received 4`. --arch is only meaningful for --remote builds;
# a local x86 build is already amd64.
apptainer build --fakeroot "$OUT" fomo26/task67_embedding/container/Apptainer.def
ls -lh "$OUT"

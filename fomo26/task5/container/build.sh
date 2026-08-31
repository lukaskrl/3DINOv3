#!/usr/bin/env bash
# Build the Task 5 submission image.
#
# RUN THIS ON THE HOST, NOT IN THE DEV CONTAINER. The dev container has no user
# namespaces (`/.dockerenv` present, root on overlayfs), so apptainer cannot even
# `exec` an existing .sif there, let alone build one:
#
#     ERROR: Failed to unshare root file system: Operation not permitted
#     FATAL: ... no user namespace available for fakeroot
#
# The sysctls are not the problem and do not need changing --
# kernel.unprivileged_userns_clone is already 1 and
# kernel.apparmor_restrict_unprivileged_userns is 0 on the host.
#
# HOST PYTHON: the repo venv is Python 3.10 with cpython-310 compiled extensions,
# and `env/bin/python` is an ABSOLUTE symlink to /usr/bin/python3.10. That path
# exists in the dev container but NOT on worker5, so the link dangles here and
# bash reports "No such file or directory". Re-pointing it at the host's 3.12
# would not work either: torch/numpy/sklearn are ABI-locked to 3.10.
#
# The host does not need Python. Stage `build/task5/` from the dev container
# (where the venv resolves), then run this script with --skip-package.
set -euo pipefail
cd "$(dirname "$0")/../../.."

PACKAGE=1
ARGS=()
for a in "$@"; do
  if [ "$a" = "--skip-package" ]; then PACKAGE=0; else ARGS+=("$a"); fi
done

if [ "$PACKAGE" = "1" ]; then
  if [ ! -x ./env/bin/python ]; then
    echo "error: ./env/bin/python is missing or dangling on this machine." >&2
    echo "       readlink: $(readlink ./env/bin/python 2>/dev/null || echo '<none>')" >&2
    echo >&2
    echo "You are probably on the host, where /usr/bin/python3.10 does not exist." >&2
    echo "Stage from the dev container, then re-run here:" >&2
    echo "    bash fomo26/task5/container/build.sh --skip-package" >&2
    exit 1
  fi
  ./env/bin/python -m fomo26.task5.container.package "${ARGS[@]+"${ARGS[@]}"}"
else
  echo "--skip-package: using the already-staged build/task5 tree"
fi

# Whether staged just now or earlier, refuse to build something that is not there
# or that is missing a piece -- an image with no bundle loads fine and returns the
# 0.5 fallback for every case, which scores chance and reads like a weak model.
for f in build/task5/model/bundle.joblib build/task5/app/fomo26/task5/predict.py; do
  [ -f "$f" ] || { echo "error: missing $f -- stage first (package.py)" >&2; exit 1; }
done
echo "staged tree:"
echo "  bundle md5 : $(md5sum build/task5/model/bundle.joblib | cut -d" " -f1)"
echo "  bundle date: $(date -r build/task5/model/bundle.joblib "+%Y-%m-%d %H:%M")"
echo "  model dir  : $(du -sh build/task5/model | cut -f1)"

mkdir -p /home/lukas/data/fomo26_build/{tmp,cache}
sudo APPTAINER_TMPDIR=/home/lukas/data/fomo26_build/tmp \
     APPTAINER_CACHEDIR=/home/lukas/data/fomo26_build/cache \
     apptainer build --force --arch amd64 \
     task5_polymicrogyria.sif fomo26/task5/container/Apptainer.def

echo
echo "built task5_polymicrogyria.sif"
echo "next (on the HOST -- repo-local fixtures, no data mount needed):"
echo "  apptainer run --nv task5_polymicrogyria.sif \\"
echo "      --t1 work_dir/fomo26_task5/fixtures/sub_01_t1.nii.gz --output /tmp/t5.txt && cat /tmp/t5.txt"
echo "      -> must print 0.916667, with NO InconsistentVersionWarning"
echo "  python3 container-validator/container_validator/validate.py --task task5 --sif task5_polymicrogyria.sif"
echo
echo "note: the data volume is /mnt/storage/data on this host and /home/lukas/data"
echo "      in the dev container, so cached absolute paths need"
echo "      --bind /mnt/storage/data:/home/lukas/data"

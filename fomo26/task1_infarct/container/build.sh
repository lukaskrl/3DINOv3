#!/usr/bin/env bash
# Build the FOMO26 Task 1 submission container.
#
#   fomo26/task1_infarct/container/build.sh work_dir/fomo26_task1/cascade_v7_unfreeze12 [out.sif]
#
# Run from the REPO ROOT: Apptainer's %files paths are relative to the build context.
#
# PREREQUISITE on this machine. Apptainer is installed unprivileged under
# ~/.local/apptainer (extracted from the official .deb with `dpkg-deb -x`, plus
# liblzo2 / libtalloc / libprotobuf-c / squashfs-tools pulled the same way). But
# unprivileged BUILDS additionally need user namespaces, and this host sets
#     kernel.apparmor_restrict_unprivileged_userns = 1
# which makes even `unshare -U` fail, so apptainer cannot start a build namespace
# and its bundled proot fallback cannot help either. One root command fixes it:
#
#     sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0
#     # to persist across reboots:
#     echo 'kernel.apparmor_restrict_unprivileged_userns=0' | sudo tee /etc/sysctl.d/99-userns.conf
#
# Alternative (also root, but permanent and more conventional):
#     sudo apt install -y ./apptainer_1.5.3_amd64.deb ./apptainer-suid_1.5.3_amd64.deb
set -euo pipefail

RUN_DIR="${1:?usage: build.sh <cv_run_dir> [out.sif]}"
OUT="${2:-task1_infarct.sif}"
HERE="fomo26/task1_infarct/container"

[[ -d dinov3 && -d fomo26 ]] || { echo "error: run from the repository root" >&2; exit 1; }
[[ -f "$HOME/.local/apptainer/env.sh" ]] && source "$HOME/.local/apptainer/env.sh"
command -v apptainer >/dev/null || { echo "error: apptainer not on PATH" >&2; exit 1; }

if ! unshare -U true 2>/dev/null; then
    echo "error: unprivileged user namespaces are blocked on this host." >&2
    echo "       kernel.apparmor_restrict_unprivileged_userns = $(cat /proc/sys/kernel/apparmor_restrict_unprivileged_userns 2>/dev/null)" >&2
    echo "       fix: sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0" >&2
    exit 1
fi

echo ">> packaging model from ${RUN_DIR}"
PYTHONPATH=. ./env/bin/python "${HERE}/package.py" --run_dir "${RUN_DIR}"

echo ">> building ${OUT}"
# --arch amd64 is required by the challenge (x86 evaluation hosts).
# --ignore-subuid: /etc/subuid mappings exist but the setuid newuidmap/newgidmap
# helpers do not, so apptainer must use a root-mapped namespace instead.
apptainer build --force --ignore-subuid --arch amd64 "${OUT}" "${HERE}/Apptainer.def"

cat <<EOM

Built ${OUT}  ($(du -h "${OUT}" 2>/dev/null | cut -f1))

Next:
  1. Validate:  git clone https://github.com/fomo26/container-validator
                python container-validator/validate.py --task 1 --container ${OUT}
  2. Time it:   must finish within 120 s/case on one H100 (measured 33 s on an A6000).
  3. Upload to your Synapse project, then File Tools -> Submit File to Challenge.
     REMEMBER: submit as a TEAM, never as an individual (individual = auto-INVALID).
     Only 3 valid submissions per task per track.
EOM

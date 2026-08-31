#!/usr/bin/env bash
# Build the FOMO26 Task 3 (brain age) submission container.
#
#   fomo26/task3_brainage/container/build.sh [out.sif]
#
# Run from the REPO ROOT: Apptainer's %files paths are relative to the build context.
#
# Unlike Tasks 1 and 2 this takes no run dir -- Task 3's model is a set of ridge
# coefficients written by `fit.py` into build/task3/model/model.json. Fit it first:
#
#   PYTHONPATH=. ./env/bin/python -m fomo26.task3_brainage.fit --features <deep.npz>
#
# package.py refuses to build if model.json disagrees with spec.py's live
# stride/tap/pool, because that mismatch produces a container that loads cleanly
# and predicts nonsense.
#
# ---------------------------------------------------------------------------
# HOST NOTES, verified against the Task 1 (Aug 15) and Task 2 (Aug 17) builds
# that actually succeeded on this machine:
#
#   * apptainer AND apptainer-suid 1.5.3 are now INSTALLED system-wide
#     (`dpkg -l | grep apptainer` -> ii, /usr/libexec/apptainer/bin/starter-suid
#     is setuid, `allow setuid = yes`). The build therefore uses the setuid path
#     and does NOT need unprivileged user namespaces. `unshare -U` still fails on
#     this host (kernel.apparmor_restrict_unprivileged_userns = 1) and that is
#     FINE -- do not "fix" it, and do not gate the build on it. Task 1's build.sh
#     predates the system install and still carries that guard.
#
#   * Do NOT source ~/.local/apptainer/env.sh. That is the older unprivileged
#     dpkg-deb -x extract; it prepends its own bin dir to PATH and repoints
#     APPTAINER_CONFIGDIR, which shadows the system setuid install and puts you
#     back on the path that needed user namespaces.
#
#   * DO point build scratch at the storage LVM. `/` is 96% full (~44 GB free)
#     and a build of this image needs ~2-3x its 8 GB. ~/.local/apptainer/build-env.sh
#     sets APPTAINER_TMPDIR/CACHEDIR under /home/lukas/data/fomo26_u (591 GB free).
#     That scratch must never be shared with a dir a previous `sudo apptainer`
#     wrote to -- root-owned cache blobs make later unprivileged builds fail with
#     "permission denied" reading their own cache.
#
#   * `--fakeroot` is what the successful Task 2 build used. Task 1's
#     `--ignore-subuid` is still accepted but is not needed with the suid install.
# ---------------------------------------------------------------------------
set -euo pipefail

OUT="${1:-task3_brainage.sif}"
HERE="fomo26/task3_brainage/container"

[[ -d dinov3 && -d fomo26 ]] || { echo "error: run from the repository root" >&2; exit 1; }
command -v apptainer >/dev/null || { echo "error: apptainer not on PATH" >&2; exit 1; }

# Scratch on the big volume. build-env.sh only exists on the training box; on the
# build host we set the same thing here, because / is ~96% full and this image
# needs 2-3x its ~8 GB. Falling back to the default /tmp silently fills the disk
# half way through a multi-GB build.
# Override with:  T3_SCRATCH=/big/volume fomo26/task3_brainage/container/build.sh
# Otherwise pick whichever candidate has the MOST free space -- /home/lukas/data is
# a 5.5 TB LVM on the training box but plain / (44 GB free) on the build host, so
# a hardcoded path silently lands on an almost-full filesystem.
if [[ -z "${T3_SCRATCH:-}" ]]; then
    best=""; best_free=0
    for cand in /home/lukas/data/fomo26_u "$HOME/apptainer-scratch" /var/tmp /tmp; do
        parent="$(dirname "$cand")"; [[ -d "$cand" || -w "$parent" ]] || continue
        free="$(df -P "${cand%/*}" 2>/dev/null | tail -1 | awk '{print $4}')" || continue
        [[ "$free" =~ ^[0-9]+$ ]] || continue
        if (( free > best_free )); then best_free="$free"; best="$cand"; fi
    done
    T3_SCRATCH="${best:-/var/tmp/fomo26_t3}"
fi
export APPTAINER_TMPDIR="${T3_SCRATCH}/tmp"
export APPTAINER_CACHEDIR="${T3_SCRATCH}/cache"
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"

# Pick an interpreter that actually RUNS. `env/bin/python` is a symlink to
# /usr/bin/python3.10, which exists on the training box but not necessarily on the
# build host -- bash then reports the confusing "./env/bin/python: No such file or
# directory" for a symlink that is plainly there. package.py is stdlib-only by
# design (it reads spec.py, which imports nothing third-party), so any python3 works.
PY_BIN=""
for cand in ./env/bin/python python3 python; do
    if "$cand" -c "import sys" >/dev/null 2>&1; then PY_BIN="$cand"; break; fi
done
[[ -n "$PY_BIN" ]] || { echo "error: no working python interpreter found" >&2; exit 1; }

echo ">> apptainer $(apptainer --version | awk '{print $3}') at $(command -v apptainer)"
echo ">> python    ${PY_BIN}"
SCRATCH="$APPTAINER_TMPDIR"
FREE_KB="$(df -P "$SCRATCH" 2>/dev/null | tail -1 | awk '{print $4}')"
FS="$(df -P "$SCRATCH" 2>/dev/null | tail -1 | awk '{print $1}')"
echo ">> scratch   ${SCRATCH}  on ${FS}  (free: $(df -h "$SCRATCH" 2>/dev/null | tail -1 | awk '{print $4}'))"
# The image is ~8 GB and apptainer stages the docker layers, an unpacked rootfs and
# the squashfs before writing the .sif -- budget ~40 GB.
if [[ "$FREE_KB" =~ ^[0-9]+$ ]] && (( FREE_KB < 41943040 )); then
    echo "   WARNING: under 40 GB free. This build stages ~3x the 8 GB image." >&2
    echo "   If it fails with 'no space left on device', re-run as:" >&2
    echo "     T3_SCRATCH=/path/on/a/bigger/volume ${0} ${OUT}" >&2
fi

echo ">> staging model + app tree"
PYTHONPATH=. "$PY_BIN" "${HERE}/package.py"

echo ">> building ${OUT}"
# --arch amd64 is required by the challenge: the evaluation hosts are x86.
# ALL flags must come BEFORE the two positionals. Task 2's script trailed
# `--arch amd64` after the def file and worked there, but this apptainer parses
# that as four positional args and dies with
#   Error for command "build": accepts 2 arg(s), received 4
# The canonical form in its own usage string is:
#   apptainer [global options] build [local options] <IMAGE PATH> <BUILD SPEC>
# T3_DEF selects the recipe: the OPEN track ships a different backbone from a
# different staging dir (build/task3_open), so it needs its own %files block.
# Unset = the methods-track recipe, unchanged.
DEF="${T3_DEF:-${HERE}/Apptainer.def}"
[ -f "$DEF" ] || { echo "no such definition file: $DEF" >&2; exit 1; }
echo "definition: $DEF"
apptainer build --force --fakeroot --arch amd64 "${OUT}" "$DEF"

cat <<EOM

Built ${OUT}  ($(du -h "${OUT}" 2>/dev/null | cut -f1))

Next:
  1. Smoke-test the real entrypoint (sub-001 is age 72; expect ~66, in-sample so
     this checks plumbing, not accuracy):
       mkdir -p /tmp/t3out
       apptainer run --nv \\
         --bind /home/lukas/data/FOMO300K-eval/Task_3/preprocessed/sub-001/ses-01:/input:ro \\
         --bind /tmp/t3out:/output \\
         ${OUT} --t1 /input/t1w.nii.gz --output /output/age.txt
       cat /tmp/t3out/age.txt

  2. Validate. Task 2 used this form (note: fomo25 repo, main.py):
       git clone https://github.com/fomo25/container-validator
       python container-validator/main.py --task task3 \\
           --container ${OUT} --data-dir <fake_data> --output-dir out/
     Task 1 used validate.py --task 1 --container. Check --help; the flag
     spelling has changed between versions.

  3. Time it: must finish within 120 s/case on one H100.
     Measured on an A6000: 43-52 s/case at stride 4, including backbone load.
     If the containerized time lands close to the limit, set STRIDE = 6 in
     fomo26/task3_brainage/spec.py, RE-RUN fit.py, and rebuild -- ~15 s/case
     for about +0.4 MAE. Never change the stride without re-fitting; package.py
     will refuse the mismatch.

  4. Upload to your Synapse project, then File Tools -> Submit File to Challenge.
     REMEMBER: submit as a TEAM, never as an individual (individual = auto-INVALID);
     10 of 42 method-track Task 3 submissions on the board are INVALID.
     Only 3 valid submissions per task per track. Validation closes 21 Aug 2026.
EOM

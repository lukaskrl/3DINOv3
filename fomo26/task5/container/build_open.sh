#!/usr/bin/env bash
# Build the Task 5 OPEN-track image. RUN THIS ON THE HOST (worker5), not in the
# dev container -- see build.sh for why (no user namespaces, %post cannot run).
#
# The tree is staged separately from the methods build so that neither can
# clobber the other: build/task5_open/ and task5_open_polymicrogyria.sif. Stage
# it from the DEV CONTAINER first (the venv only resolves there):
#
#   ./env/bin/python -m fomo26.task5.container.package \
#       --bundle work_dir/fomo26_task5/bundle_open_s4t9.joblib \
#       --config work_dir/alldata_ssl_v2/config.yaml \
#       --ckpt work_dir/alldata_ssl_v2/eval/training_224999/teacher_checkpoint.pth \
#       --out build/task5_open
set -euo pipefail
cd "$(dirname "$0")/../../.."

for f in build/task5_open/model/bundle.joblib build/task5_open/model/backbone.pth \
         build/task5_open/app/fomo26/task5/predict.py; do
  [ -f "$f" ] || { echo "error: missing $f -- stage from the dev container first" >&2; exit 1; }
done

# The open bundle is only meaningful against the alldata_ssl_v2 weights. A methods
# checkpoint here would load cleanly and predict from a backbone the coefficients
# have never seen, so check the size rather than trusting the staging step.
sz=$(stat -c%s build/task5_open/model/backbone.pth)
[ "$sz" -lt 600000000 ] || { echo "error: backbone.pth is ${sz}B -- that is the 1.55 GB" \
    "fomo300k ViT-L, not the 367 MB alldata ViT-B. Wrong track staged." >&2; exit 1; }

echo "staged tree:"
echo "  bundle md5 : $(md5sum build/task5_open/model/bundle.joblib | cut -d' ' -f1)"
echo "  backbone   : $(du -h build/task5_open/model/backbone.pth | cut -f1)"
echo "  model dir  : $(du -sh build/task5_open/model | cut -f1)"

mkdir -p /home/lukas/data/fomo26_build/{tmp,cache} 2>/dev/null || \
  mkdir -p /mnt/storage/data/fomo26_build/{tmp,cache}
BUILDROOT=/mnt/storage/data/fomo26_build
[ -d /home/lukas/data/fomo26_build ] && BUILDROOT=/home/lukas/data/fomo26_build

sudo APPTAINER_TMPDIR=$BUILDROOT/tmp APPTAINER_CACHEDIR=$BUILDROOT/cache \
     apptainer build --force --arch amd64 \
     task5_open_polymicrogyria.sif fomo26/task5/container/Apptainer_open.def

echo
echo "built task5_open_polymicrogyria.sif"
echo "next, on the HOST:"
echo "  apptainer run --nv task5_open_polymicrogyria.sif \\"
echo "      --t1 work_dir/fomo26_task5/fixtures/sub_01_t1.nii.gz --output /tmp/t5o.txt && cat /tmp/t5o.txt"
echo "      -> must print 0.905952, with NO InconsistentVersionWarning"
echo "  python3 container-validator/container_validator/validate.py --task task5 --sif task5_open_polymicrogyria.sif"

#!/usr/bin/env bash
# Correctness smoke test for the built Task 3 image.
#
#   fomo26/task3_brainage/container/smoke_test.sh [task3_brainage_v2.sif] [n]
#
# WHY, given the official validator passes: the validator checks output FORMAT on a
# 32x32x16 block of synthetic noise. It passed 12/12 while the pipeline was
# catastrophically broken and scored 34.5 MAE on the leaderboard. It cannot tell you
# the container predicts sensibly on a brain.
#
# This runs the image on REAL cases rendered two ways -- clean 1 mm RAS, and clinical
# geometry (thick slices + oblique affine + non-RAS axis order) -- and checks:
#
#   1. every case produces a finite age, no crashes            (contract)
#   2. MAE against true age is sane                            (accuracy)
#   3. |clinical - clean| per case is small                    (geometry robustness)
#
# (3) is the headline. The model was fitted on all 494 cases, so absolute MAE here is
# in-sample and optimistic -- but the PAIRED difference is not, and it measures exactly
# what broke on validation attempt 1, where this path gave 130-145 years.
#
# PORTABILITY. The build host is not the machine the model was fitted on: no shared
# /home/lukas/data, and no scientific python stack. So fixtures ship in-repo under
# build/task3/fixtures, and everything here needs only a stock python3. numpy/nibabel/
# torch are required ONLY if fixtures have to be generated.
set -euo pipefail

SIF="${1:-task3_brainage_v2.sif}"
N="${2:-6}"

if [[ -n "${T3_FIXTURES:-}" ]]; then FIX="$T3_FIXTURES"
elif [[ -f build/task3/fixtures/fixtures.json ]]; then FIX="build/task3/fixtures"
else FIX="/home/lukas/data/fomo26_u/t3_rehearsal"; fi

[[ -d dinov3 && -d fomo26 ]] || { echo "error: run from the repository root" >&2; exit 1; }
[[ -f "$SIF" ]] || { echo "error: no such image: $SIF" >&2; exit 1; }

PY_BIN=""
for cand in python3 python ./env/bin/python; do
    if "$cand" -c "import json, math" >/dev/null 2>&1; then PY_BIN="$cand"; break; fi
done
[[ -n "$PY_BIN" ]] || { echo "error: no working python3 found" >&2; exit 1; }

if [[ ! -f "$FIX/fixtures.json" ]]; then
    GEN=""
    for cand in ./env/bin/python python3 python; do
        if "$cand" -c "import numpy, nibabel, torch" >/dev/null 2>&1; then GEN="$cand"; break; fi
    done
    if [[ -z "$GEN" ]]; then
        echo "error: no fixtures at $FIX, and no python with numpy + nibabel + torch" >&2
        echo "       here to generate them. On a machine with the stack and the data:" >&2
        echo "         PYTHONPATH=. python fomo26/task3_brainage/container/make_fixtures.py \\" >&2
        echo "             --out build/task3/fixtures --n 6" >&2
        exit 1
    fi
    echo ">> generating fixtures in $FIX"
    PYTHONPATH=. "$GEN" fomo26/task3_brainage/container/make_fixtures.py --out "$FIX" --n "$N"
fi

OUT=$(mktemp -d); trap 'rm -rf "$OUT"' EXIT
ABS_FIX="$(readlink -f "$FIX")"
echo ">> image:    $SIF ($(du -h "$SIF" | cut -f1))"
echo ">> fixtures: $ABS_FIX"
echo
printf "%-6s %-8s %7s %8s %9s %7s\n" case subject true clean clinical "|diff|"

TAGS=$("$PY_BIN" -c "import json;print(' '.join(sorted(json.load(open('$ABS_FIX/fixtures.json')))))")
for tag in $TAGS; do
    for kind in clean clin; do
        # legacy --nv needs no nvidia-container-cli, so this runs on hosts where the
        # validator's hardcoded --nvccli cannot start an instance.
        apptainer run --nv --bind "$ABS_FIX":/input:ro --bind "$OUT":/output "$SIF" \
            --t1 "/input/${tag}_${kind}.nii.gz" --output "/output/${tag}_${kind}.txt" \
            >/dev/null 2>&1 || { echo "  $tag $kind: CONTAINER EXITED NON-ZERO" >&2; exit 1; }
    done
done

# the model dir supplies the calibration block, which smoke_eval inverts
"$PY_BIN" fomo26/task3_brainage/container/smoke_eval.py "$ABS_FIX" "$OUT" "${T3_MODEL_DIR:-build/task3/model}"

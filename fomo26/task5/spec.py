"""Feature-spec constants with NO third-party imports.

Same pattern as `task3_brainage/spec.py`: the container packaging step verifies
the fitted model against the live spec while running under a stock `python3` on
a different machine, where the project virtualenv's interpreter symlink does not
resolve. Keeping the numbers here means `package.py` never has to import torch.

Rationale for each value lives in `extract.py`, which imports from this module so
the two can never disagree.
"""
from __future__ import annotations

STRIDE = 8          # patch-embed stride; 16 = native. Swept against 4.
TAP = 19            # transformer block to read out (of 24)
POOL = 3            # spatial grid, POOL^3 ribbon-weighted regions
PATCH = 16          # patch-embed kernel; the token receptive field
EMBED_DIM = 1080    # fomo300k ViT-L
LR_AXIS = 0         # axis 0 of the canonical grid is left-right (the mirror axis)

FEATURE_DIM = EMBED_DIM * (POOL ** 3 + 1)

CONFIG_METHODS = "/home/lukas/projects/3Ddinov3/work_dir/fomo300k/config.yaml"
CKPT_METHODS = "/home/lukas/projects/3Ddinov3/work_dir/fomo300k/teacher_213799.pth"
# Open track: alldata_ssl_v2 is a ViT-B with a 8^3 patch and 12 blocks, so NONE of
# the methods constants above are even in range for it -- tap 19 is not a valid
# block index on a 12-block model. Swept in `exp/open_sweep.py` over strides
# {8,4,3,2} x taps {0,1,2,3,5,7,9,11}: the resolution gain is real from stride 8
# to 4 and then flat (stride 3 and 2 buy nothing at matched taps), and taps 7-11
# tie within 0.01. Stride 4 is therefore the plateau's cheap end -- and at 1.17
# s/volume against 5.29 at stride 3 and 58.4 at stride 2, it is also the only one
# whose container inference cost carries no timeout risk on the hidden test set.
STRIDE_OPEN = 4
TAP_OPEN = 9
EMBED_DIM_OPEN = 720
PATCH_OPEN = 8

CONFIG_OPEN = "/home/lukas/projects/3Ddinov3/work_dir/alldata_ssl_v2/config.yaml"
CKPT_OPEN = ("/home/lukas/projects/3Ddinov3/work_dir/alldata_ssl_v2/eval/"
             "training_224999/teacher_checkpoint.pth")


# Nyul-Udupa intensity landmark standardization.
#
# After the canonical box killed the field-of-view confound, the strongest thing
# left was appearance: in-mask intensity statistics jointly separated the classes
# at grouped-CV AUROC 0.685 (permuted null mean 0.473, p95 0.631, p = 0.005),
# even though no single statistic exceeded 0.574. That is the PACS export
# fingerprint -- window/level, 8-bit quantization, JPEG contrast -- and it is also
# precisely the train/test appearance gap, since the Danish volumes are real
# NIfTI with none of it.
#
# Mapping a fixed ladder of in-mask percentiles onto fixed targets removes it by
# construction, and does so with a *monotone* transform, so every ordering and
# every boundary position in the image is preserved. Uniformizing the histogram
# instead would have flattened the CSF/grey/white modes that both the morphometry
# thresholds and the backbone rely on -- the point is to equalize the low-order
# statistics, not to destroy the tissue structure.
#
# TARGETS are the cohort medians over the 77 covered subjects.
INTENSITY_LANDMARKS = (1.0, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0,
                       60.0, 70.0, 80.0, 90.0, 95.0, 99.0)
INTENSITY_TARGETS = (0.0, 0.1248, 0.2308, 0.3440, 0.4143, 0.4697, 0.5229,
                     0.5942, 0.6753, 0.7598, 0.8506, 0.9087, 1.0)

"""The feature spec, as plain constants with NO third-party imports.

This module exists so the container packaging step can verify the fitted model
against the live spec without importing `extract.py` -- which imports torch, and
therefore needs the project virtualenv. The image is built on a different machine
from the one that trains, and there the venv's interpreter symlink
(`env/bin/python -> /usr/bin/python3.10`) does not resolve. Keeping the numbers
here means `package.py` runs under any stock `python3`.

Rationale for each value is in `extract.py`, which imports from this module so the
two can never disagree.
"""
from __future__ import annotations

import os

# The OPEN track must not use the methods-track foundation model, so it runs a different
# backbone (alldata_ssl_v2 ViT-B/8: 720-dim, 12 blocks) at a different stride and tap.
# That is a different feature spec, not a different pipeline, so the numbers are read
# from the environment and DEFAULT to the methods-track values -- an unset environment
# reproduces the shipped methods spec exactly. `package.py` bakes the resolved values
# into model.json, and fit.check_stride still cross-checks them against the filenames.
_T = os.environ.get("T3_TRACK", "methods")
_D = {"methods": (4, 19, 1080), "open": (6, 5, 720)}[_T]

STRIDE = int(os.environ.get("T3_STRIDE", _D[0]))   # patch-embed stride; native = patch size
TAP = int(os.environ.get("T3_TAP", _D[1]))         # transformer block to read out
POOL = 3            # spatial pooling grid, POOL^3 regions
EMBED_DIM = int(os.environ.get("T3_EMBED_DIM", _D[2]))
LR_AXIS = 0         # axis 0 of the RAS grid is left-right (the only valid flip)

FEATURE_DIM = EMBED_DIM * POOL ** 3     # 29160
SHAPE = (160, 192, 176)                 # patch-aligned box, covers the largest brain

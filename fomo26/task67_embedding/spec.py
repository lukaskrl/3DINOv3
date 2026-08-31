"""Feature spec as plain constants, NO third-party imports.

Same reason as `task3_brainage/spec.py`: the container packaging step runs on the
build host under a stock `python3` with no venv, and must be able to verify the
shipped artifact against the live spec without importing torch.
"""
from __future__ import annotations

# --- preprocessing -------------------------------------------------------
OUT_MM = 1.0                      # isotropic resample target
SHAPE = (192, 224, 192)           # patch-16 aligned box (12 x 14 x 12), whole HEAD
                                  # centred on the brain, air-padded. Not stripped:
                                  # task 5 measured that zeroing outside the mask
                                  # costs the backbone (it was pretrained on intact
                                  # heads), so the mask is used only to CENTRE.
AIR = -1.0
LR_AXIS = 0                       # axis 0 of RAS is left-right; the only valid flip

# plausibility guards on the brain mask (task 5's, same numbers, same reason)
MIN_BRAIN_ML = 300.0
MAX_BRAIN_ML = 2500.0

# --- backbone readout ----------------------------------------------------
STRIDE = 8                        # patch-embed conv stride; 16 = native
TAP = 19                          # transformer block to read out (of 24)
POOL = 6                          # extraction-time pooling grid; 6 divides by 3, 2, 1
                                  # so 3^3 / 2^3 / 1^3 are derived offline for free
EMBED_DIM = 1080                  # fomo300k ViT-L

TAPS = (11, 15, 19, 23)           # taps stored by the sweep extractor
PROBE_DIM = 1024                  # whitened output dimension (sweep axis)

# Dimension emitted when even the bundle fails to load. `container/package.py`
# asserts this equals the shipped bundle's out_dim: an embedding of the WRONG
# length is worse than an uninformative one, because `lp_fomo.py` raises on
# inconsistent feature dimensions and would reject the entire submission rather
# than scoring the failed case at chance.
FALLBACK_DIM = 512

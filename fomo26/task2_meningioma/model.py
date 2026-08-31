"""Task 2 model: the Task 1 dense lesion head, with the extra-axial prior enabled.

There is deliberately no new architecture here. `MultiModalDenseLesionNet` is
already a segmentation network -- Task 1 only ever pooled its output to a scalar
because AUROC wanted one. For Task 2 the map *is* the submission, so the same
net is used with `cls_head=False` (no image-level label exists: all 23 cases are
positive) and `n_prior=1` (see `anatomy.py`).

What this module adds is the input contract: the network consumes one tensor of
`n_modalities` image channels followed by `n_prior` geometry channels, and
`build_inputs` is the single place that assembles it. Keeping the prior in the
same tensor means every crop, flip and sliding window moves it with the anatomy
it describes -- a separate array would eventually drift out of register.
"""
from __future__ import annotations

import numpy as np

from fomo26.task1_infarct.model import (MultiModalDenseLesionNet, SegOnlyWrapper,  # noqa: F401
                                        load_slim, slim_state_dict)
from fomo26.task2_meningioma.anatomy import prior_channel
from fomo26.task2_meningioma.data import MODALITIES


def build_inputs(case, spacing=None, use_prior=True, dwi_index=None):
    """`Case` -> ((M [+1], X, Y, Z) float32, mask info or None).

    Appends the signed-depth prior as the last channel. Computed once per case
    (an EDT over a ~9 M voxel volume is not free) and then carried through
    training and inference as if it were another modality.
    """
    if not use_prior:
        return case.images.astype(np.float32), None
    if dwi_index is None:
        dwi_index = list(case.modalities).index("dwi") if "dwi" in case.modalities else 0
    sp = spacing if spacing is not None else case.spacing
    prior, info = prior_channel(case.images, case.mask, dwi_index=dwi_index, spacing=sp)
    return np.concatenate([case.images, prior], axis=0).astype(np.float32), info


def build_net(backbone, args, device="cuda:0"):
    """Construct the Task 2 net from a parsed-args namespace or plain dict."""
    a = args if isinstance(args, dict) else vars(args)
    net = MultiModalDenseLesionNet(
        backbone,
        n_modalities=len(a.get("modalities", MODALITIES)),
        dec_ch=a.get("dec_ch", 48),
        stride=a.get("stride", 8),
        freeze_backbone=a.get("freeze", True),
        cls_head=False,
        n_classes=1,
        n_unfrozen=a.get("unfreeze_last", 0),
        n_prior=1 if a.get("use_prior", True) else 0,
    )
    return net.to(device)

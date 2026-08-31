"""Guarded backbone loading.

Wraps `probe.core.load_backbone` with two checks that exist because of a real
failure we hit: on a non-zero CUDA device the loaded model silently produced NaN
for every input.

Root cause: `RopePositionEmbedding3D.periods` is a persistent buffer that arrives
as ALL ZEROS when the model is materialized on a device other than cuda:0. The
forward then computes `angles = 2*pi*coords / periods` -> inf, and `cos(inf)` is
NaN. Nothing in the usual sanity checks catches it:

  * the parameters are fine,
  * no buffer contains NaN (zeros are perfectly finite),
  * raw GPU numerics on that device are exact (fp32 matmul, softmax all correct),

so the failure only surfaces as a NaN loss several layers downstream, which reads
like a diverged optimizer rather than a broken load.

The repair is provably correct rather than a guess: `_init_weights()` regenerates
`periods` as `base ** (2i / (D_head/3))`, which reproduces the exact values stored
in the checkpoint (1.0, 1.586, 2.516, 4.0, ... for base=100). We still warn loudly,
because a degenerate buffer means the checkpoint load did not do what it claimed.

The second check is a one-shot finite forward. It costs ~50 ms and converts a
class of silent-NaN bugs into an immediate, legible error.
"""
from __future__ import annotations

import logging

import torch

from dinov3.eval.medical.probe.core import load_backbone as _load_backbone

logger = logging.getLogger(__name__)


def repair_rope_periods(model) -> bool:
    """Re-initialize degenerate RoPE periods. -> True if a repair was needed."""
    rope = getattr(model, "rope_embed", None)
    if rope is None or not hasattr(rope, "periods"):
        return False
    p = rope.periods
    if not (torch.isnan(p).any() or (p == 0).any()):
        return False
    before = [float(v) for v in p.flatten()[:4]]
    rope._init_weights()
    logger.warning(
        "RoPE periods were degenerate after load (%s...) and have been regenerated as "
        "%s... -- this is the all-zeros-on-non-zero-device failure; forwards would "
        "otherwise have been silently NaN.",
        before, [round(float(v), 3) for v in rope.periods.flatten()[:4]],
    )
    return True


def assert_weights_loaded(model, max_zero_frac=0.02):
    """Raise if most parameters are all-zero, i.e. the checkpoint never actually loaded."""
    params = list(model.named_parameters())
    zeros = [n for n, p in params if float(p.detach().abs().max()) == 0.0]
    if len(zeros) > max_zero_frac * len(params):
        raise RuntimeError(
            f"{len(zeros)}/{len(params)} backbone parameters are all-zero on "
            f"{next(model.parameters()).device} -- the checkpoint did not load. "
            f"First few: {zeros[:5]}"
        )


@torch.no_grad()
def assert_input_sensitive(model, device, shape=(1, 1, 32, 32, 32), seed=0):
    """Two different inputs must give different features.

    This is the guard that matters. A finite-output check is NOT sufficient: a
    zero-weight backbone emits perfectly finite, perfectly CONSTANT features, and a
    decoder trained on top of it will happily converge to a constant prediction that
    looks like an honest negative result. Requiring the output to actually depend on
    the input catches NaN weights, zero weights and a silently-skipped load alike.
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    a = torch.randn(*shape, generator=g).to(device)
    b = torch.randn(*shape, generator=g).to(device)
    fa = model.forward_features(a)["x_norm_clstoken"]
    fb = model.forward_features(b)["x_norm_clstoken"]
    if not (torch.isfinite(fa).all() and torch.isfinite(fb).all()):
        raise RuntimeError(f"backbone produced non-finite features on {device}.")
    if float((fa - fb).abs().max()) < 1e-4:
        raise RuntimeError(
            f"backbone features on {device} do not depend on the input "
            f"(max diff {float((fa - fb).abs().max()):.2e}) -- weights are almost "
            "certainly not loaded."
        )


def load_backbone(config_path, ckpt_path, device="cuda:0", check=True):
    """Load the SSL teacher, verifying it actually loaded.

    Loads on cuda:0 and then moves, because `probe.core.load_backbone` SILENTLY FAILS
    to populate weights when handed a non-zero CUDA device: measured 384/390 parameters
    all-zero on cuda:1 while cuda:0 was correct. Moving an already-loaded model is
    exact, so this costs nothing and removes the failure mode entirely.
    """
    dev = torch.device(device)
    load_dev = torch.device("cuda:0") if dev.type == "cuda" else dev
    model, dtype = _load_backbone(config_path, ckpt_path, str(load_dev))
    if check:
        assert_weights_loaded(model)
        repair_rope_periods(model)
    if str(dev) != str(load_dev):
        # STAGE THROUGH HOST. Peer-to-peer copies are broken on this machine: a
        # cuda:1 -> cuda:0 copy of a 10-element tensor silently returns all zeros,
        # while `torch.cuda.can_device_access_peer` reports True in both directions.
        # A direct `.to("cuda:1")` therefore zeroed 384/390 backbone parameters and
        # produced a network that trained happily to a constant output. Host-staged
        # copies are verified correct. (The SSL training run sidesteps the same
        # hardware issue with NCCL_P2P_DISABLE=1, which does NOT cover plain
        # tensor `.to()` copies -- those are CUDA memcpys, not NCCL collectives.)
        model = model.cpu().to(dev)
    if check:
        assert_input_sensitive(model, dev)
    return model, dtype

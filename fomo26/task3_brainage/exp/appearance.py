"""Appearance corruptions shared by the probe and the augmentation extractor.

Pure functions, no module-level side effects -- `appearance_probe.py` executes work at
import time (no __main__ guard), so importing `corrupt` from it re-ran the entire probe
and died parsing its argv. One definition, imported by both.

These model what separates our 494 SynthSR reconstructions from native clinical
acquisition: B1 inhomogeneity, acquisition noise, and tissue-contrast differences.
Geometry augmentation could never produce any of them.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

KINDS = ['clean', 'bias20', 'bias30', 'bias40', 'noise', 'gamma0.7', 'gamma1.4', 'clinical', 'skew']


def bias_field(shape, strength, rng):
    """Smooth multiplicative inhomogeneity -- the classic MRI B1 artefact."""
    small = rng.normal(0, 1, size=(4, 4, 4))
    f = ndimage.zoom(small, [s / 4 for s in shape], order=3)[:shape[0], :shape[1], :shape[2]]
    f = f / (np.abs(f).max() + 1e-9)
    return 1.0 + strength * f


def _rician(a, s, rng):
    return np.sqrt(np.maximum(a + rng.normal(0, s, a.shape), 0) ** 2
                   + rng.normal(0, s, a.shape) ** 2).astype(np.float32)


def corrupt(arr, kind, rng, thr=None):
    """Apply an appearance corruption. `thr` = background cut, computed if omitted."""
    if kind == 'clean':
        return arr
    if thr is None:
        from fomo26.task3_brainage.data import background_threshold
        thr = background_threshold(arr)
    fg = arr > thr
    p90 = float(np.percentile(arr[fg], 90)) if fg.any() else 1.0
    if kind.startswith('bias'):
        return (arr * bias_field(arr.shape, int(kind[4:]) / 100.0, rng)).astype(np.float32)
    if kind == 'noise':
        return _rician(arr, 0.05 * p90, rng)
    if kind.startswith('gamma'):
        g = float(kind[5:])
        return (p90 * np.power(np.clip(arr, 0, None) / p90, g)).astype(np.float32)
    if kind == 'skew':
        # HEAVY RIGHT TAIL -- the one measured SynthSR-vs-real discrepancy that no
        # other condition here produces. Measured with physics.morphometry's own
        # statistic (skew of foreground/p90), n=48 each:
        #     Task_3 SynthSR (ours)          skew -0.38   p99/p90 1.12
        #     Task_5 real clinical T1w       skew +1.13   p99/p90 1.49
        #     ...same, brain-core masked     skew +0.73   p99/p90 1.35
        # The brain-core row is the right target: about a third of the raw gap is
        # bright scalp/skull fat, which the SynthSeg-stripped val/test volumes do not
        # have. Calibrating to +1.13 would overshoot.
        # Best shipped condition reaches only -0.18, so this is genuinely uncovered.
        # v * (1 + c*(v/p90)^3) at c=0.7 measures skew +0.72, p99/p90 1.31 -- it
        # expands the bright end while leaving CSF/GM essentially untouched, which is
        # what a real T1 tail looks like (vessels, fat, imperfect normalization).
        x = np.clip(arr, 0, None) / p90
        return (arr * (1.0 + 0.7 * np.power(x, 3.0))).astype(np.float32)
    if kind == 'clinical':                 # bias + noise + contrast together
        a = arr * bias_field(arr.shape, 0.30, rng)
        a = _rician(a, 0.04 * p90, rng)
        return (p90 * np.power(np.clip(a, 0, None) / p90, 0.85)).astype(np.float32)
    raise ValueError(kind)

"""ACQUISITION artefacts that live in k-space -- the one class of shift no shipped
condition can produce.

Every one of the 13 shipped augmentation conditions is a VOXEL-DOMAIN operation:
multiplicative bias field, additive Rician noise, gamma contrast, trilinear
thick-slice blur, rotation, mask erosion. None of them can generate a *structured,
non-local* artefact, because a voxel-domain map cannot correlate distant voxels.

Real clinical acquisition produces exactly that:

* **Motion.** A subject moves between shots, so different phase-encode lines are
  acquired with the head in different positions. In k-space that is a per-line
  phase error; in image space it is coherent GHOSTING replicated along the
  phase-encode direction, plus edge blurring. No amount of additive noise or
  smoothing makes a ghost.
* **Gibbs / truncation ringing.** k-space is sampled to a finite extent, so every
  sharp edge (skull-CSF, ventricle wall) rings at the Nyquist period. Trilinear
  interpolation -- which is what our thick-slice condition applies -- SMOOTHS edges;
  truncation OVERSHOOTS them. They are opposite-signed errors.

This matters specifically here because our 494 training volumes are SynthSR
reconstructions, and SynthSR *removes* both by construction: it synthesises a clean
1 mm volume from the input rather than reproducing its artefacts. So the training
pool is guaranteed to have none, and the clinical test set is guaranteed to have
some. That is a structural train/test difference we have never simulated.

`reachable-set` context: per-case mixtures of the shipped conditions span
MAE 4.98-9.95 / r 0.708-0.937 and cannot reach the real attempt-3 point
(12.437 / 0.590). These are candidates for the part that is out of span.
"""
from __future__ import annotations

import numpy as np


def _axis_mask(n, keep, axis, ndim=3):
    w = max(1, int(round(n * keep)))
    lo = (n - w) // 2
    m = np.zeros(n, dtype=bool)
    m[lo:lo + w] = True
    shape = [1] * ndim
    shape[axis] = n
    return m.reshape(shape)


def motion(arr, rng, n_shots=6, max_shift=2.5, pe_axis=1):
    """Inter-shot rigid displacement written as a per-k-space-line phase error.

    A translation by d is a linear phase ramp in k-space. Real multi-shot sequences
    interleave phase-encode lines across shots, so line `j` belongs to shot
    `j % n_shots`; if the head is displaced by d_s during shot s, every line of that
    shot carries `exp(-2*pi*i*<k, d_s>)` while the others do not. Reconstructing the
    inconsistent k-space is what produces discrete ghosts along `pe_axis`.

    Shot 0 is the reference (zero displacement) so the brain does not translate as a
    whole -- `center_in_box` would silently undo that and we would be measuring
    nothing. Displacements are ~2.5 voxels, a cooperative-but-restless subject.
    """
    sh = arr.shape
    K = np.fft.fftn(arr.astype(np.float64))
    g = np.meshgrid(*[np.fft.fftfreq(n) for n in sh], indexing="ij")
    shot = np.arange(sh[pe_axis]) % n_shots
    disp = rng.normal(0.0, max_shift, size=(n_shots, 3))
    disp[0] = 0.0
    phase = np.zeros(sh, dtype=np.float64)
    for s in range(1, n_shots):
        sel = np.where(shot == s)[0]
        if sel.size == 0:
            continue
        idx = [slice(None)] * 3
        idx[pe_axis] = sel
        idx = tuple(idx)
        ramp = -2.0 * np.pi * (g[0] * disp[s, 0] + g[1] * disp[s, 1] + g[2] * disp[s, 2])
        phase[idx] = ramp[idx]
    return np.abs(np.fft.ifftn(K * np.exp(1j * phase))).astype(np.float32)


def gibbs(arr, keep=0.75):
    """Truncate k-space to `keep` of its extent per axis -> ringing at every edge.

    keep=0.75 is a realistic clinical matrix against a 1 mm SynthSR grid, and it is
    deliberately mild: the point is to make the RINGING dominant, not to blur. Heavy
    truncation would just reproduce the thick-slice condition we already ship.
    """
    K = np.fft.fftshift(np.fft.fftn(arr.astype(np.float64)))
    m = np.ones(arr.shape, dtype=bool)
    for ax, n in enumerate(arr.shape):
        m &= _axis_mask(n, keep, ax)
    return np.abs(np.fft.ifftn(np.fft.ifftshift(K * m))).astype(np.float32)


def severe(arr, rng, thick=4.0, thick_axis=2):
    """COMPOSITION, not a new kind: clinical appearance + thick slices + motion.

    The reachable-set search ran over per-case mixtures of SINGLE conditions and
    could not get worse than MAE 9.98 / r 0.708. A real scan does not pick one
    corruption -- it has bias AND noise AND thick slices AND motion at once, and
    those compose non-linearly through the normalisation. This tests whether the
    unreachable residual is a matter of KIND (a shift we cannot generate) or of
    SEVERITY (shifts we can generate but never stacked).
    """
    from scipy import ndimage

    from fomo26.task3_brainage.exp.appearance import corrupt

    a = corrupt(arr, "clinical", rng)
    if thick > 1.0:
        z = [1.0, 1.0, 1.0]
        z[thick_axis] = 1.0 / thick
        lo = ndimage.zoom(a, z, order=1)
        back = [s / l for s, l in zip(a.shape, lo.shape)]
        a = ndimage.zoom(lo, back, order=1)[: a.shape[0], : a.shape[1], : a.shape[2]]
        if a.shape != arr.shape:                      # zoom can be off by one voxel
            pad = [(0, s - c) for s, c in zip(arr.shape, a.shape)]
            a = np.pad(a, pad, mode="edge")
    return motion(a, rng, max_shift=2.0)


def motion_masked(arr, rng):
    """Motion, then the ORIGINAL brain mask -- isolating intra-brain damage.

    Ghosting puts signal in the background, which raises `background_threshold`, changes
    the brain mask and moves `center_in_box` (measured: median 4.6 voxels, max 13.3). So
    plain `motion` confounds two effects, and they have different fixes.

    This is also the DEPLOYMENT-realistic condition: Task 3 val/test volumes arrive
    SynthSeg skull-stripped, so a real scan's background ghosts are masked away before
    the model sees them. What survives the strip is the intra-brain blurring and
    structured duplication -- which no voxel-domain condition reproduces either.

    Masking with the CLEAN mask (not one recomputed on the corrupted volume) is the
    conservative choice: it holds geometry exactly fixed, so any remaining damage is
    attributable to motion alone.
    """
    from fomo26.task3_brainage.data import background_threshold
    m = arr > background_threshold(arr)
    return np.where(m, motion(arr, rng), 0.0).astype(np.float32)


KINDS = ["motion", "gibbs", "severe", "motion_masked"]


def apply(arr, kind, rng):
    if kind == "motion":
        return motion(arr, rng)
    if kind == "gibbs":
        return gibbs(arr)
    if kind == "severe":
        return severe(arr, rng)
    if kind == "motion_masked":
        return motion_masked(arr, rng)
    raise ValueError(kind)

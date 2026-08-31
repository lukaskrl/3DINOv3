"""Container-side inference for the candidate-ROI cascade.

Separate from `inference.py` (the 1 mm whole-brain sliding-window path) because the
cascade is a different algorithm: propose -> classify ROIs -> aggregate, rather than
tile the whole brain.

The one non-obvious piece is the **shared frozen prefix**. With `unfreeze_last=12`,
blocks 0-11 are identical in every fold (they were never trained) while blocks 12-23
differ. So the prefix is computed ONCE per modality and fanned out to all K fold
tails:

    naive   K x M x 24 blocks   = 5 x 3 x 24 = 360 block-evals per ROI
    shared  M x 12 + K x M x 12 = 36 + 180   = 216 block-evals per ROI   (-40%)

That saving is why a 5-fold ensemble is affordable inside the challenge's 120 s/case
budget. It is also why we picked 12 unfrozen blocks over 24: at full fine-tuning
nothing is shareable and the ensemble costs 5x.

Scoring reproduces the validated rule exactly (`sweep_cascade.py`): per-ROI
`cc0.5_conf` -- the mean probability inside the largest connected component above
0.5, scaled by that component's volume -- then max over proposals. A loose top-k
mean was the original rule and scored 0.538 because 50 voxels out of 442,368 is the
99.99th percentile, so any stray blob reads 1.0.

The K members are then combined by averaging their per-ROI SCORES (`score_agg`).
Averaging their MAPS first, which is what this file did until 2026-08-18, turns the
0.5 threshold into a per-voxel majority vote and scored WORSE out-of-fold than a
single member (0.957 vs 0.962; `oof_ensemble.py`). See `CascadePredictor.agg`.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from dinov3.eval.medical.seg.model_dense import _grid_pad
from fomo26.task1_infarct.cascade import extract, propose, proposer_kw
from fomo26.task1_infarct.model import _reshape_tap


@torch.no_grad()
def prefix_tokens(bb, x, stride, split, taps):
    """Patch-embed + blocks[0:split]. -> (sequence, dims, {tap_idx: map}).

    Identical across the fold ensemble, so this runs once per modality per ROI.
    """
    pe = bb.patch_embed
    w, b = pe.proj.weight, pe.proj.bias
    k = w.shape[-1]
    ns = bb.n_storage_tokens

    pads = []
    for L in x.shape[2:]:
        _, pad = _grid_pad(L, k, stride)
        p0 = pad // 2
        pads.append((p0, pad - p0))
    if any(p0 or p1 for p0, p1 in pads):
        x = F.pad(x, [v for pair in reversed(pads) for v in pair], value=-1.0)

    feat = F.conv3d(x, w, b, stride=stride)
    B, C, D, H, W = feat.shape
    tok = feat.permute(0, 2, 3, 4, 1).reshape(B, D * H * W, C)
    seq = [(bb.cls_token + 0 * bb.mask_token).expand(B, -1, -1)]
    if ns > 0:
        seq.append(bb.storage_tokens.expand(B, -1, -1))
    seq.append(tok)
    xx = torch.cat(seq, dim=1)

    outs = {}
    for i in range(split):
        rope = bb.rope_embed(D=D, H=H, W=W) if bb.rope_embed is not None else None
        xx = bb.blocks[i](xx, rope)
        if i in taps:
            outs[i] = _reshape_tap(bb.norm(xx), B, D, H, W, ns)
    return xx, (B, D, H, W, ns), outs


@torch.no_grad()
def tail_tokens(bb, xx, dims, taps, split, prefix_outs, blocks=None):
    """blocks[split:] for ONE fold, completing the tap set.

    `blocks` lets a fold supply ONLY its own trained tail while sharing the frozen
    prefix module. Deep-copying a whole ViT-L per fold costs 1.36 GB x K when just
    12 of 24 blocks actually differ -- 21.8 GB for a 15-model ensemble, most of it
    identical weights.
    """
    B, D, H, W, ns = dims
    outs = dict(prefix_outs)
    depth = len(bb.blocks)
    blks = blocks if blocks is not None else [bb.blocks[i] for i in range(split, depth)]
    for j, i in enumerate(range(split, depth)):
        rope = bb.rope_embed(D=D, H=H, W=W) if bb.rope_embed is not None else None
        xx = blks[j](xx, rope)
        if i in taps:
            outs[i] = _reshape_tap(bb.norm(xx), B, D, H, W, ns)
    return [outs[t] for t in taps]


def roi_score(prob, voxel_mm3, stat="cc0.5_conf", thr=0.5, smooth_sigma=1.0,
              cap_mm3=2000.0):
    """One ROI probability map -> scalar. Mirrors `sweep_cascade.roi_stats`."""
    ps = ndimage.gaussian_filter(prob, sigma=smooth_sigma) if smooth_sigma else prob
    # top-k mean, the ONLY supported stat that is not volume-scaled. Must be computed
    # BEFORE the `n == 0` early return, or an ROI with no voxel above `thr` would score 0
    # instead of its actual top-k mean. Mirrors `sweep_cascade.roi_stats` exactly.
    #
    # Needed because `cc0.5_conf`/`cc0.5_mm3`/`mass` all scale by the PREDICTED blob
    # volume against a 2000 mm^3 cap tuned on the Methods backbone. The patch-8 Open
    # model localises correctly but predicts SMALL blobs (Dice 0.02-0.25), so that cap
    # divided true detections by 4-25x -- sub-10 scored 0.028 off a 79 mm^3 blob at
    # max_in_gt 0.991 -- while a confident false positive with a 2416 mm^3 blob passed at
    # full weight. MEASURED on open_v6_gentle: top200|max 0.962 vs cc0.5_conf|max 0.885.
    if stat.startswith("top"):
        k = int(stat[3:])
        flat = np.sort(ps.ravel())
        return float(flat[-min(k, flat.size):].mean())
    hot = ps >= thr
    lab, n = ndimage.label(hot)
    if n == 0:
        return 0.0
    sizes = np.bincount(lab.ravel())[1:]
    j = int(np.argmax(sizes))
    big_mm3 = float(sizes[j] * voxel_mm3)
    if stat == "cc0.5_mm3":
        return big_mm3
    if stat == "mass":
        return float(ps[hot].sum() * voxel_mm3)
    # cc0.5_conf (default): confident AND spatially coherent
    return float(ps[lab == (j + 1)].mean() * min(big_mm3, cap_mm3) / cap_mm3)


class CascadePredictor:
    """K fold models over a shared frozen prefix -> one scalar per case."""

    def __init__(self, backbones, nets, meta, device="cuda:0",
                 dtype=torch.bfloat16, n_candidates=None, tta_flips=False, tails=None):
        self.backbones = backbones          # len K, or len 1 when fully frozen
        self.tails = tails                  # optional per-fold trained tail blocks
        self.nets = [n.eval() for n in nets]
        self.meta = meta
        self.device = device
        self.dtype = dtype
        self.roi = tuple(meta["roi"])
        self.stride = int(meta["stride"])
        self.n_candidates = int(n_candidates or meta.get("n_candidates", 50))
        # Proposer geometry, read from meta so the container proposes EXACTLY as
        # training did. Absent keys fall back to the historical defaults, so every
        # container packaged before this existed keeps its behaviour.
        self.prop_kw = proposer_kw(meta)
        self.stat = meta.get("score_stat", "cc0.5_conf")
        # Channel bookkeeping. The backbone is in_chans=1 and is run once PER MODALITY,
        # so a prior channel must never be tokenized -- it is not an MR contrast and the
        # ViT has never seen its distribution. It is injected by the decoder's conv stem
        # instead (see model.MultiModalDenseLesionNet.n_prior).
        self.n_prior = int(meta.get("n_prior", 0))
        self.n_modalities = int(meta.get("n_modalities", len(meta.get("modalities", [])) or 0))
        # How the K members are combined. MEASURED out-of-fold (oof_ensemble.py, 3 seeds
        # x 5 folds): score_avg 1.000, map_avg 0.957 -- map_avg does not even beat its own
        # best member (0.962), because averaging the maps BEFORE the 0.5 threshold makes
        # the ensemble a majority vote: a lesion found by a minority peaks at m/K and is
        # deleted outright (sub-10 peaked at exactly 0.333 and scored 0.0). The failure
        # scales with K -- at 15 members a lesion needs 8 of them to agree per voxel.
        # Defaults to score_avg so a meta.json written before this key existed still gets
        # the measured-better rule rather than silently keeping the old one.
        self.agg = meta.get("score_agg", "score_avg")
        # WHICH head is pooled into the case score, and HOW the proposals are
        # combined. MEASURED offline over all 15 trained runs from the cached
        # per-ROI sweeps (`sweep_stats_n50.json`), median AUROC:
        #     logit|mean5 0.971 · logit|mean10 0.962 · logit|max 0.942
        #     cc0.5_conf|max 0.875  <- what shipped as attempts 1 and 2
        # The margin is ~+0.10 and holds on nearly every run individually, which is
        # a far stronger basis than any single cell of the 160-cell scoring grid on
        # 21 saturated cases. It is NOT the 1 mm whole-brain cls head, which reads
        # confounds (spearman vs Dice -0.17); the cascade's per-ROI head asks "is
        # there a lesion in THIS 48 mm ROI at 0.5 mm", correlates +0.54 with Dice,
        # and lands its top proposal on the lesion 12/12 vs the seg rule's 11/12.
        # Sanity check that it is not simply a better confound reader: the two
        # broken Open-backbone runs score ~0.54 under it, i.e. it does not rescue a
        # model that learned nothing.
        # `mean5` over `max` is variance reduction, not tuning: one spurious high
        # proposal on a negative case destroys `max`, and averaging the best five
        # costs a true positive almost nothing because the lesion ROI dominates.
        self.read_out = meta.get("read_out", "seg")
        self.case_agg = meta.get("case_agg", "max")
        self.smooth = float(meta.get("smooth_sigma", 1.0))
        depth = len(self.backbones[0].blocks)
        self.split = max(0, depth - int(meta.get("n_unfrozen", 0)))
        self.taps = self.nets[0].taps
        self.voxel_mm3 = float(np.prod(meta["spacing"]))
        self.tta_flips = bool(tta_flips)

    @torch.no_grad()
    def _roi_eval(self, img):
        """(M, *roi) -> (probability maps, cls logits), backbone prefix computed once.

        Both read-outs come out of the SAME forward pass -- the logit is an attention
        pooling over the decoder features the segmentation map is built from -- so
        `read_out="cls"` costs nothing extra against the 120 s/case budget.

        With `tta_flips`, each ROI is additionally evaluated under in-plane mirror
        flips and the predictions un-flipped before averaging. Variance reduction is
        the one lever we can pull that does NOT depend on 21-case model selection --
        our local set is saturated (11/13 clean separations) so any tuning gain is
        unmeasurable, whereas averaging over symmetries is reliable a priori.

        Flips are label-preserving here: infarct PRESENCE is laterality-invariant.
        (They would not be for a task with left/right classes.) The logit needs no
        un-flipping: it is a scalar over the whole ROI.
        """
        variants = [(img, None)]
        if self.tta_flips:
            variants += [(np.ascontiguousarray(np.flip(img, axis=1)), 1),
                         (np.ascontiguousarray(np.flip(img, axis=2)), 2)]
        maps, logits = [], []
        for arr, ax in variants:
            p_k, l_k = self._roi_outputs(arr)
            for p in p_k:
                maps.append(np.flip(p, axis=ax - 1) if ax else p)
            logits += l_k
        return maps, logits

    @torch.no_grad()
    def _roi_probs(self, img):
        """(M, *roi) -> list of K probability maps. Kept for `oof_ensemble.py`."""
        return self._roi_eval(img)[0]

    @torch.no_grad()
    def _roi_probs_single(self, img):
        return self._roi_outputs(img)[0]

    @torch.no_grad()
    def _roi_logits(self, img):
        """-> list of K classification logits for this ROI (None where untrained).

        The cls head is an attention pooling over the deepest decoder features, so it
        answers "is there a lesion in this ROI" without committing to WHERE. Kept
        available for measurement (`oof_cls.py`) because on the 1 mm whole-brain model
        the analogous logit outscored the segmentation-pooled rule out-of-fold (0.928
        vs 0.817) while being anti-correlated with Dice -- i.e. it wins by not being
        lesion-driven, which is worth quantifying before trusting or discarding it.
        """
        return self._roi_outputs(img)[1]

    @torch.no_grad()
    def _roi_outputs(self, img):
        """-> (K probability maps, K cls logits). One shared prefix, K tails."""
        x = torch.from_numpy(img)[None].to(self.device)
        M = (self.n_modalities or x.shape[1]) if self.n_prior else x.shape[1]
        prior = x[:, M:M + self.n_prior] if self.n_prior else None
        with torch.autocast("cuda", dtype=self.dtype):
            # prefix once per modality (weights identical across folds)
            pref = [prefix_tokens(self.backbones[0], x[:, m:m + 1], self.stride,
                                  self.split, self.taps) for m in range(M)]
            probs, logits = [], []
            for k, net in enumerate(self.nets):
                bb = self.backbones[k if len(self.backbones) > 1 else 0]
                blks = self.tails[k] if self.tails is not None else None
                per_mod = [tail_tokens(bb, xx.clone(), dims, self.taps, self.split, outs, blks)
                           for (xx, dims, outs) in pref]
                tokens = [torch.cat([mod[t] for mod in per_mod], dim=1)
                          for t in range(len(self.taps))]
                out = net.decode(tokens, x.shape[2:], prior)
                seg = out["seg"]
                seg = seg[0] if isinstance(seg, list) else seg
                probs.append(torch.sigmoid(seg.float())[0, 0].cpu().numpy())
                lg = out.get("logit")
                logits.append(None if lg is None else float(lg.float().flatten()[0]))
        return probs, logits

    def score_case(self, case, tiebreak=0.0):
        """-> (case score, per-proposal scores). Aggregation = max over proposals.

        `tiebreak` (DISABLED by default, and it should stay that way) would add a tiny
        multiple of the physics score to rank cases that score exactly 0.0 -- which is
        every case with no cluster above 0.5 anywhere. On the finetuning set that block
        was all 8 negatives plus sub-09, 9 of 21 cases mutually tied.

        MEASURED: both candidate tiebreak signals -- the model's own sub-threshold peak,
        and the DWI/ADC mismatch percentile -- rank sub-09 BELOW all eight negatives, so
        enabling either turns 8 half-credit pairs into 8 zero-credit pairs and costs
        exactly 8*0.5/104 = 0.038 AUROC (0.962 -> 0.923, reproduced both ways). Ties at
        half credit beat a tiebreak that is anti-correlated. Kept as a parameter rather
        than deleted because the evidence is a single positive case; if a future run has
        more cases landing in the tied block, retest before trusting either direction.
        """
        if self.n_prior and case.images.shape[0] == self.n_modalities:
            # Compute the mismatch map ONCE and use it for both jobs it does here --
            # ranking the proposals and forming the prior channel. `propose` would
            # recompute it, and a brain-scale gaussian filter is not free against a
            # 120 s/case budget.
            from fomo26.task1_infarct.candidates import local_maxima
            from fomo26.task1_infarct.physics import mismatch_map
            sc, mk = mismatch_map(case, **self.prop_kw)
            coords, _ = local_maxima(sc, mk, case.spacing, 8.0)
            coords = coords[:self.n_candidates]
            pr = np.tanh(np.where(mk, np.nan_to_num(sc), 0.0) / 3.0).astype(np.float32)
            case.images = np.concatenate([case.images, pr[None]], 0)
        else:
            coords, _ = propose(case, self.n_candidates, **self.prop_kw)
        per_roi = []
        for c in coords:
            img, _ = extract(case, c, self.roi)
            probs, logits = self._roi_eval(img)
            if self.read_out == "cls":
                # the K members' logits for this ROI, averaged (score_avg by nature --
                # there is no map to average, so `score_agg` does not apply here)
                vals = [v for v in logits if v is not None]
                if not vals:
                    raise RuntimeError(
                        "read_out='cls' but no fold model has a classification head; "
                        "retrain with --cls_head or ship read_out='seg'")
                per_roi.append(float(np.mean(vals)))
            elif self.agg == "map_avg":
                # average the maps, then score once (a per-voxel majority vote)
                per_roi.append(roi_score(np.mean(probs, axis=0), self.voxel_mm3,
                                         self.stat, smooth_sigma=self.smooth))
            else:
                # score each member's own map, then average the scores: a lesion only
                # one member sees still contributes 1/K instead of being zeroed
                per_roi.append(float(np.mean([
                    roi_score(p, self.voxel_mm3, self.stat, smooth_sigma=self.smooth)
                    for p in probs])))
        if not per_roi:
            return 0.0, []
        if self.case_agg.startswith("mean"):
            k = min(int(self.case_agg[4:] or 5), len(per_roi))
            return float(np.sort(per_roi)[-k:].mean()), per_roi
        if not tiebreak:
            return max(per_roi), per_roi
        # only reachable when a tiebreak is explicitly asked for: computing physics for
        # every case cost a full brain-scale gaussian filter against a 120 s/case budget
        from fomo26.task1_infarct.physics import features as physics_features
        phys = float(np.clip(physics_features(case)["p99"] / 5.0, 0.0, 1.0))
        return max(per_roi) + tiebreak * phys, per_roi

"""Downstream 3D segmentation: train a UNETR decoder on frozen (or finetuned)
DINOv3-3D features, evaluate with sliding-window inference + per-class Dice.

  PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 NCCL_P2P_DISABLE=1 \
    ./env/bin/python -m dinov3.eval.medical.seg.run_seg \
      --run_dir work_dir/alldata_ssl --task acdc_seg --checkpoint 59999 \
      --epochs 40 --freeze
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from monai.data import decollate_batch
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.transforms import AsDiscrete

from dinov3.eval.medical.probe.core import load_backbone
from dinov3.eval.medical.probe.run import group_split, cap_cases
from dinov3.eval.medical.seg.tasks_seg import get_seg_task
from dinov3.eval.medical.seg.data import make_loaders
from dinov3.eval.medical.seg.model import DinoUNETRSeg
from dinov3.eval.medical.seg.model_dense import DinoDenseSeg
import os

# Dataset / repo roots are machine specific; override via the environment.
REPO_ROOT = os.environ.get("REPO_ROOT", str(Path(__file__).resolve().parents[4]))

# decoders that use the DINOv3 backbone vs standalone baseline nets (no backbone load)
DINO_DECODERS = ("dense", "unetr", "vitadapter")
BASELINE_DECODERS = ("swin_unetr", "dynunet")


def build_model(decoder, backbone, n_classes, roi, freeze, dtype, swin_weights=None,
                grad_checkpoint=False):
    if decoder == "dense":
        return DinoDenseSeg(backbone, n_classes=n_classes, freeze_backbone=freeze,
                            autocast_dtype=dtype)
    if decoder == "unetr":
        return DinoUNETRSeg(backbone, n_classes=n_classes, freeze_backbone=freeze,
                            autocast_dtype=dtype)
    if decoder == "vitadapter":
        # heavyweight hybrid: from-scratch CNN SpatialPriorModule fused into the ViT via
        # deformable injector/extractor -> UNETR head (lazy import: pulls in MSDeformAttn)
        from dinov3.eval.medical.seg.model_vitadapter import ViTAdapterUNETRHead
        return ViTAdapterUNETRHead(backbone, n_classes=n_classes, freeze_backbone=freeze,
                                   autocast_dtype=dtype, with_cp=grad_checkpoint)
    # --- standalone baselines (identical pipeline, different MODEL) ---
    from dinov3.eval.medical.seg.model_baselines import SwinUNETRSeg, DynUNetSeg
    if decoder == "swin_unetr":
        return SwinUNETRSeg(n_classes, roi=roi, pretrained=swin_weights, autocast_dtype=dtype)
    if decoder == "dynunet":
        return DynUNetSeg(n_classes, roi=roi, autocast_dtype=dtype)
    raise ValueError(f"unknown decoder '{decoder}'")


def make_scheduler(opt, warmup_epochs, total_epochs, min_lr_scale=0.01):
    """Linear warmup -> cosine decay to min_lr_scale*base_lr, stepped per epoch."""
    import math

    def lr_lambda(ep):                                  # ep is 0-based epoch index
        if warmup_epochs > 0 and ep < warmup_epochs:
            return (ep + 1) / warmup_epochs
        if total_epochs <= warmup_epochs:
            return 1.0
        prog = (ep - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        return min_lr_scale + (1 - min_lr_scale) * 0.5 * (1 + math.cos(math.pi * prog))

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


@torch.no_grad()
def _infer_probs(model, img, roi, sw_batch_size, device, overlap, tta_axes):
    """Sliding-window inference -> softmax probs (1,C,D,H,W) on CPU. Optional
    test-time augmentation by flipping over `tta_axes` (spatial axis idx into the
    (D,H,W) volume, i.e. +2 for the tensor's flip dim); each flipped pass is undone
    and the probabilities averaged. Only flip axes the TRAINING pipeline also
    flipped -> the model is invariant to them and laterality/level labels are not
    corrupted (never TTA-mirror L<->R for *_left/*_right or vertebra-level tasks)."""
    def _sw(x):
        logits = sliding_window_inference(
            x, roi, sw_batch_size=sw_batch_size, predictor=model, overlap=overlap,
            mode="gaussian", sw_device=device, device="cpu")
        return torch.softmax(logits.float(), dim=1)
    probs = _sw(img)
    n = 1
    for ax in tta_axes:
        d = ax + 2                                  # (B,C,D,H,W): spatial axis -> tensor dim
        probs = probs + torch.flip(_sw(torch.flip(img, dims=[d])), dims=[d])
        n += 1
    return probs / n


@torch.no_grad()
def evaluate(model, loader, roi, n_classes, device, dtype, sw_batch_size=4,
             overlap=0.5, tta_axes=(), native=False, binarize=False, return_extra=False):
    """Per-class Dice from the argmax prediction (no C-channel one-hot -> scales to
    100+ classes). Sliding-window output is stitched on CPU to avoid OOM on large
    volumes. A class is scored for a case only if present in that case's GT; a
    present-but-unpredicted class scores 0.

    native=True -> resample the prediction back onto the ORIGINAL (un-resampled) GT
    grid and score there, so the Dice matches the published (native-resolution)
    evaluation protocol. Otherwise scores in the pipeline's resampled space.

    binarize must mirror the task's `binarize` flag: the native path reloads the RAW
    label file, which for instance-labelled datasets (RibFrac: values 1..N, one per
    fracture) still carries the pre-binarization values the train/val pipeline maps
    away. Without it the binary prediction is scored against instance #1 alone and
    every other correctly-found lesion counts as a false positive.

    TWO aggregations are computed from the SAME per-case/per-class Dice values, and
    they are NOT interchangeable:

      mean_dice (class-first)  mean over classes of (mean over the cases containing
                               that class). Every class carries equal weight no
                               matter how rare it is. This is the historical headline
                               of this harness -- all earlier final_metrics.csv files
                               are this number.
      case_dice (case-first)   mean over cases of (mean over the classes present in
                               that case). Every CASE carries equal weight. This is
                               what challenge leaderboards report -- AMOS22 averages
                               "over each label and case (num_cases * 2 scores -> 2
                               scores)", i.e. reduce to one score per case first.

    They diverge whenever a class is both rare and hard (AMOS `prostate_uterus` is
    sex-dependent, so it is absent from roughly half the cases): class-first gives it
    a full 1/n_classes vote, case-first only lets it speak in the cases that have it.
    Quote case_dice against published figures; quote mean_dice against this harness's
    own history.

    return_extra=True -> (mean, per_class, extra) where extra carries case_dice and
    the per-case breakdown. Default stays a 2-tuple so existing callers keep working."""
    model.eval()
    dice_sum = np.zeros(n_classes - 1)
    dice_cnt = np.zeros(n_classes - 1)
    case_means = []
    for batch in loader:
        img = batch["image"]                       # MetaTensor; sliding-window moves windows to GPU
        probs = _infer_probs(model, img, roi, sw_batch_size, device, overlap, tta_axes)
        pred = probs[0].argmax(0)                  # (D,H,W) int on CPU (resampled grid)
        if native:
            lab, pred = _to_native(pred, img, batch["label"], binarize,
                                   native_path=batch.get("label_native"))
        else:
            lab = batch["label"][0, 0].long()      # (D,H,W) int on CPU (resampled grid)
        this_case = []
        for c in range(1, n_classes):
            g = lab == c
            gs = int(g.sum())
            if gs == 0:
                continue                           # class absent in this case's GT -> skip
            p = pred == c
            inter = int((p & g).sum())
            d = 2 * inter / (int(p.sum()) + gs + 1e-8)
            dice_sum[c - 1] += d
            dice_cnt[c - 1] += 1
            this_case.append(d)
        if this_case:                              # a case with no foreground GT at all
            case_means.append(float(np.mean(this_case)))
    per_class = dice_sum / np.maximum(dice_cnt, 1)
    mean = float(per_class[dice_cnt > 0].mean()) if (dice_cnt > 0).any() else 0.0
    if not return_extra:
        return mean, per_class
    extra = {"case_dice": float(np.mean(case_means)) if case_means else 0.0,
             "case_dice_std": float(np.std(case_means)) if case_means else 0.0,
             "per_case": case_means,
             "cases_per_class": dice_cnt.astype(int).tolist()}
    return mean, per_class, extra


_NATIVE_CACHE = {}


@torch.no_grad()
def _to_native(pred, img, label_batch, binarize=False, native_path=None):
    """Resample an integer prediction from the (resampled, cropped) network grid back
    onto the ORIGINAL label grid, and load the original label at native resolution.
    Uses MetaTensor affines: the pred inherits the network-input affine (which encodes
    resample+orientation+foreground-crop), the target is the raw label's own affine.
    Returns (native_label (D,H,W) long, native_pred (D,H,W) long) on CPU.

    `binarize` mirrors the task flag and MUST match the training pipeline's Lambdad
    (label>0 -> 1); the raw file is otherwise still instance-labelled (see evaluate).

    `native_path` overrides the label the network was fed. Load-bearing for PRE-RESAMPLED
    tasks: there `label_batch`'s own filename is the resampled copy, so without this the
    "native" Dice would be scored on the resampled grid and silently stop matching the
    published protocol. tasks_seg carries the original path as `label_native`."""
    from monai.data import MetaTensor
    from monai.transforms import LoadImage, EnsureChannelFirst, Orientation, SpatialResample
    lab_path = native_path if native_path else label_batch.meta["filename_or_obj"]
    if isinstance(lab_path, (list, tuple)):
        lab_path = lab_path[0]
    key = (lab_path, bool(binarize))
    if key not in _NATIVE_CACHE:
        raw = LoadImage(image_only=True)(lab_path)
        raw = EnsureChannelFirst()(raw)
        raw = Orientation(axcodes="RAS")(raw)          # match the pipeline's orientation
        if binarize:                                   # same map as data.build_transforms
            # rebuild explicitly so the affine/meta survive the comparison op
            raw = MetaTensor((raw > 0).float(), affine=raw.affine, meta=raw.meta)
        _NATIVE_CACHE[key] = raw
    raw = _NATIVE_CACHE[key]                            # (1,D0,H0,W0) MetaTensor, native grid
    src_affine = img.affine if hasattr(img, "affine") else img.meta["affine"]
    if src_affine.ndim == 3:                            # batched (B,4,4) -> take the single item
        src_affine = src_affine[0]
    pred_mt = MetaTensor(pred[None].float(), affine=src_affine)   # (1,D,H,W) on net grid
    # zeros padding: regions the foreground-crop removed are air -> background, not
    # an edge label (border padding would smear a boundary class over the whole margin)
    res = SpatialResample(mode="nearest", padding_mode="zeros")
    pred_nat = res(pred_mt, dst_affine=raw.affine, spatial_size=raw.shape[1:])
    return raw[0].long(), pred_nat[0].long()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default=f"{REPO_ROOT}/work_dir/alldata_ssl")
    ap.add_argument("--config", default=None)
    ap.add_argument("--task", default="acdc_seg")
    ap.add_argument("--checkpoint", default="59999")
    ap.add_argument("--freeze", action="store_true", help="freeze backbone (frozen-probe seg)")
    ap.add_argument("--finetune", dest="freeze", action="store_false")
    ap.set_defaults(freeze=True)
    ap.add_argument("--scratch", action="store_true",
                    help="random-init the DINO backbone (no-pretraining control); implies --finetune")
    ap.add_argument("--decoder", choices=["dense", "unetr", "vitadapter", "swin_unetr", "dynunet"],
                    default="dense",
                    help="default dense (lightweight conv decoder over DINO features only -- the "
                         "head the frozen protocol is meant to report, see model_dense.py). "
                         "dense/unetr/vitadapter = DINOv3-backbone heads; swin_unetr/dynunet = "
                         "standalone baseline nets in the SAME pipeline (model comparison, no "
                         "DINO backbone)")
    ap.add_argument("--swin_weights", default=None,
                    help="optional path to SwinUNETR self-supervised weights (foundation-model arm)")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--warmup_epochs", type=int, default=0, help="linear LR warmup epochs")
    ap.add_argument("--val_every", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--num_samples", type=int, default=2,
                    help="patches cropped per volume; GPU batch = batch_size * num_samples. "
                         "nnU-Net's batch of 2 is 2 DIFFERENT volumes (batch_size 2, "
                         "num_samples 1); the historical default here is 2 crops of the SAME "
                         "volume (batch_size 1, num_samples 2), which correlates the samples "
                         "that batch-Dice pools over. Steps/epoch = n_train / batch_size, so "
                         "halving num_samples halves samples/epoch -- scale --epochs to match.")
    ap.add_argument("--sw_batch_size", type=int, default=4, help="sliding-window val batch (fills GPU at eval)")
    ap.add_argument("--overlap", type=float, default=0.5, help="sliding-window overlap at FINAL eval")
    ap.add_argument("--val_overlap", type=float, default=0.25,
                    help="cheaper sliding-window overlap for during-training val (model selection)")
    ap.add_argument("--tta", action="store_true",
                    help="test-time flip aug over the training flip axes (safe: no L<->R); only used at "
                         "FINAL eval when --final_full_eval is set")
    ap.add_argument("--final_full_eval", action="store_true",
                    help="run the heavy native+TTA+overlap stack at the FINAL best-ckpt eval. Default OFF: "
                         "the final eval mirrors the light per-epoch val (val_overlap, no TTA) so its memory "
                         "spike can't OOM-kill the process before wandb finishes.")
    ap.add_argument("--native_eval", action="store_true",
                    help="score Dice in native GT resolution (matches published protocol)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--backbone_lr_scale", type=float, default=0.1)
    ap.add_argument("--n_max", type=int, default=0)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--cache_rate", type=float, default=1.0)
    ap.add_argument("--cache_num", type=int, default=0, help="max cached TRAIN volumes (0=all; caps RAM)")
    ap.add_argument("--val_cache_num", type=int, default=0, help="max cached VAL volumes (0=all)")
    ap.add_argument("--patience", type=int, default=3,
                    help="early-stop after N consecutive val checks with no >min_delta gain (0=off)")
    ap.add_argument("--min_delta", type=float, default=0.001,
                    help="min mean_dice improvement (over best) that counts as progress")
    ap.add_argument("--resume", action="store_true",
                    help="resume training from out/last.pt (model+optimizer+scheduler+epoch) if present; "
                         "harmless no-op on a fresh run. Lets a killed/crashed run continue where it stopped.")
    ap.add_argument("--eval_only", action="store_true",
                    help="skip training entirely: load out/best.pt and run only the final eval "
                         "(finalize an interrupted-but-converged run without retraining)")
    ap.add_argument("--grad_checkpoint", action="store_true",
                    help="gradient-checkpoint the vitadapter interaction blocks + spatial "
                         "prior (with_cp). Trades ~recompute time for memory; required at "
                         "roi (192,160,64) with GPU batch 2, which otherwise OOMs a 48GB card")
    ap.add_argument("--overwrite", action="store_true",
                    help="allow writing into an --out that already holds a DIFFERENT run's "
                         "results. Off by default: run_seg refuses rather than clobber "
                         "best.pt / metrics.csv / final_metrics.csv of a past experiment.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pixdim", type=float, nargs=3, default=None,
                    metavar=("X", "Y", "Z"),
                    help="override the task's registry spacing (mm). e.g. --pixdim 1.5 1.5 1.5 "
                         "forces isotropic 1.5mm regardless of the task default")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None)
    ap.add_argument("--wandb", action="store_true", help="log to Weights & Biases")
    ap.add_argument("--wandb_project", default="3Ddinov3-downstream")
    ap.add_argument("--wandb_entity", default=None)
    ap.add_argument("--wandb_name", default=None, help="default <run>/<task>/<frozen|ft>")
    args = ap.parse_args()
    if args.scratch:                                 # random-init control trains the whole backbone
        args.freeze = False

    run_dir = Path(args.run_dir)
    config_path = args.config or str(run_dir / "config.yaml")
    ckpt = str(run_dir / "eval" / f"training_{args.checkpoint}" / "teacher_checkpoint.pth")
    ts = get_seg_task(args.task)
    pixdim = tuple(args.pixdim) if args.pixdim else ts.pixdim   # CLI override -> forced spacing
    if args.pixdim and ts.presampled:
        # the data on disk is already resampled; Spacingd is skipped, so --pixdim would be
        # a silent no-op. Fail loudly rather than report numbers at the wrong spacing.
        raise SystemExit(f"--pixdim is meaningless for presampled task '{ts.name}' "
                         f"(data on disk is fixed at {ts.pixdim}); re-run "
                         f"tools/preresample_seg.py for a different spacing")
    mode = "frozen" if args.freeze else "finetune"
    # each (mode, task) writes to its OWN folder -> frozen & finetune never collide
    out = Path(args.out or run_dir / "downstream" / "seg" / mode / ts.name)
    out.mkdir(parents=True, exist_ok=True)

    # ---- don't clobber a past experiment -------------------------------------------
    # `out` accumulates best.pt / last.pt / metrics.csv / final_metrics.csv. Pointing a new
    # configuration at a directory that already holds results would overwrite them, and
    # --resume would silently continue from a checkpoint trained under different geometry
    # or normalization. Fingerprint the run and compare.
    fingerprint = {
        "task": ts.name, "mode": mode, "decoder": args.decoder, "checkpoint": args.checkpoint,
        "run_dir": str(run_dir), "roi": list(ts.roi), "pixdim": list(pixdim),
        "normalization": ts.normalization, "presampled": bool(ts.presampled),
        "n_classes": ts.n_classes, "binarize": bool(ts.binarize),
        "flip_axes": list(ts.flip_axes), "epochs": args.epochs, "lr": args.lr,
        "batch_size": args.batch_size, "num_samples": args.num_samples,
        "grad_checkpoint": bool(args.grad_checkpoint),
        "scratch": bool(args.scratch), "seed": args.seed,
    }
    fp_path = out / "run_config.json"
    prior = None
    if fp_path.is_file():
        try:
            prior = json.loads(fp_path.read_text())
        except (json.JSONDecodeError, OSError):
            prior = None
    has_results = any((out / f).is_file()
                      for f in ("best.pt", "last.pt", "metrics.csv", "final_metrics.csv"))
    if has_results and not args.overwrite:
        differing = ([] if prior is None
                     else [k for k, v in fingerprint.items() if prior.get(k) != v])
        if prior is None:
            raise SystemExit(
                f"{out} already holds results from an earlier run with no run_config.json to "
                f"identify it. Refusing to overwrite. Use a different --out, or pass "
                f"--overwrite if you really mean to replace it.")
        if differing:
            detail = "\n".join(f"    {k}: existing={prior.get(k)!r} -> new={fingerprint[k]!r}"
                               for k in differing)
            raise SystemExit(
                f"{out} holds results from a DIFFERENT configuration; refusing to overwrite "
                f"(and --resume from it would be invalid):\n{detail}\n"
                f"  Use a different --out, or pass --overwrite to replace that run.")
    fp_path.write_text(json.dumps(fingerprint, indent=2, sort_keys=True))

    torch.manual_seed(args.seed)
    dev = args.device

    cases = cap_cases(ts.build(), args.n_max, args.seed, kind="seg")
    tr, va, te = group_split(cases, args.seed, kind="seg")
    train_cases = [cases[i] for i in tr + va]
    test_cases = [cases[i] for i in te]
    print(f"task={ts.name}  n={len(cases)}  train={len(train_cases)} test={len(test_cases)}  "
          f"classes={ts.classes}  roi={ts.roi} pixdim={pixdim}"
          f"{' (OVERRIDE)' if args.pixdim else ''}  freeze={args.freeze}\n"
          f"decoder={args.decoder}  flip_axes={ts.flip_axes}  tta={args.tta}  "
          f"native_eval={args.native_eval}  overlap={args.overlap}  epochs={args.epochs} "
          f"warmup={args.warmup_epochs}\n"
          f"norm={ts.normalization}"
          f"{f'{ts.ct_window}' if ts.normalization == 'ct_window' else ''}  "
          f"presampled={ts.presampled}  "
          f"native_gt={'label_native' if any('label_native' in c for c in test_cases) else 'label'}")

    if args.decoder in DINO_DECODERS:
        backbone, dtype = load_backbone(config_path, ckpt, dev)
        if args.scratch:                             # no-pretraining control: discard SSL weights
            backbone.init_weights()
            print("SCRATCH: DINO backbone RANDOM-INIT (pretrained weights discarded)")
    else:                                            # baseline net: no DINOv3 backbone to load
        backbone, dtype = None, torch.bfloat16
    model = build_model(args.decoder, backbone, ts.n_classes, ts.roi, args.freeze, dtype,
                        swin_weights=args.swin_weights,
                        grad_checkpoint=args.grad_checkpoint).to(dev)
    dec_params, bb_params = model.trainable_parameters()
    groups = [{"params": dec_params, "lr": args.lr}]
    if bb_params:
        groups.append({"params": bb_params, "lr": args.lr * args.backbone_lr_scale})
    opt = torch.optim.AdamW(groups, weight_decay=1e-5)
    sched = make_scheduler(opt, args.warmup_epochs, args.epochs)
    tta_axes = ts.flip_axes if args.tta else ()      # TTA over the SAME axes training flipped
    n_dec = sum(p.numel() for p in dec_params)
    print(f"trainable: decoder={n_dec/1e6:.1f}M  backbone={'frozen' if not bb_params else f'{sum(p.numel() for p in bb_params)/1e6:.0f}M'}")

    train_loader, val_loader = make_loaders(
        train_cases, test_cases, pixdim, ts.roi, args.batch_size,
        args.num_workers, ts.n_classes, args.cache_rate, binarize=ts.binarize,
        cache_num=(args.cache_num or None), val_cache_num=(args.val_cache_num or None),
        flip_axes=ts.flip_axes, normalization=ts.normalization, ct_window=ts.ct_window,
        presampled=ts.presampled, num_samples=args.num_samples)
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True, batch=True)  # nnU-Net batch-Dice
    # deep-supervision weights (highest-res first), halving, normalized to sum 1
    _w = [1.0, 0.5, 0.25]; _s = sum(_w); ds_w = [w / _s for w in _w]

    wb = None
    if args.wandb:
        try:
            import wandb
            wb = wandb.init(
                project=args.wandb_project, entity=args.wandb_entity,
                name=args.wandb_name or f"{run_dir.name}/{ts.name}/{mode}",
                group=ts.name, job_type=mode, reinit=True, dir=str(out),
                config={"task": ts.name, "mode": mode, "checkpoint": args.checkpoint,
                        "n_classes": ts.n_classes, "classes": ts.classes,
                        "roi": list(ts.roi), "pixdim": list(pixdim), "epochs": args.epochs,
                        "lr": args.lr, "backbone_lr_scale": args.backbone_lr_scale,
                        "n_train": len(train_cases), "n_test": len(test_cases)},
            )
        except Exception as e:
            print(f"wandb init failed ({e}); continuing without it")

    def compute_loss(outputs, lab):
        if not isinstance(outputs, (list, tuple)):
            return loss_fn(outputs, lab)
        total = 0.0
        for w, o in zip(ds_w, outputs):
            l = lab if o.shape[2:] == lab.shape[2:] else \
                F.interpolate(lab.float(), size=o.shape[2:], mode="nearest")
            total = total + w * loss_fn(o, l)
        return total

    csv_path = out / "metrics.csv"

    def flush_csv(rows):
        """Rewrite the CSV after every validation so a kill/timeout never loses results."""
        if rows:
            with open(csv_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
                w.writeheader()
                w.writerows(rows)

    rows, best, best_epoch, no_improve, epoch, stopped_early = [], -1.0, 0, 0, 0, False
    last_ckpt = out / "last.pt"
    start_epoch = 1
    if args.eval_only:
        if not (out / "best.pt").is_file():
            raise SystemExit(f"--eval_only set but no best.pt in {out}")
        bk = torch.load(out / "best.pt", map_location="cpu")
        best, best_epoch, epoch = float(bk.get("mean_dice", -1.0)), int(bk.get("epoch", 0)), int(bk.get("epoch", 0))
        start_epoch = args.epochs + 1               # empty range -> training loop is skipped
        print(f"EVAL_ONLY: skip training, finalize {out/'best.pt'} (best={best:.4f} @ep{best_epoch})", flush=True)
    elif args.resume and last_ckpt.is_file():
        ck = torch.load(last_ckpt, map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        best, best_epoch, no_improve = ck["best"], ck["best_epoch"], ck["no_improve"]
        rows = ck.get("rows", [])
        start_epoch, epoch = ck["epoch"] + 1, ck["epoch"]
        print(f"RESUMED from {last_ckpt}: last epoch {ck['epoch']} -> start {start_epoch}, "
              f"best={best:.4f} @ep{best_epoch}, no_improve={no_improve}", flush=True)

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        running = 0.0
        for batch in train_loader:
            img = batch["image"].to(dev)
            lab = batch["label"].to(dev)
            opt.zero_grad(set_to_none=True)
            loss = compute_loss(model(img), lab)
            loss.backward()
            opt.step()
            running += float(loss.item())
        tl = running / max(len(train_loader), 1)
        cur_lr = opt.param_groups[0]["lr"]
        sched.step()                                 # per-epoch warmup->cosine

        if epoch % args.val_every == 0 or epoch == args.epochs:
            # Release the last training step before validating. `img`/`lab`/`loss` and the
            # deep-supervision output list stay referenced by these locals after the loop,
            # and at large ROIs that is enough to push val into OOM (measured: val alone
            # needs only 8.7-12.2 GiB, but a leftover training step left 44 GiB live at
            # roi 192x160x64).
            del img, lab, loss
            torch.cuda.empty_cache()
            if torch.cuda.is_available():
                print(f"  [mem] train peak {torch.cuda.max_memory_allocated()/2**30:.1f} GiB | "
                      f"before val: allocated {torch.cuda.memory_allocated()/2**30:.1f} GiB, "
                      f"reserved {torch.cuda.memory_reserved()/2**30:.1f} GiB", flush=True)
                torch.cuda.reset_peak_memory_stats()   # so the next line is that epoch's peak
            # cheap val for model selection: low overlap, NO TTA (final eval below mirrors this by default)
            mean_dice, per_class = evaluate(model, val_loader, ts.roi, ts.n_classes, dev, dtype,
                                            sw_batch_size=args.sw_batch_size, overlap=args.val_overlap,
                                            tta_axes=(), native=args.native_eval, binarize=ts.binarize)
            pc = {ts.classes[i + 1]: round(float(per_class[i]), 4) for i in range(len(per_class))}
            improved = mean_dice > best + args.min_delta
            nxt = 0 if improved else no_improve + 1
            print(f"epoch {epoch:3d}/{args.epochs}  lr={cur_lr:.2e}  train_loss={tl:.4f}  "
                  f"mean_dice={mean_dice:.4f}  best={max(best, mean_dice):.4f}  "
                  f"no_improve={nxt}/{args.patience}  per_class={pc}", flush=True)
            rows.append({"epoch": epoch, "train_loss": tl, "mean_dice": mean_dice, **pc})
            flush_csv(rows)                              # incremental persist
            if wb is not None:
                # per-class keys vary by task (dice/<class_name>) -> each run its own set
                wb.log({"train/loss": tl, "val/mean_dice": mean_dice,
                        **{f"val/dice/{k}": v for k, v in pc.items()}}, step=epoch)
            if improved:
                best, best_epoch, no_improve = mean_dice, epoch, 0
                torch.save({"epoch": epoch, "model": model.state_dict(), "mean_dice": best},
                           out / "best.pt")   # folder already encodes (mode, task) -> no collision
                if wb is not None:
                    wb.summary["best/mean_dice"] = best
                    wb.summary["best/epoch"] = epoch
            else:
                no_improve += 1
            # crash-resilient full checkpoint (model+optimizer+scheduler+epoch) -> --resume continues here
            torch.save({"epoch": epoch, "model": model.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "best": best, "best_epoch": best_epoch,
                        "no_improve": no_improve, "rows": rows}, last_ckpt)
            if args.patience > 0 and no_improve >= args.patience:
                print(f"EARLY STOP @ep{epoch}: no >{args.min_delta} gain for {no_improve} "
                      f"val checks (best={best:.4f} @ep{best_epoch})", flush=True)
                stopped_early = True
                break
        else:
            print(f"epoch {epoch:3d}/{args.epochs}  train_loss={tl:.4f}", flush=True)
            if wb is not None:
                wb.log({"train/loss": tl}, step=epoch)

    flush_csv(rows)

    # ---- FINAL eval on the best checkpoint. By DEFAULT this mirrors the light
    # per-epoch val (val_overlap, no TTA) -- the full native+TTA+overlap stack was
    # the memory spike that OOM-killed the process before wandb could finish. Pass
    # --final_full_eval to opt back into the heavy stack. -------------------------
    f_overlap = args.overlap if args.final_full_eval else args.val_overlap
    f_tta = tta_axes if args.final_full_eval else ()
    final_mean, final_pc = best, None
    if (out / "best.pt").is_file():
        sd = torch.load(out / "best.pt", map_location=dev)["model"]
        model.load_state_dict(sd)
        final_mean, final_pc, extra = evaluate(model, val_loader, ts.roi, ts.n_classes, dev, dtype,
                                               sw_batch_size=args.sw_batch_size, overlap=f_overlap,
                                               tta_axes=f_tta, native=args.native_eval,
                                               binarize=ts.binarize, return_extra=True)
        fpc = {ts.classes[i + 1]: round(float(final_pc[i]), 4) for i in range(len(final_pc))}
        with open(out / "final_metrics.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["mean_dice", "case_dice", "case_dice_std"] + list(fpc))
            w.writeheader()
            w.writerow({"mean_dice": final_mean, "case_dice": extra["case_dice"],
                        "case_dice_std": extra["case_dice_std"], **fpc})
        tag = f"native+TTA(overlap{f_overlap})" if (args.native_eval and f_tta) else \
            (f"native(overlap{f_overlap})" if args.native_eval else f"overlap{f_overlap}")
        print(f"\nFINAL[{tag}] mean_dice={final_mean:.4f} (class-first)  "
              f"case_dice={extra['case_dice']:.4f}+-{extra['case_dice_std']:.4f} (case-first, "
              f"leaderboard convention)\n  per_class={fpc}", flush=True)

    if wb is not None:
        wb.summary["stopped_early"] = stopped_early
        wb.summary["epochs_run"] = epoch
        wb.summary["final/mean_dice"] = final_mean
        if final_pc is not None:
            wb.summary["final/case_dice"] = extra["case_dice"]
            wb.summary["final/case_dice_std"] = extra["case_dice_std"]
            for i in range(len(final_pc)):
                wb.summary[f"final/dice/{ts.classes[i + 1]}"] = float(final_pc[i])
        wb.finish()
    print(f"\nBEST(val) mean_dice={best:.4f} @ep{best_epoch}  (ran {epoch} ep, early_stop={stopped_early})  ->  {csv_path}")


if __name__ == "__main__":
    main()

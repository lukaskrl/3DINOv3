"""Score nnU-Net predictions with the seg harness's own Dice, so the number is
directly comparable to work_dir/.../benchmark/*/final_metrics.csv.

Shared rules (see dinov3/eval/medical/seg/run_seg.py::evaluate with native=True):
  * everything is scored on the ORIGINAL label grid (nnU-Net already predicts there);
  * a class is scored for a case only if it is present in that case's GT --
    absent classes are skipped, not counted as 1.0 or 0.0;
  * a class present in GT but never predicted scores 0 for that case.

Those per-case/per-class Dice values are then reduced FOUR ways. They are not
interchangeable and the choice is worth several points, so all four are printed:

  case_dice     case-first: mean over classes present in a case, then mean over
                cases. Every CASE weighs the same. This is the leaderboard
                convention -- AMOS22 averages "over each label and case
                (num_cases * 2 scores -> 2 scores)". QUOTE THIS against papers.
  mean_dice     class-first: mean over the cases containing a class, then mean
                over classes. Every CLASS weighs the same regardless of how rare
                it is. This is the harness's historical headline -- quote it
                against our own earlier runs.
  nnunet_dice   class-first, but scoring a class 0.0 when it is absent from GT
                yet predicted anyway (nnU-Net's own evaluator: nan only when the
                class is missing from GT *and* prediction). Strictly harsher than
                mean_dice -- the gap is the cost of hallucinated organs.
  pooled_dice   sum tp/fp/fn across all cases first, one Dice per class, then mean
                over classes. Volume-weighted, so big instances dominate and
                single small-case failures wash out.

Divergence is driven by rare-and-hard classes: AMOS `prostate_uterus` is
sex-dependent, so it is absent from roughly half the cases -- class-first hands
it a full 1/15 vote, case-first only lets it speak where it exists.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dinov3.eval.medical.seg.tasks_seg import get_seg_task  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="amos300_seg")
    ap.add_argument("--pred_dir", required=True)
    ap.add_argument("--gt_dir", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ts = get_seg_task(args.task)
    n_classes = ts.n_classes
    preds = sorted(Path(args.pred_dir).glob("*.nii.gz"))
    assert preds, f"no predictions in {args.pred_dir}"

    dice_sum = np.zeros(n_classes - 1)
    dice_cnt = np.zeros(n_classes - 1)
    nn_sum = np.zeros(n_classes - 1)          # nnU-Net rule: FP on a GT-absent class -> 0.0
    nn_cnt = np.zeros(n_classes - 1)
    tp_a = np.zeros(n_classes - 1)            # pooled accumulators
    fp_a = np.zeros(n_classes - 1)
    fn_a = np.zeros(n_classes - 1)
    case_means, per_case = [], []
    for p in preds:
        g_path = Path(args.gt_dir) / p.name
        assert g_path.is_file(), g_path
        pred = np.asanyarray(nib.load(p).dataobj)
        lab = np.asanyarray(nib.load(g_path).dataobj)
        assert pred.shape == lab.shape, (p.name, pred.shape, lab.shape)
        if ts.binarize:
            lab = (lab > 0).astype(lab.dtype)
        row = {"case": p.name.replace(".nii.gz", "")}
        this_case = []
        for c in range(1, n_classes):
            g = lab == c
            pm = pred == c
            gs, ps = int(g.sum()), int(pm.sum())
            tp = int((pm & g).sum())
            tp_a[c - 1] += tp
            fp_a[c - 1] += ps - tp
            fn_a[c - 1] += gs - tp
            if gs == 0 and ps == 0:
                continue                      # absent in both -> undefined for every variant
            d = 2 * tp / (ps + gs + 1e-8)
            nn_sum[c - 1] += d                # gs==0 & ps>0 lands here as d == 0.0
            nn_cnt[c - 1] += 1
            if gs == 0:
                continue                      # harness + case-first skip GT-absent classes
            dice_sum[c - 1] += d
            dice_cnt[c - 1] += 1
            this_case.append(d)
            row[ts.classes[c]] = round(d, 4)
        if this_case:
            row["case_mean"] = round(float(np.mean(this_case)), 4)
            case_means.append(float(np.mean(this_case)))
        per_case.append(row)

    per_class = dice_sum / np.maximum(dice_cnt, 1)
    mean = float(per_class[dice_cnt > 0].mean()) if (dice_cnt > 0).any() else 0.0
    pc = {ts.classes[i + 1]: round(float(per_class[i]), 4) for i in range(n_classes - 1)}
    nn_per_class = nn_sum / np.maximum(nn_cnt, 1)
    nn_mean = float(nn_per_class[nn_cnt > 0].mean()) if (nn_cnt > 0).any() else 0.0
    pooled_pc = 2 * tp_a / np.maximum(2 * tp_a + fp_a + fn_a, 1e-8)
    seen = (tp_a + fn_a) > 0
    pooled_mean = float(pooled_pc[seen].mean()) if seen.any() else 0.0
    case_dice = float(np.mean(case_means)) if case_means else 0.0
    case_std = float(np.std(case_means)) if case_means else 0.0

    print(f"n_cases={len(preds)}")
    print(f"  case_dice   = {case_dice:.4f} +- {case_std:.4f}   <-- case-first, "
          f"AMOS/leaderboard convention")
    print(f"  mean_dice   = {mean:.4f}            <-- class-first, harness historical headline")
    print(f"  nnunet_dice = {nn_mean:.4f}            (class-first, FP-on-absent scored 0)")
    print(f"  pooled_dice = {pooled_mean:.4f}            (volume-weighted global Dice)")
    print("\nper-class (class-first):")
    print(json.dumps(pc, indent=2))
    print("cases per class:", {ts.classes[i + 1]: int(dice_cnt[i]) for i in range(n_classes - 1)})
    fp_only = {ts.classes[i + 1]: int(nn_cnt[i] - dice_cnt[i]) for i in range(n_classes - 1)
               if nn_cnt[i] > dice_cnt[i]}
    print("class predicted but absent from GT (free for mean_dice, 0.0 for nnunet_dice):",
          fp_only or "none")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        head = ["case_dice", "case_dice_std", "mean_dice", "nnunet_dice", "pooled_dice"]
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=head + list(pc))
            w.writeheader()
            w.writerow({"case_dice": case_dice, "case_dice_std": case_std, "mean_dice": mean,
                        "nnunet_dice": nn_mean, "pooled_dice": pooled_mean, **pc})
        with open(out.with_suffix(".percase.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["case", "case_mean"] + list(pc))
            w.writeheader()
            w.writerows(per_case)
        print("wrote", out)


if __name__ == "__main__":
    main()

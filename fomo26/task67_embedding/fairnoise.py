"""How big is the SAMPLING FLOOR of the task-7 metrics?

`compute_max_disparity` is `max - min` of a per-group metric. That is an extreme-value
statistic: it is biased upward and its variance grows as groups get smaller, so part of
every reported disparity is simply noise. Task 7 rewards the model with the smallest
disparity, so before treating a 0.013 gap between two of our own submissions as a defect
to fix, we need to know how large a gap the metric produces from nothing at all.

The generator is a calibrated null: 3 balanced classes at the official n_test=100 per
class, latent scores tuned to reproduce the OvR AUROC and macro-F1 our v1 container
actually scored, and fairness variables drawn INDEPENDENTLY of the label and of the
scores. Under that construction the true disparity is zero by design, so everything the
metric reports is sampling noise.

Two numbers come out:
  * the noise floor of the absolute score -- what `1 - D` reads when nothing is unfair;
  * the noise floor of the v1-vs-v2 DIFFERENCE, evaluated PAIRED on one test set the way
    the leaderboard evaluates it, which is the number the ship decision depends on.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "vendor"))
from fomo_challenge_metrics import (compute_fairness_score,  # noqa: E402
                                    compute_ovr_auroc, compute_ovr_f1)


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def scores_for(y, mu, rng, C):
    return softmax(mu * np.eye(C)[y] + rng.standard_normal((len(y), C)))


def calibrate(target_auroc, C, n_per_class, rng, reps=12):
    """Find the latent separation `mu` that reproduces the observed OvR AUROC."""
    y = np.repeat(np.arange(C), n_per_class)
    lo, hi = 0.0, 8.0
    for _ in range(30):
        mu = 0.5 * (lo + hi)
        a = np.mean([compute_ovr_auroc(y.tolist(), scores_for(y, mu, rng, C).tolist())
                     for _ in range(reps)])
        if a < target_auroc:
            lo = mu
        else:
            hi = mu
    return 0.5 * (lo + hi)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--n-per-class", type=int, default=100)
    ap.add_argument("--classes", type=int, default=3)
    ap.add_argument("--age-bins", type=int, default=4)
    ap.add_argument("--sex-frac", type=float, default=0.5)
    ap.add_argument("--target-auroc", type=float, default=0.672)
    ap.add_argument("--delta-mu", type=float, default=0.06,
                    help="latent shift applied to make the paired 'v2' arm")
    ap.add_argument("--rho", type=float, default=0.9,
                    help="noise correlation between the two arms; v1 and v2 are the SAME "
                         "backbone with one extra block, so their errors are highly "
                         "correlated and rho->1 is the realistic end")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    C, n = a.classes, a.n_per_class
    rng = np.random.default_rng(a.seed)
    mu = calibrate(a.target_auroc, C, n, rng)
    y = np.repeat(np.arange(C), n)
    N = len(y)

    fa1, ff1, fa2, ff2, au1, f11, au2, f12, agr = ([] for _ in range(9))
    for _ in range(a.reps):
        # Correlated arms: v2 is v1 plus one 34-dim block, not an independent model.
        # Sharing a fraction rho of the latent noise reproduces that dependence, which
        # is what makes the PAIRED difference smaller than two independent draws.
        e1 = rng.standard_normal((N, C))
        e2 = a.rho * e1 + np.sqrt(1 - a.rho ** 2) * rng.standard_normal((N, C))
        s1 = softmax(mu * np.eye(C)[y] + e1)
        s2 = softmax((mu - a.delta_mu) * np.eye(C)[y] + e2)
        gv = {"sex": rng.random(N) < a.sex_frac,
              "age": rng.integers(0, a.age_bins, N)}
        gv = {k: [str(x) for x in v] for k, v in gv.items()}
        agr.append(np.mean(s1.argmax(1) == s2.argmax(1)))
        for s, FA, FF, AU, F1 in ((s1, fa1, ff1, au1, f11), (s2, fa2, ff2, au2, f12)):
            sl = s.tolist()
            FA.append(compute_fairness_score(y.tolist(), sl, gv, compute_ovr_auroc)["score"])
            FF.append(compute_fairness_score(y.tolist(), sl, gv, compute_ovr_f1)["score"])
            AU.append(compute_ovr_auroc(y.tolist(), sl))
            F1.append(compute_ovr_f1(y.tolist(), sl))
    A = lambda v: np.asarray(v, float)
    fa1, ff1, fa2, ff2 = map(A, (fa1, ff1, fa2, ff2))

    print(f"null model: {C} classes x {n} test each (N={N}), mu={mu:.3f} -> "
          f"AUROC {np.mean(au1):.3f}, F1 {np.mean(f11):.3f}")
    print(f"fairness variables: sex (2 groups, {a.sex_frac:.0%}), age ({a.age_bins} bins), "
          f"both INDEPENDENT of label and score -> TRUE disparity is zero\n")
    print(f"{'statistic':<26s} {'mean':>8s} {'sd':>8s} {'2.5%':>8s} {'97.5%':>8s}")
    for name, v in (("T7_AUROC (fairness)", fa1), ("T7_F1 (fairness)", ff1)):
        q = np.percentile(v, [2.5, 97.5])
        print(f"{name:<26s} {v.mean():8.3f} {v.std():8.3f} {q[0]:8.3f} {q[1]:8.3f}")
    agree = np.mean(agr)
    print(f"\nPAIRED difference between two models on ONE test set (argmax agreement "
          f"{agree:.0%}, rho={a.rho}) "
          f"(arm2 is {np.mean(au1)-np.mean(au2):+.3f} AUROC / {np.mean(f11)-np.mean(f12):+.3f} F1 worse):")
    for name, d in (("d T7_AUROC", fa2 - fa1), ("d T7_F1", ff2 - ff1)):
        q = np.percentile(d, [2.5, 97.5])
        print(f"{name:<26s} {d.mean():+8.3f} {d.std():8.3f} {q[0]:+8.3f} {q[1]:+8.3f}")
    d_au, d_f1 = A(au2) - A(au1), A(f12) - A(f11)
    print(f"\nfor comparison, the TASK-6 metrics on the same 300 subjects (paired sd):")
    print(f"{'d T6_AUROC':<26s} {d_au.mean():+8.3f} {d_au.std():8.3f}")
    print(f"{'d T6_F1':<26s} {d_f1.mean():+8.3f} {d_f1.std():8.3f}")
    print(f"  observed v1->v2: d T6_AUROC = -0.002 ({0.002/max(1e-9,d_au.std()):.2f} sd) , "
          f"d T6_F1 = -0.010 ({0.010/max(1e-9,d_f1.std()):.2f} sd)")
    print(f"  gap to the T6 leader: d T6_AUROC = 0.018 ({0.018/max(1e-9,d_au.std()):.2f} sd) , "
          f"d T6_F1 = 0.035 ({0.035/max(1e-9,d_f1.std()):.2f} sd)")
    print(f"\nobserved v1->v2 on the leaderboard: d T7_AUROC = +0.041 , d T7_F1 = -0.013")
    print(f"|observed| in units of the null sd:  AUROC {0.041/ (fa2-fa1).std():.2f} sd , "
          f"F1 {0.013/(ff2-ff1).std():.2f} sd")


if __name__ == "__main__":
    main()

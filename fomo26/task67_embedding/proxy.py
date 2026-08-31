"""Local stand-ins for the hidden tasks 6/7 evaluation, built ONLY from FOMO300K.

The organizers score a linear probe on embeddings against a 3-class label set they
refuse to disclose, then measure group disparity across two undisclosed demographic
variables. We cannot see any of it. What we CAN do is reproduce the *shape* of the
evaluation on data we are already allowed to use, and rank embedding variants on it.

`~/data/FOMO300K/participants.tsv` carries sex, age and `group`; `mri_info.tsv`
carries scanner manufacturer and field strength. That is a complete
3-class-cohort + 2-fairness-variable benchmark inside the pretraining corpus.

Two design rules, both load-bearing:

1. **The classes must live INSIDE one dataset.** A cross-dataset cohort task is
   solved by recognising the dataset, not the pathology -- the same acquisition
   confound that scored 0.954 on raw task 5 data with no anatomy at all. BrainLat
   (AD / CN / FTD) and OASIS2 (nondemented / demented / converted) each contain
   their own controls, so site identity cannot separate the classes.

2. **The whitening fit set must be disjoint from every proxy.** The conditioning
   transform is unsupervised, but fitting it on the same subjects it is evaluated
   on is still circular. `whiten` draws from datasets used by no proxy.

Absolute numbers here are optimistic -- these subjects were in SSL pretraining, and
the labels are not the hidden ones. The numbers are for RANKING variants, and every
variant carries the same advantage.
"""
from __future__ import annotations

import csv
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path("/home/lukas/data/FOMO300K")
OUT = Path("/home/lukas/projects/3Ddinov3/work_dir/fomo26_task67")

PROXIES = {
    "brainlat": ("PT010_BrainLat", ("ad", "cn", "ftd")),
    "oasis2": ("PT029_OASIS2", ("nondemented", "demented", "converted")),
    # 'converted' is a LONGITUDINAL label -- these subjects were nondemented at the
    # scan and converted later -- so no single-scan model can separate it, and with
    # only 37 members it drags the per-class split down to 15/4/18 and makes the
    # whole proxy read as noise. The binary arm is the usable replication.
    "oasis2bin": ("PT029_OASIS2", ("nondemented", "demented")),
    "adhd200": ("PT005_ADHD_200", ("typically developing", "adhd-combined",
                                   "adhd-inattentive")),
    # Every proxy above is T1w, which makes them blind to the one property the
    # hidden set is explicitly undisclosed about: the sequence. These two are
    # labelled cohorts read from a NON-T1w scan, so a conditioner fitted on T1w
    # statistics can be scored on the kind of input it was never fitted for.
    "fcd_flair": ("PT030_OpenNeuro/ds004199", ("focal cortical dysplasia", "control"),
                  ("FLAIR",)),
    "nigerian_t2": ("PT002_Nigerian_Clinical", ("dementia", "control", "parkinson"),
                    ("T2w", "FLAIR")),
    # --- PSYCHIATRIC cohorts -------------------------------------------------
    # The BIAS document states the hidden targets are "neurological and psychiatric
    # diagnoses, and a control group" from routine clinical MRI. Every proxy above
    # is a dementia/atrophy cohort, where brain volume and ventricular intensity are
    # DIRECTLY diagnostic -- which is exactly why the morphometry block predicted a
    # +0.009..+0.053 task-6 gain there and delivered -0.002 on the real val set.
    # These cohorts carry a psychiatric label instead, so morphometry has no such
    # shortcut, and they are the only local data that can test whether that is the
    # explanation. ds000030 (UCLA Consortium for Neuropsychiatric Phenomics) is the
    # closest match in the corpus: four groups, one site, complete age and sex.
    "cnp": ("PT030_OpenNeuro/ds000030", ("control", "schz", "bipolar", "adhd")),
    "cnp3": ("PT030_OpenNeuro/ds000030", ("control", "schz", "bipolar")),
    # binary case/control arms -- fewer classes but the most subjects per class,
    # which is where the statistical power is at these cohort sizes
    "psych_ill": ("PT030_OpenNeuro/ds005237", ("psychiatric illness", "control")),
    "mdd": ("PT030_OpenNeuro/ds005917", ("major depressive disorder", "hc")),
    "neuro_mix": ("PT030_OpenNeuro/ds005366", ("control", "neurological condition(s)")),
}
# proxies scored on AUROC/F1 only, where missing age/sex must not drop a subject
_NO_DEMOG = {"fcd_flair", "nigerian_t2"}

# datasets that must never enter the whitening fit
_RESERVED = {spec[0] for spec in PROXIES.values()}


def _read_tsv(path):
    with open(path) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def _pick_scan(ds, sub, ses, prefer=("T1w", "FLAIR", "T2w")):
    """Deterministic single scan per subject: first preferred modality, first run."""
    anat = ROOT / ds / sub / ses / "anat"
    if not anat.is_dir():
        return None
    files = sorted(p for p in anat.glob("*.nii.gz"))
    for tag in prefer:
        hit = [p for p in files if p.name.endswith(f"_{tag}.nii.gz")]
        if hit:
            return hit[0]
    return files[0] if files else None


def build_proxy(name, out_dir=OUT):
    spec = PROXIES[name]
    ds, classes = spec[0], spec[1]
    prefer = spec[2] if len(spec) > 2 else ("T1w", "FLAIR", "T2w")
    parts = {(r["participant_id"], r["session_id"]): r
             for r in _read_tsv(ROOT / ds / "participants.tsv")}
    rows, dropped = [], defaultdict(int)
    for (sub, ses), r in sorted(parts.items()):
        grp = (r.get("group") or "").strip().lower()
        if grp not in classes:
            dropped["class"] += 1
            continue
        age, sex = (r.get("age") or "").strip(), (r.get("sex") or "").strip().upper()
        if sex not in ("M", "F"):
            sex = ""
        # The cross-sequence proxies exist to answer ONE question -- does a basis
        # fitted on T1w transfer to another sequence -- and ds004199 records no age
        # or sex for its controls. Dropping them would leave a single-class cohort,
        # so demographics are optional there: the split falls back to a single
        # stratum and the fairness columns are simply not read for those proxies.
        if not (age and sex) and name not in _NO_DEMOG:
            dropped["demographics"] += 1
            continue
        scan = _pick_scan(ds, sub, ses, prefer=prefer)
        if scan is None or not any(scan.name.endswith(f"_{t}.nii.gz") for t in prefer):
            dropped["no_scan"] += 1
            continue
        rows.append({"ptid": f"{sub}_{ses}", "selected_cohort": grp,
                     "age": age, "sex": sex, "nifti_path": str(scan)})
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["ptid", "selected_cohort", "age", "sex",
                                          "nifti_path"])
        w.writeheader()
        w.writerows(rows)
    counts = defaultdict(int)
    for r in rows:
        counts[r["selected_cohort"]] += 1
    return path, dict(counts), dict(dropped)


def build_whiten(n=1200, seed=0, out_dir=OUT, exclude=_RESERVED):
    """A disjoint, dataset-stratified sample for fitting the conditioning transform."""
    rows = _read_tsv(ROOT / "mapping.tsv")
    by_ds = defaultdict(list)
    for r in rows:
        if r["dataset"] in exclude or r["modality"] != "anat":
            continue
        by_ds[r["dataset"]].append(r)
    rng = random.Random(seed)
    per = max(1, n // max(1, len(by_ds)))
    picked = []
    for ds in sorted(by_ds):
        cand = sorted({(r["participant_id"], r["session_id"], r["new_path"])
                       for r in by_ds[ds]})
        rng.shuffle(cand)
        for sub, ses, rel in cand[:per]:
            # '/' in a dataset name (PT030_OpenNeuro/dsXXXXXX) would turn the
            # per-subject <ptid>.npy into a nested path that does not exist.
            picked.append({"ptid": f"{ds}|{sub}_{ses}".replace("/", "__"),
                           "selected_cohort": "na",
                           "age": "", "sex": "", "nifti_path": str(ROOT / ds / rel)})
    rng.shuffle(picked)
    picked = picked[:n]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "whiten.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["ptid", "selected_cohort", "age", "sex",
                                          "nifti_path"])
        w.writeheader()
        w.writerows(picked)
    return path, len(picked), len(by_ds)


def build_modality_whiten(per_mod=300, mods=("T1w", "T2w", "FLAIR", "T1c"),
                          seed=0, out_dir=OUT, exclude=None):
    """A whitening fit set stratified by SEQUENCE rather than by dataset.

    `build_whiten` stratifies by dataset, and the corpus is 55 % T1w, so the shipped
    basis was estimated from 776 T1w against 9 FLAIR. Measured (fitset.py, matched
    fit-set size n=132): a basis fitted off-sequence loses 0.047 AUROC / 0.045 F1 on
    a T1w cohort. The evaluation modality is undisclosed and the TEST set is Danish
    clinical routine, so that asymmetry is a live risk rather than a curiosity.
    FOMO300K holds 33,781 T2w and 21,949 FLAIR volumes -- enough to fix it outright.
    """
    exclude = _RESERVED if exclude is None else exclude
    rows = _read_tsv(ROOT / "mapping.tsv")
    by_mod = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["dataset"] in exclude or r["modality"] != "anat":
            continue
        tag = r["new_path"].rsplit("/", 1)[-1].removesuffix(".nii.gz").rsplit("_", 1)[-1]
        if tag in mods:
            by_mod[tag][r["dataset"]].append(r)
    rng = random.Random(seed)
    picked = []
    for tag in mods:
        # spread each sequence over its datasets so one big site cannot define it
        dss = sorted(by_mod[tag])
        per_ds = max(1, per_mod // max(1, len(dss)))
        pool = []
        for ds in dss:
            cand = sorted({(r["participant_id"], r["session_id"], r["new_path"])
                           for r in by_mod[tag][ds]})
            rng.shuffle(cand)
            pool += [(ds, *c) for c in cand[:per_ds]]
        rng.shuffle(pool)
        for ds, sub, ses, rel in pool[:per_mod]:
            picked.append({"ptid": f"{ds}|{sub}_{ses}|{tag}".replace("/", "__"),
                           "selected_cohort": tag, "age": "", "sex": "",
                           "nifti_path": str(ROOT / ds / rel)})
    rng.shuffle(picked)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "whiten_mod.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["ptid", "selected_cohort", "age", "sex",
                                          "nifti_path"])
        w.writeheader()
        w.writerows(picked)
    counts = defaultdict(int)
    for r in picked:
        counts[r["selected_cohort"]] += 1
    return path, dict(counts)


if __name__ == "__main__":
    for name in PROXIES:
        p, counts, dropped = build_proxy(name)
        print(f"{name:10s} -> {p}  n={sum(counts.values()):4d}  {counts}  dropped={dropped}")
    p, n, nds = build_whiten()
    print(f"{'whiten':10s} -> {p}  n={n}  from {nds} datasets")

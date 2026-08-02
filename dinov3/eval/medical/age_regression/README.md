# Age regression on OASIS-1

Frozen-backbone age regression (linear head or MLP head) on the OASIS-1
cross-sectional T1w set.

## Data

OASIS data is **not redistributed in this repository**. Both the imaging data and
the cross-sectional metadata sheet are covered by the OASIS data-use agreement, so
you need to obtain them yourself:

1. Register at <https://sites.wustl.edu/oasisbrains/> and accept the data-use terms.
2. Download the **OASIS-1 cross-sectional** discs and convert them to NIfTI
   (one directory per subject, e.g. `OAS1_0001_MR1/...`).
3. Download the accompanying **cross-sectional metadata sheet**
   (`oasis_cross-sectional*.csv` / `.xlsx`), which carries the `Age` column.

Then build the `subject_id,age` table this harness reads:

```bash
python dinov3/eval/medical/age_regression/update_oasis_csv.py \
    --nifti-dir   "$DATA_ROOT/OASIS/nifti_converted" \
    --metadata-csv /path/to/oasis_cross-sectional.csv \
    --csv-path    dinov3/eval/medical/age_regression/oasis_data.csv
```

`oasis_data.csv` is generated locally and is gitignored — do not commit it.

## Running

Paths default to `$DATA_ROOT` (see the repository README). Override the roots via
the environment rather than editing the source:

```bash
DATA_ROOT=/mnt/datasets PYTHONPATH=. python dinov3/eval/medical/age_regression/age_regression.py
```

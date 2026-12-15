# Folds

The folds used in the paper. The code reads them from this folder, so every experiment uses exactly these folds.

| File | Used by |
| --- | --- |
| `patient_folds_seed42.csv` | every patient-level experiment (main partition) and the MIL models |
| `image_folds_seed42.csv` | the image-level split (main partition) |
| `patient_folds_seed100.csv`, `patient_folds_seed200.csv` | repeated partitions, patient-level split |
| `image_folds_seed100.csv`, `image_folds_seed200.csv` | repeated partitions, image-level split |

**Patient-level folds:** `patient_group`, `stratum` (class x acquisition protocol), `fold` (test fold, 0 to 4) and
`val_<k>` (1 = validation patient when fold k is the test fold). 79 patients.

**Image-level folds:** `image` (file name of the slice in the CAULE release), `fold` and `val_<k>`. 5,796 slices.

Patient identifiers are those of the public CAULE release. Two identifiers that share one image are kept together as
one patient group.

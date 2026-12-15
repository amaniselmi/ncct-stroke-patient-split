<h1 align="center">Patient-level splitting and external testing<br>for ischemic stroke detection on NCCT</h1>

<p align="center">
  Code for the paper <em>"The impact of patient-level data splitting and external testing on deep learning
  performance for ischemic stroke detection on non-contrast CT"</em>.
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-green">
  <img alt="Data" src="https://img.shields.io/badge/data-public%20(Zenodo)-1682D4">
  <a href="https://doi.org/10.5281/zenodo.25241999"><img alt="DOI" src="https://zenodo.org/badge/DOI/10.5281/zenodo.25241999.svg"></a>
</p>

---

## Overview

Many deep learning studies on stroke detection from non-contrast CT (NCCT) split the **slices** of a scan at random
between training and test. The slices of one scan are very similar, so the test set is not independent of the
training set.

We trained the **same model, on the same patients, with the same seeds**, and changed only the split.

<p align="center">
  <img src="assets/split.svg" alt="Image-level split versus patient-level split" width="860">
</p>

| DenseNet121, 79 CAULE patients | Patient-level split | Image-level split |
| --- | :---: | :---: |
| Patient-level AUC [95% CI] | 0.80 [0.70, 0.90] | 0.94 [0.89, 0.99] |
| Slice-level macro F1 | 0.70 | 0.94 |
| Test slices whose most similar training slice is from the same patient | 0% | 68% |

- The inflation was significant for **four backbones** (DenseNet121, ResNet50, ResNet18, EfficientNet-B0), and on
  **three fold assignments** for DenseNet121 and ResNet50. It came mainly from thin-slice scans, whose adjacent slices
  are almost copies.
- **Multiple-instance learning** (MIL) reached a patient-level AUC of 0.75 to 0.78, not significantly different from the slice model.
- The **number of slices alone** reached an AUC of only 0.60.
- On **CPAISD**, a dataset from another hospital (stroke patients only), single models detected 63% to 88% of the
  patients on the complete scans, but fewer than half of the slice-model detections touched the ischemic core.

## Repository

| File | What it does |
| --- | --- |
| `data.py` | Converts TEKNOFEST-2021 and CAULE, applies the cleaning rules |
| `cpaisd_prepare.py` | Prepares the external test set CPAISD |
| `slabs.py` | Averages thin-slice scans into thick-like slabs |
| `train.py` | Slice model; TEKNOFEST pre-training; learning-rate check; four-class experiments |
| `slice_study.py` | Slice model on CAULE with a patient-level or an image-level split |
| `mil_study.py` | MIL with mean, max, top-3 or attention pooling |
| `features.py` | Frozen DenseNet121 features of every slice |
| `data_analysis.py` | Description of the CAULE release and of the final cohort |
| `split_comparison.py` | Patient-level versus image-level split, four backbones, three partitions |
| `patient_stats.py` | Patient-level AUC with CIs, DeLong tests, patient rules, protocols, slice-count baseline, slabs, MIL, nearest-neighbor analysis |
| `pretraining.py` | ImageNet, RadImageNet and TEKNOFEST starting weights |
| `external_full.py` | Predictions of the saved models on the complete CPAISD scans |
| `external_test.py` | CPAISD results (complete scans, ensembles, location of the detections) |
| `hospital_test.py` | Do CAULE and CPAISD differ on slices without a lesion? |
| `replication.py` | Four-class results: published image-level protocol and patient-level cross-validation |
| `analysis_utils.py`, `evaluate.py` | Shared metrics, adjacency rule and patient bootstrap |
| `configs/` | One file per experiment; each starts from `base.yaml` and changes only what differs |
| `folds/` | The patient-level and image-level folds of the paper |

## Installation

```bash
git clone https://github.com/amaniselmi/ncct-stroke-patient-split.git
cd ncct-stroke-patient-split
pip install -r requirements.txt     # install the PyTorch build for your CUDA version first
```

The experiments ran with PyTorch 2.13 on one NVIDIA RTX A6000 GPU (48 GB).

## Data

No image is stored in this repository. All datasets are public:

| Dataset | Use | Source |
| --- | --- | --- |
| **CAULE** (León, Spain) | Training and cross-validation | [doi:10.5281/zenodo.21162781](https://doi.org/10.5281/zenodo.21162781) |
| **CPAISD** | External test only | [doi:10.5281/zenodo.10892316](https://doi.org/10.5281/zenodo.10892316) |
| **TEKNOFEST-2021** | Pre-training only | [Turkish Ministry of Health open data](https://acikveri.saglik.gov.tr) |
| **RadImageNet** weights | Starting-weight comparison | [RadImageNet](https://www.radimagenet.com) |

Set the paths in `configs/base.yaml` (`paths:`). By default the code expects:

```
data/caule/NCCT Images.zip     data/teknofest2021/     data/cpaisd/dataset/     weights/
```

Everything the code writes (images, manifests, checkpoints, predictions) goes to `outputs/`.

## Reproducing the paper

Run the commands in this order. Finished runs are skipped, so every step can be stopped and started again.
Configs are given by name (`--config split_image_resnet50` reads `configs/split_image_resnet50.yaml`).

**1. Data**

```bash
python data.py
python cpaisd_prepare.py --root data/cpaisd/dataset
python slabs.py
python data_analysis.py
```

**2. TEKNOFEST pre-training** (one per backbone)

```bash
python train.py pretrain --init imagenet                                  # DenseNet121
python train.py pretrain --init imagenet --config base_resnet50           # also base_resnet18, base_efficientnet_b0
```

**3. Slice model on CAULE**

```bash
python slice_study.py train --config split_patient_densenet121     # patient-level split
python slice_study.py train --config split_image_densenet121       # image-level split
```

The same command with the other configs gives the other backbones (`split_*_resnet50`, `split_*_resnet18`,
`split_*_efficientnet_b0`), the extra fold assignments (`partition100_*`, `partition200_*`), the starting weights
(`start_densenet121`, `start_resnet50`) and the thick-like slabs (`slabs_densenet121`).

**4. MIL**

```bash
python mil_study.py images
python mil_study.py train --models mean,max,top3,attention
python features.py
```

**5. Four-class replication**

```bash
python train.py replication --config fourclass_image_replication
python train.py fourclass   --config fourclass_patient
```

**6. Results** (no training)

```bash
python split_comparison.py
python patient_stats.py
python pretraining.py
python external_full.py
python external_test.py
python hospital_test.py
python replication.py --config fourclass_image_replication
python replication.py --config fourclass_patient
```

## Evaluation protocol

- **Patient-level split:** 5-fold cross-validation stratified by class and acquisition protocol. All slices of a
  patient stay in one fold. About 12.5% of the training patients of each fold are used for validation.
- **Image-level split:** the same slices, split at random into 5 folds, as in many published studies.
- **Patient decision of the slice model:** a patient is called stroke when two adjacent slices both have a
  probability of at least 0.5. The threshold of 0.5 was fixed before the experiments.
- **Statistics:** patient-level AUC with a 95% CI (bootstrap over patients, 2,000 resamples, scores averaged over
  five seeds), paired bootstrap differences and the DeLong test.
- **External test:** the models trained on CAULE predict the complete CPAISD scans without any change. CPAISD is never
  used for training, model selection or the choice of the threshold, and its annotation is never used to select
  the slices a model sees.

## Citation

Until the paper is published, please cite this repository:

```bibtex
@software{selmi2026ncctsplit,
  author = {Selmi, Amani and Ben Hadj-Alouane, Nejib and Turki-Hadj Alouane, Monia and Jemai, Abderrazzak},
  title  = {Patient-level splitting and external testing for ischemic stroke detection on NCCT},
  year   = {2026},
  url    = {https://github.com/amaniselmi/ncct-stroke-patient-split},
  doi    = {10.5281/zenodo.25241999}
}
```

## License

The code is released under the [MIT License](LICENSE). The datasets keep their own licenses: please check them on
their original pages before use.

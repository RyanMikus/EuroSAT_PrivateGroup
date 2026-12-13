# EuroSAT Land-Cover Classification: hand-in

**Team:** Private group · **Members:** Irena Marina, Ryan Mikus, Pananyar Rattanachaipanid

Land-cover classification of 64 × 64 Sentinel-2 patches into 10 classes (HSG Machine Learning coding challenge 2026,
Kaggle competition `7-854-1-00-machine-learning-2026-coding-challenge`). Training data: EuroSAT (Level-1C);
test data: 4,232 Kaggle images (Level-2A).

## Final models

| Track | Model | Parameters | Kaggle public | Checkpoint | Predictions | Notebook |
|---|---|---|---|---|---|---|
| ≤ 10M | E09a · EfficientNet-B0 | 4,022,950 | 72.671% | `submission/track_10M/checkpoint.pt` | `submission/track_10M/predictions.csv` | `notebooks/FINAL_10M.ipynb` |
| ≤ 1M | E26b · MobileNetV3-Small, distilled from E09a | 934,074 | 72.437% | `submission/track_1M/checkpoint.pt` | `submission/track_1M/predictions.csv` | `notebooks/FINAL_1M.ipynb` |

Both models use the 12 multispectral Sentinel-2 bands of the test set (EuroSAT's 13 bands without B10), not the RGB
version of EuroSAT.

Each `submission/track_*/` folder also holds the run's `config.json` (network, bands and input normalisation, needed to
rebuild the model from the checkpoint).

The hand-in zip is built with `python scripts/make_handin_zip.py` (written next to the repository folder); it keeps only the weights that the FINAL notebooks load, and `checkpoints.md` links every left-out weight file on GitHub.

## Where to look, by track

Notebook paths are relative to `notebooks/`; experiment notebooks are in `notebooks/experiments/`, data notebooks in
`notebooks/data/`.

### ≤ 10M track (E09a)

- `FINAL_10M.ipynb`: final model, chain and checks
- `submission/track_10M/`: checkpoint, config and predictions
- `python scripts/predict_final.py --track 10M --out predictions_10M.csv`: inference
- `E01_baseline`: EfficientNet-B0 baseline, no haze correction
- `E05_fourier`: three Fourier corrections on E04
- `E07_shape_input`: shape-focused input and topological features
- `E08_weight_averaging`: weight averaging: soup, EMA, SWA
- `E11_two_branch`: EfficientNet-B0 plus MobileNetV3-Small, one network
- `E12_pseudo_labels_r4`: pseudo-label round 4, E09a teacher
- `E13_spectral_indices`: five spectral indices as channels
- `E14_no_atmospheric_bands`: without atmospheric bands B01, B09
- `E15_ensemble`: probability averages, all over 10M
- `E16_pseudo_labels_ensemble`: pseudo-label round 5, ensemble teacher
- `E17_l2a_training`: training on Level-2A EuroSAT patches
- `E17b_l2a_summer`: Level-2A training images from midsummer
- `E18_all_image_sets`: one model, three image sets
- `E19_prior_adjustment`: class-prior adjustment of E15d ensemble
- `E20_bigger_network`: EfficientNet-B2 on upscaled 128×128 images
- `E21_fixmatch`: FixMatch consistency training on Kaggle
- `E22_ssl4eo_resnet`: ResNet-18 pretrained on Sentinel-2 (SSL4EO)
- `E23_tent`: TENT test-time adaptation of E09a
- `E24_model_soup`: weight soups of E09a family
- `E27_final_averages`: averages of the final models
- `E31_similarity_weighting`: similarity weighting of EuroSAT images

### ≤ 1M track (E26b)

- `FINAL_1M.ipynb`: final model, chain and checks
- `submission/track_1M/`: checkpoint, config and predictions
- `python scripts/predict_final.py --track 1M --out predictions_1M.csv`: inference
- `E10_small_track`: MobileNetV3-Small trained on round-3 pseudo-labels
- `E26_distillation`: E09a distilled into MobileNetV3-Small (E26b)
- `E29_distillation_variants`: distillation with other teachers, students

### Shared by both tracks

- `data/03_split`: train, validation, internal test split
- `data/04_haze_correction`: haze correction by histogram matching
- `data/06_kaggle_confidence`: uncertain Kaggle images, pseudo-label selection
- `E02_hist_split`: baseline trained on hist_split images
- `E03_adabn`: AdaBN: BatchNorm statistics from Kaggle
- `E04_contrast_aug`: contrast and brightness augmentation recipe
- `E06_pseudo_labelling`: pseudo-label rounds 1 and 2
- `E09_pseudo_labels_r3`: round 3: E09a, E26b's teacher
- `E25_adabn_layers_calibration`: layer-wise AdaBN and model calibration
- `data/01`, `02`, `05`, `07`–`10`: data analysis (exploration, quality, Fourier, topology, water and vegetation, label convention, remaining errors)

## Method

The EuroSAT training images (Level-1C, with haze) are matched to the Kaggle test images (Level-2A) by histogram
matching, separately for land and water images (`hist_split`). During training every image is rotated and flipped at
random, and most also get random contrast and brightness changes, because the test images have more contrast within
each image. Three rounds of pseudo-labelling then add Kaggle test images to the training set, labelled by the best
earlier model and kept only where its predictions agree across all 8 rotations/flips of the image. AdaBN recomputes the
BatchNorm statistics of a trained network on the test images; it was used for the pseudo-label teachers, but both
final models are submitted without it. The 1M model is trained on E09a's class probabilities for all 4,232 test images
(knowledge distillation, temperature 4) instead of hard pseudo-labels. Both models predict the average class
probabilities over the 8 rotations/flips of each test image.

## Setup

Python 3.14 (tested with 3.14.4; GPU: Apple MPS, CUDA or CPU are picked automatically). From the repository root:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Data (not in Git): save a Kaggle API token as described in [Kaggle token](#kaggle-token), then

```bash
python scripts/download_data.py --ms-only      # EuroSAT 13-band GeoTIFFs (~2 GB) -> data/eurosat/
python scripts/download_data.py --kaggle-only  # Kaggle test set and CSVs -> data/kaggle/
```

Inference needs only `data/kaggle/`; the FINAL notebooks also need `data/eurosat/` (internal test split). The first
run builds `data/cache/` (about 3 GB).

## Inference

```bash
python scripts/predict_final.py --track 10M --out predictions_10M.csv
python scripts/predict_final.py --track 1M --out predictions_1M.csv
```

`--test-dir` points to another folder of `test_<id>.npy` files (default `data/kaggle/testset/testset`). The script
rebuilds the model from `submission/track_*/`, predicts with 8-view test-time augmentation and no AdaBN, and writes
`test_id,label`; on the competition test set its output equals `submission/track_*/predictions.csv` label for label.

## Reproduce training

- **Final step.** In `notebooks/FINAL_10M.ipynb` or `notebooks/FINAL_1M.ipynb`, set `LOAD_RUNS["E09a"] = None` or
  `LOAD_RUNS["E26b"] = None` and run all cells. This retrains the final model from files in Git: the split,
  `artifacts/preprocessing/hist_split.json`, and the teacher's weights (E06c + AdaBN for E09a, E09a for E26b). It writes
  a new run folder (about 22 and 4 minutes on an Apple-silicon GPU). GPU training is not bit-for-bit reproducible,
  so a retrained model is close to, but not identical with, the submitted one.
- **Full chain.** Run the notebooks in the order of the chain table in `FINAL_10M.ipynb` with their `LOAD_RUN(S)`
  entries set to `None`: `data/03_split`, `data/04_haze_correction`, `E01`–`E05`, `data/06_kaggle_confidence`, `E06`,
  `E09`, then `E10` and `E26` for the 1M model. Three intermediate runs of that chain have **no saved weights** (they
  were not committed): E06a, E06a + AdaBN (labels for round 2) and E06c without AdaBN. Their run folders keep config,
  history, metrics and submission. Every other run in the chain, including the round-3 teacher E06c + AdaBN, has its
  `model.pt` in Git. A full re-run trains new models at every step, so its pseudo-labels and scores will differ
  slightly from the saved ones.

## Repository map

| Folder | Content |
|---|---|
| `artifacts/` | small outputs of the data notebooks: split, fitted corrections, per-image tables, leaderboard probes |
| `data/` | downloaded data and caches (not in Git; created by `scripts/download_data.py`) |
| `notebooks/` | `FINAL_10M` / `FINAL_1M`, `00_results_overview`, `data/` (analysis, 01–10) and `experiments/` (E01–E31; the E28 check is in E27, E30 is `data/10`) |
| `runs/` | one folder per training run: config, history, metrics, submission; weights for submitted runs and teachers |
| `scripts/` | data download (EuroSAT, Kaggle, Level-2A patches for E17), `predict_final.py` (inference for both tracks), `make_ensemble.py` (ensemble submissions), `make_handin_zip.py` (hand-in zip) |
| `src/` | shared Python code: data loading, corrections, models, training, pseudo-labels, distillation, diagnostics |
| `submission/` | the hand-in: one checkpoint, config and predictions file per track |

## Results

All runs submitted to Kaggle (E01–E31), generated from `runs/*/config.json` and `metrics.json`. A description ending in
"+ AdaBN balanced" is AdaBN applied to a trained network, not a separate training run. Ensembles count the parameters of all their members.
"Fits" is the smallest track whose limit the run meets. Public-score differences below about 1 point (about 20 of the
~2,100 public images) are within noise.

| Exp. | Run folder | Kaggle public | Parameters | Fits | Description (from config.json) |
|---|---|---|---|---|---|
| E01 | `2026-10-12_0824_baseline_effb0` | 56.48% | 4,022,950 | 10M | EfficientNet-B0, 12 bands, no correction |
| E02 | `2026-10-12_0910_hist_split_effb0` | 64.06% | 4,022,950 | 10M | + histogram matching of training images (hist_split) |
| E03 | `2026-10-12_1009_adabn_balanced_hist_split` | 65.28% | 4,022,950 | 10M | E02 + AdaBN balanced (water share matched) |
| E04 | `2026-10-12_1040_adabn_balanced_contrast_aug_hist_split_effb0` | 68.18% | 4,022,950 | 10M | hist_split + contrast/brightness augmentation + AdaBN balanced |
| E04 | `2026-10-12_1040_contrast_aug_hist_split_effb0` | 64.39% | 4,022,950 | 10M | hist_split + contrast/brightness augmentation |
| E05b | `2026-10-12_1131_adabn_balanced_spectral_contrast_aug_hist_split_effb0` | 67.85% | 4,022,950 | 10M | E04 + Fourier B: spectral matching + AdaBN balanced |
| E05a | `2026-10-12_1153_adabn_balanced_fda_contrast_aug_hist_split_effb0` | 66.26% | 4,022,950 | 10M | E04 + Fourier A: FDA augmentation + AdaBN balanced |
| E05c | `2026-10-12_1214_adabn_balanced_lowfreq_eq_contrast_aug_hist_split_effb0` | 67.90% | 4,022,950 | 10M | E04 + Fourier C: low-frequency equaliser layer + AdaBN balanced |
| E06a | `2026-10-12_1515_adabn_balanced_pseudo_label_contrast_aug_hist_split_effb0` | 70.71% | 4,022,950 | 10M | hist_split + contrast aug + pseudo-labelled Kaggle images + AdaBN balanced |
| E06b | `2026-10-12_1554_pseudo_label_r2_contrast_aug_hist_split_effb0` | 70.99% | 4,022,950 | 10M | hist_split + contrast aug + pseudo-labels round 2 (from E06a + AdaBN) |
| E06c | `2026-10-12_1625_pseudo_label_r2_x2_contrast_aug_hist_split_effb0` | 71.08% | 4,022,950 | 10M | hist_split + contrast aug + pseudo-labels round 2 (from E06a + AdaBN), 2x |
| E06c | `2026-10-12_1626_adabn_balanced_pseudo_label_r2_x2_contrast_aug_hist_split_effb0` | 71.50% | 4,022,950 | 10M | hist_split + contrast aug + pseudo-labels round 2 (from E06a + AdaBN), 2x + AdaBN balanced |
| E07a | `2026-10-13_1810_adabn_balanced_shape_pl_r2_x2_contrast_aug_hist_split_effb0` | 70.24% | 4,029,350 | 10M | shape-focused input (per-image standardisation + statistics branch) + E06c setup (pseudo-labels r2, 2x) + AdaBN balanced |
| E07a | `2026-10-13_1810_ensemble_e10_shape_pl_r2_x2_contrast_aug_hist_split_effb0` | 70.99% | 8,052,300 | 10M | E06c + AdaBN averaged with shape-focused input (per-image standardisation + statistics branch) + E06c setup (pseudo-labels r2, 2x) + AdaBN |
| E08a | `2026-10-13_1843_adabn_balanced_soup_e09_e10_effb0` | 71.69% | 4,022,950 | 10M | model soup of E06b, E06c (weights averaged) + AdaBN balanced |
| E09a | `2026-10-15_1829_pl_r3_view_agree_contrast_aug_hist_split_effb0` | 72.67% | 4,022,950 | 10M | hist_split + contrast aug + pseudo-labels round 3 (E06c teacher, 8 views agree), 2x |
| E09a | `2026-10-15_1830_adabn_balanced_pl_r3_view_agree_contrast_aug_hist_split_effb0` | 71.78% | 4,022,950 | 10M | hist_split + contrast aug + pseudo-labels round 3 (E06c teacher, 8 views agree), 2x + AdaBN balanced |
| E10a | `2026-10-24_2328_adabn_balanced_pl_r3_view_agree_contrast_aug_hist_split_mnv3s` | 70.61% | 934,074 | 1M | MobileNetV3-Small (small track), E09a setup: hist_split + contrast aug + pseudo-labels round 3 (E06c teacher, 8 views agree), 2x + AdaBN balanced |
| E10a | `2026-10-24_2328_pl_r3_view_agree_contrast_aug_hist_split_mnv3s` | 70.94% | 934,074 | 1M | MobileNetV3-Small (small track), E09a setup: hist_split + contrast aug + pseudo-labels round 3 (E06c teacher, 8 views agree), 2x |
| E11a | `2026-10-25_0017_pl_r3_view_agree_contrast_aug_hist_split_two_branch` | 71.92% | 4,957,014 | 10M | Two-branch EfficientNet-B0 + MobileNetV3-Small, one input layer, init from E09a + E10a, fine-tuned 10 epochs; E09a data |
| E11a | `2026-10-25_0018_adabn_balanced_pl_r3_view_agree_contrast_aug_hist_split_two_branch` | 71.27% | 4,957,014 | 10M | Two-branch EfficientNet-B0 + MobileNetV3-Small, one input layer, init from E09a + E10a, fine-tuned 10 epochs; E09a data + AdaBN balanced |
| E12a | `2026-10-25_0052_pl_r4_view_agree_contrast_aug_hist_split_effb0` | 72.34% | 4,022,950 | 10M | hist_split + contrast aug + pseudo-labels round 4 (E09a teacher without AdaBN, 8 views agree), 2x |
| E12a | `2026-10-25_0053_adabn_balanced_pl_r4_view_agree_contrast_aug_hist_split_effb0` | 72.39% | 4,022,950 | 10M | hist_split + contrast aug + pseudo-labels round 4 (E09a teacher without AdaBN, 8 views agree), 2x + AdaBN balanced |
| E13a | `2026-10-28_0931_indices_pl_r3_view_agree_contrast_aug_hist_split_effb0` | 71.83% | 4,024,390 | 10M | E09a + spectral index channels (NDVI, NDWI, MNDWI, NDBI, NDRE) |
| E13a | `2026-10-28_0932_adabn_balanced_indices_pl_r3_view_agree_contrast_aug_hist_split_effb0` | 72.11% | 4,024,390 | 10M | E09a + spectral index channels (NDVI, NDWI, MNDWI, NDBI, NDRE) + AdaBN balanced |
| E14a | `2026-10-28_1056_adabn_balanced_no_b01_b09_pl_r3_view_agree_contrast_aug_hist_split_effb0` | 71.55% | 4,022,374 | 10M | E09a without the atmospheric bands B01 and B09 (10 bands) + AdaBN balanced |
| E14a | `2026-10-28_1056_no_b01_b09_pl_r3_view_agree_contrast_aug_hist_split_effb0` | 72.11% | 4,022,374 | 10M | E09a without the atmospheric bands B01 and B09 (10 bands) |
| E15a | `2026-10-28_1112_ensemble_e15a_e09a_e12a_e13a` | 72.81% | 12,070,290 | **over 10M limit** | average of E09a, E12a+AdaBN, E13a+AdaBN |
| E15b | `2026-10-28_1112_ensemble_e15b_e09a_e12a_e13a_e11a` | 72.62% | 17,027,304 | **over 10M limit** | average of E09a, E12a+AdaBN, E13a+AdaBN, E11a |
| E15c | `2026-10-28_1112_ensemble_e15c_e09a_e12a_e13a_e11a_e14a` | 72.58% | 21,049,678 | **over 10M limit** | average of E09a, E12a+AdaBN, E13a+AdaBN, E11a, E14a |
| E15d | `2026-10-28_1412_ensemble_e15d_e09a_e12a_e13a_e17a` | 72.95% | 16,093,240 | **over 10M limit** | average of E09a, E12a+AdaBN, E13a+AdaBN, E17a |
| E15e | `2026-10-28_1412_ensemble_e15e_e09a_e13a_e17a` | 72.77% | 12,070,290 | **over 10M limit** | average of E09a, E13a+AdaBN, E17a |
| E15f | `2026-10-30_1040_ensemble_e15f_e09a_e12a_e13a_e17a_e17b` | 72.81% | 20,116,190 | **over 10M limit** | average of E09a, E12a+AdaBN, E13a+AdaBN, E17a, E17b |
| E15h | `2026-10-30_1040_ensemble_e15h_e09a_e12a_e13a_e17a_e17b_e18a` | 72.67% | 24,139,140 | **over 10M limit** | average of E09a, E12a+AdaBN, E13a+AdaBN, E17a, E17b, E18a |
| E15i | `2026-10-30_1040_ensemble_e15i_e09a_e12a_e13a_e18a` | 72.67% | 16,093,240 | **over 10M limit** | average of E09a, E12a+AdaBN, E13a+AdaBN, E18a |
| E15j | `2026-10-30_2238_ensemble_e15j_e09a_e12a_e13a_e17a_e20a` | 72.86% | 23,810,916 | **over 10M limit** | average of E09a, E12a+AdaBN, E13a+AdaBN, E17a, E20a |
| E15k | `2026-10-30_2238_ensemble_e15k_e09a_e20a_e13a_e17a` | 72.39% | 19,787,966 | **over 10M limit** | average of E09a, E20a, E13a+AdaBN, E17a |
| E16a | `2026-10-28_1147_pl_r5_ensemble_view_agree_contrast_aug_hist_split_effb0` | 72.25% | 4,022,950 | 10M | hist_split + contrast aug + pseudo-labels round 5 (E15a ensemble teacher, 8 views agree), 2x |
| E16a | `2026-10-28_1148_adabn_balanced_pl_r5_ensemble_view_agree_contrast_aug_hist_split_effb0` | 71.97% | 4,022,950 | 10M | hist_split + contrast aug + pseudo-labels round 5 (E15a ensemble teacher, 8 views agree), 2x + AdaBN balanced |
| E17a | `2026-10-28_1344_adabn_balanced_l2a_pl_r3_view_agree_contrast_aug_effb0` | 70.61% | 4,022,950 | 10M | E09a setup trained on downloaded Level-2A images of the EuroSAT patches (no hist_split) + AdaBN balanced |
| E17a | `2026-10-28_1344_l2a_pl_r3_view_agree_contrast_aug_effb0` | 71.97% | 4,022,950 | 10M | E09a setup trained on downloaded Level-2A images of the EuroSAT patches (no hist_split) |
| E17b | `2026-10-29_1359_adabn_balanced_l2a_summer_pl_r3_view_agree_contrast_aug_effb0` | 70.89% | 4,022,950 | 10M | E17a with midsummer Level-2A images (June-August 2017, 2019, 2020) + AdaBN balanced |
| E17b | `2026-10-29_1359_l2a_summer_pl_r3_view_agree_contrast_aug_effb0` | 72.02% | 4,022,950 | 10M | E17a with midsummer Level-2A images (June-August 2017, 2019, 2020) |
| E18a | `2026-10-30_1013_adabn_balanced_all_sets_pl_r3_view_agree_contrast_aug_effb0` | 68.27% | 4,022,950 | 10M | one model on EuroSAT L1C + hist_split, L2A Apr-Oct and L2A Jun-Aug (+ round-3 pseudo-labels 6x) + AdaBN balanced |
| E18a | `2026-10-30_1013_all_sets_pl_r3_view_agree_contrast_aug_effb0` | 71.92% | 4,022,950 | 10M | one model on EuroSAT L1C + hist_split, L2A Apr-Oct and L2A Jun-Aug (+ round-3 pseudo-labels 6x) |
| E19a | `2026-10-30_1241_prior_e19a_ensemble_e15d` | 72.72% | 16,093,240 | **over 10M limit** | E15d with EM prior adjustment (Saerens et al. 2002) |
| E20a | `2026-10-30_2114_pl_r3_view_agree_contrast_aug_hist_split_effb2_x2` | 71.88% | 7,717,676 | 10M | E09a setup with EfficientNet-B2 on 2x upscaled input (128x128) |
| E20a | `2026-10-30_2115_adabn_balanced_pl_r3_view_agree_contrast_aug_hist_split_effb2_x2` | 71.13% | 7,717,676 | 10M | E09a setup with EfficientNet-B2 on 2x upscaled input (128x128) + AdaBN balanced |
| E21a | `2026-10-31_0942_fixmatch_pl_r3_view_agree_contrast_aug_hist_split_effb0` | 70.10% | 4,022,950 | 10M | E09a setup + FixMatch consistency on all Kaggle images |
| E21a | `2026-10-31_0943_adabn_balanced_fixmatch_pl_r3_view_agree_contrast_aug_hist_split_effb0` | 70.28% | 4,022,950 | 10M | E09a setup + FixMatch consistency on all Kaggle images + AdaBN balanced |
| E21b | `2026-11-10_1359_fixmatch_full_pl_r3_view_agree_contrast_aug_hist_split_effb0` | 71.55% | 4,022,950 | 10M | E21a trained for all 20 epochs (no early stopping) |
| E21b | `2026-11-10_1400_adabn_balanced_fixmatch_full_pl_r3_view_agree_contrast_aug_hist_split_effb0` | 71.17% | 4,022,950 | 10M | E21a trained for all 20 epochs (no early stopping) + AdaBN balanced |
| E22a | `2026-12-11_0327_pl_r3_view_agree_contrast_aug_hist_split_r18ssl4eo` | 71.78% | 6,489,226 | 10M | E09a recipe with the SSL4EO-S12 MoCo ResNet-18 (Sentinel-2 pretrained, layer4[0] only, no stem maxpool) instead of ImageNet EfficientNet-B0 |
| E22a | `2026-12-11_0328_adabn_balanced_pl_r3_view_agree_contrast_aug_hist_split_r18ssl4eo` | 71.97% | 6,489,226 | 10M | E09a recipe with the SSL4EO-S12 MoCo ResNet-18 (Sentinel-2 pretrained, layer4[0] only, no stem maxpool) instead of ImageNet EfficientNet-B0 + AdaBN balanced |
| E09a+E22a | `2026-12-11_1226_ensemble_e22avg_e09a_e22a` | 72.48% | 10,512,176 | **over 10M limit** | average of E09a and E22a (diagnostic: 10,512,176 parameters, over the 10M medium-track limit) |
| E23a | `2026-12-11_1232_tent_lr1e-3_p1_pl_r3_view_agree_contrast_aug_hist_split_effb0` | 72.67% | 4,022,950 | 10M | hist_split + contrast aug + pseudo-labels round 3 (E06c teacher, 8 views agree), 2x + TENT (lr 1e-3, 1 pass) |
| E24b | `2026-12-11_1315_soup_e24b_e09a_e12a_e16a_effb0` | 72.25% | 4,022,950 | 10M | model soup of E09a, E12a, E16a (weights averaged), BatchNorm re-measured on EuroSAT training images, no AdaBN |
| E25a | `2026-12-11_1330_adabn_late_contrast_aug_hist_split_effb0` | 66.87% | 4,022,950 | 10M | hist_split + contrast/brightness augmentation (E04) + AdaBN balanced on the last third of the BatchNorm layers + head only |
| E26b | `2026-12-11_1348_distill_e09a_t4_contrast_aug_hist_split_mnv3s` | 72.44% | 934,074 | 1M | MobileNetV3-Small (small track), E10a recipe, distilled from E09a's 8-view TTA probabilities on all Kaggle images, T=4 |
| E27A | `2026-12-11_2140_ensemble_e27a_e09a_e26b` | 72.62% | 4,957,024 | 10M | average of E09a, E26b |
| E27D | `2026-12-11_2140_ensemble_e27d_e09a_e26b_e29c` | 72.91% | 5,891,098 | 10M | average of E09a, E26b, E29c |
| E29c | `2026-12-11_1903_distill_e15d_t4_contrast_aug_hist_split_mnv3s` | 72.53% | 934,074 | 1M | MobileNetV3-Small (small track), E10a recipe, distilled from E15d's 8-view TTA probabilities on all Kaggle images, T=4 |
| E31b | `2026-12-11_1948_simweight_pc_pl_r3_view_agree_contrast_aug_hist_split_effb0` | 72.06% | 4,022,950 | 10M | E09a recipe + per-sample loss weights on the EuroSAT images from per-class Kaggle-similarity models (E15d labels, confidence >= 0.9) |

## Use of an LLM

Parts of the code and documentation were generated with an LLM (Claude, ChatGPT or Codex) and reviewed by the team.
Every code file and notebook says so in its header.

## Data licence and attribution

EuroSAT (Helber et al.), MIT license, based on Copernicus Sentinel data. `LICENSE` is the MIT licence of the original
EuroSAT repository (Patrick Helber, 2023), which this repository was forked from.
Sources and references are listed unchanged in [Data sources](#data-sources) and [References](#references) below.

---

# Project log

The project's working README, unchanged.

# EuroSAT Land-Cover Classification

Land-cover classification of 64 × 64 Sentinel-2 image patches into 10 classes, for the
Machine Learning coding challenge at the University of St. Gallen (Kaggle competition
`7-854-1-00-machine-learning-2026-coding-challenge`).

**The core difficulty:** the training data (EuroSAT) is Sentinel-2 **Level-1C**, with haze,
while the Kaggle test data is **Level-2A**, atmospherically corrected. Models reach about 99% on
EuroSAT but far less on Kaggle. Most of the work in this repository is about closing that gap.

## Quick start for the team

1. Set up the environment, the Kaggle token and the data: see [Setup](#setup) below (once, about 15 minutes).
2. Open `notebooks/00_results_overview.ipynb` for where the project stands.
3. Read the notebooks in order: `data/01` → `09`, then `experiments/E01` → `E12`. Each one starts
   with a short explanation and ends with its result.

### Where do I…?

| I want to… | Go to |
|---|---|
| see all results and what we learned | `notebooks/00_results_overview.ipynb` |
| understand the data and the train/test difference | `notebooks/data/01_eda.ipynb` |
| see how the haze correction works | `notebooks/data/04_haze_correction.ipynb`, code in `src/preprocessing.py` |
| reproduce a Kaggle score exactly | the experiment's notebook in `notebooks/experiments/`, run as is (`LOAD_RUN` / `LOAD_RUNS` load the saved models) |
| try a new idea | copy the closest `E…` notebook as the next number, change its settings block, set `LOAD_RUN = None` |
| change the model, training loop or augmentation | `src/models.py`, `src/training.py` |
| add a new data correction | `src/preprocessing.py` or `src/fourier.py`, then fit and save it in a `data/` notebook |
| submit to Kaggle | [Submitting to Kaggle](#submitting-to-kaggle) below |

## Results so far

This table ends at E12; the full table of all submitted runs (E01–E31) is in the [Results](#results) section at the top.

| Notebook | Change | Internal test | Kaggle public |
|---|---|---|---|
| E01 | EfficientNet-B0, 12 bands, no correction | 98.79% | 56.48% |
| E02 | + histogram matching of training images (`hist_split`) | 98.64% | 64.06% |
| E03 | E02 + AdaBN on Kaggle images, water share matched (no retraining) | – | 65.28% |
| E04 | E02 + contrast/brightness augmentation | 98.77% | 64.39% |
| E04 | E02 + contrast/brightness augmentation + AdaBN balanced | – | 68.18% |
| E05a | E04 + Fourier A: FDA augmentation (+ AdaBN) | 98.8% | 66.26% |
| E05b | E04 + Fourier B: spectral matching (+ AdaBN) | 98.6% | 67.85% |
| E05c | E04 + Fourier C: low-frequency equaliser layer (+ AdaBN) | 98.8% | 67.90% |
| E06a | E04 + pseudo-labelled Kaggle images, round 1 (150 per class) + AdaBN balanced | 98.96% | 70.71% |
| E06b | round 2: pseudo-labels from E06a (up to 250 per class); without AdaBN | 98.81% | 70.99% |
| E06c | E06b with pseudo-labels used 2× per epoch + AdaBN balanced (without AdaBN 71.08%) | 98.94% | 71.50% |
| E07a | E06c with shape-focused input (per-image standardisation + statistics branch) + AdaBN balanced | 98.17% | 70.24% |
| E07a | ensemble: E06c + E07a (averaged probabilities) | – | 70.99% |
| E07b | E07a + topological features (persistent homology, `data/07`) + AdaBN balanced | 97.53% | – |
| E08a | model soup: weights of E06b + E06c averaged (no training) + AdaBN balanced | 99.0% | 71.69% |
| E08b | E06c setup with EMA weight averaging (+ checkpoints for "training less") + AdaBN balanced | 98.8% | 71.55% |
| E09a | round 3: all pseudo-labels whose 8 views agree, single teacher E06c + AdaBN, **no AdaBN** | 98.86% | **72.67%** |
| E09a | same model + AdaBN balanced | – | 71.78% |
| E09b | E09a + soft pseudo-labels (teacher probabilities) for the uncertain images | 98.62% | – |
| E10a | **small track:** MobileNetV3-Small (934k parameters), E09a setup, no AdaBN (with AdaBN 70.61%) | 98.02% | 70.94% |
| E11a | two-branch network: EfficientNet-B0 + MobileNetV3-Small behind one input layer (4.96M), no AdaBN (with 71.27%) | 98.72% | 71.92% |
| E12a | round 4: pseudo-labels from E09a (no AdaBN), no AdaBN (with AdaBN 72.39%) | 98.32% | 72.34% |

Medium track (limit 10M): EfficientNet-B0 4,022,950 parameters (E07a: 4,029,350; E07b: 4,058,854; E11a: 4,957,014).
Small track (limit 1M): MobileNetV3-Small 934,074 parameters (E10a). Since E09a, AdaBN no longer helps (see `00_results_overview`, lesson 12). `notebooks/00_results_overview.ipynb`
builds this table and charts automatically from `runs/`.

## Repository structure

```
notebooks/
  00_results_overview.ipynb   all runs and scores, charts, lessons learned
  data/          data analysis and preprocessing (01–09)
  experiments/   one notebook per experiment (E01 … E12; E05–E09 with variants a, b, c), each linked to its run folders
src/           shared Python code imported by the notebooks
scripts/       data download scripts
artifacts/     small results of the data notebooks, shared via Git
  splits/        train/val/test split (03_split)
  preprocessing/ fitted haze and Fourier corrections and their comparisons (04, 05)
  quality_flags.csv  data quality flags (02_data_quality)
  kaggle_confidence.csv  per-image confidence of the best models on Kaggle (06), used for pseudo-labels
  kaggle_water_vegetation.csv  water and vegetation measures per Kaggle image (08)
  probes/        leaderboard probe submissions of 09_label_convention
runs/          one folder per training run, shared via Git (weights only for submitted runs)
data/          raw data and caches, NOT in Git (download with scripts/)
```

**Rule of thumb:** `data/` holds what can be downloaded again. `artifacts/` and `runs/` hold what
we created ourselves and need to share.

### Notebooks

| Notebook | Purpose |
|---|---|
| `00_results_overview` | All runs, Kaggle scores, domain-gap chart, lessons learned (reads `runs/`) |
| **`data/`** | |
| `01_eda` | Exploratory analysis: class balance, band order, brightness and resolution differences between train and test |
| `02_data_quality` | Quality checks (duplicates, broken bands, outliers, haze). Nothing removed, unusual images flagged |
| `03_split` | Stratified 70/15/15 train/val/test split; neighbouring patches kept in the same split |
| `04_haze_correction` | Compares haze corrections (linear, histogram matching variants). No training needed |
| `05_fourier_analysis` | Frequency analysis of the remaining train/test difference; compares three Fourier methods without training |
| `06_kaggle_confidence` | Which Kaggle images the best model is unsure about (classes, pairs, examples); basis for pseudo-labelling |
| `07_topological_features` | Persistent homology (`gudhi`): do shapes transfer better than band values? Topological features vs spectral statistics |
| `08_vegetation_shift` | Water and vegetation on Kaggle vs EuroSAT: uncertain SeaLake images, greener and wetter crops, which class cues survive |
| `09_label_convention` | Does Kaggle label mixed water/vegetation scenes differently? EuroSAT's rule per water share, three leaderboard probes |
| **`experiments/`** | |
| `E01_baseline` | Baseline model, reference for all improvements |
| `E02_hist_split` | Baseline with the best haze correction (`hist_split`) |
| `E03_adabn` | AdaBN: re-measures the BatchNorm statistics on Kaggle images (no training) |
| `E04_contrast_aug` | Contrast/brightness augmentation during training, with and without AdaBN |
| `E05_fourier` | Fourier methods: a FDA augmentation, b spectral matching, c low-frequency equaliser layer (each + AdaBN) |
| `E06_pseudo_labelling` | Training with pseudo-labelled Kaggle images: a round 1, b round 2, c round 2 with 2× weight |
| `E07_shape_input` | Shape-focused input (per-image standardisation): a without, b with topological features; ensembles with E06c |
| `E08_weight_averaging` | a model soup (averaged weights of E06 runs, no training); b one run with checkpoints, EMA and SWA |
| `E09_pseudo_labels_r3` | Round 3 from one teacher: a all images whose 8 views agree (best model), b plus soft labels |
| `E10_small_track` | Small track (≤ 1M parameters): MobileNetV3-Small with the E09a setup |
| `E11_two_branch` | One network with an EfficientNet-B0 and a MobileNetV3-Small branch behind one input layer, started from E09a + E10a |
| `E12_pseudo_labels_r4` | Round 4 with E09a (no AdaBN) as teacher |

Each experiment notebook starts with its settings (`CORRECTIONS`, `cfg`, ...), so what it changes is
visible at the top; the shared steps live in `src/experiment.py` (`finish_run` does internal test, Kaggle
predictions, saving and AdaBN in one call). E05–E09 hold several variants of one idea, each in its own section, with a
comparison at the end; `LOAD_RUNS` maps every variant to its run folder. A new experiment: copy the closest `E…`
notebook, give it the next number (or add a variant), change the settings, set its `LOAD_RUN(S)` entry to `None`.

Experiment notebooks have a `LOAD_RUN` setting: with a run folder set, they skip training, load the
saved weights (`model.pt` from Git) and recompute all results and the exact submission file in
about a minute. Set `LOAD_RUN = None` to train a new model; retraining gives a very similar but not
identical model (GPU calculations are not bit-for-bit reproducible), so Kaggle scores can differ
by about 1–2 points.

### `src/`

| File | Content |
|---|---|
| `data.py` | Band orders and mapping, class list, paths, loading (with a fast `.npy` cache in `data/cache/`) |
| `preprocessing.py` | Haze corrections: histogram matching (`HistogramMatcher`, `SplitMatcher`), linear percentile matching |
| `models.py` | Model builders; adapts pretrained RGB weights to 12 bands; MobileNetV3-Small (small track); shape-focused model (`ShapeFocusedNet`); two-branch network (`TwoBranchNet`); track parameter limits |
| `experiment.py` | Shared steps of the experiment notebooks: loading and correcting data, AdaBN, `finish_run`, pseudo-label selection, variant comparison, plots |
| `training.py` | GPU training loop (hard or soft/weighted targets), early stopping, optional EMA and checkpoints, prediction with test-time augmentation, saving and loading runs |
| `fourier.py` | Fourier methods: FDA augmentation, spectral matching, low-frequency equaliser layer |
| `topology.py` | Topological features (persistent homology with `gudhi`) for `07_topological_features` and `E07b` |
| `utils.py` | Device selection (CUDA → Apple GPU → CPU), seeding, parameter count |
| `plot_style.py` | Shared plot colours and style |

### A run folder

```
runs/<date>_<name>/
  config.json     model, bands, preprocessing, normalisation, hyperparameters
  history.csv     loss, accuracy and Kaggle monitoring per epoch
  metrics.json    validation / internal test accuracy, Kaggle public score
  submission.csv  the file submitted to Kaggle
  model.pt        trained weights (EfficientNet-B0 16 MB, MobileNetV3-Small 4 MB, two-branch 19 MB; in Git only for runs submitted to Kaggle)
  variants/       E08b only: checkpoints, EMA and SWA weights (not in Git) with their own submission/metrics
```

## Setup

macOS, from the repository root:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name eurosat --display-name "EuroSAT (.venv 3.14)"
```

In VS Code, select the kernel **EuroSAT (.venv 3.14)** for the notebooks.

### Kaggle token

1. Join the competition on Kaggle and accept its rules.
2. Kaggle → Settings → API → **Generate New Token**. Copy the token value (starts with `KGAT_`;
   it is shown only once). The token *name* is not the token.
3. Save it, without echoing it to the terminal:

```bash
mkdir -p ~/.kaggle
read -s "TOKEN?Paste Kaggle token: " && printf '%s' "$TOKEN" > ~/.kaggle/access_token && unset TOKEN
chmod 600 ~/.kaggle/access_token
```

Never commit tokens. (`kagglehub.login()` only keeps the token for the current Python process,
so it does not work for the download scripts.)

### Download data

```bash
python scripts/download_data.py --ms-only      # EuroSAT 13-band GeoTIFFs (~2 GB)
python scripts/download_data.py --kaggle-only  # Kaggle test set and CSVs
```

| Command | Description |
| --- | --- |
| `python scripts/download_data.py` | Everything (also the RGB version, which the notebooks don't need) |
| `python scripts/download_data.py --eurosat-only` | Both EuroSAT datasets |
| `python scripts/download_data.py --rgb-only` | Only the RGB EuroSAT dataset |
| `python scripts/download_data.py --force` | Force re-download |

The first notebook run builds `data/cache/` (about 3 GB, one minute).

## Hardware

Training uses the GPU automatically: CUDA if available, otherwise the Apple GPU (MPS), otherwise
the CPU. On an M4 MacBook one training run (20 epochs) takes about 18 minutes; on the CPU it would
take days. The MacBook Air throttles under long load, so expect roughly 20–40% longer.

Distributing one run over several laptops is not worth it. Run **different experiments in
parallel**, one per teammate.

## Submitting to Kaggle

```bash
kaggle competitions submit -c 7-854-1-00-machine-learning-2026-coding-challenge \
  -f runs/<run>/submission.csv -m "<what changed>"
kaggle competitions submissions -c 7-854-1-00-machine-learning-2026-coding-challenge
```

Limit: 15 submissions per day. Write the public score into the run's `metrics.json`.

## Team workflow

- **One change per experiment**, each in its own `E…` notebook and run folder, so every
  Kaggle score can be traced to exactly one change. Re-run `00_results_overview` afterwards.
- **Don't edit the same notebook at the same time**: notebooks are hard to merge in Git.
- Notebooks are committed **with outputs** (they are the documentation). Run them top to bottom
  before committing.
- **Weights of every run submitted to Kaggle go into Git.** `model.pt` files are ignored by default;
  add a submitted run's weights explicitly with `git add -f runs/<run>/model.pt`. Then anyone can
  reproduce the exact model and score with `LOAD_RUN`. Also add the weights of a teacher model that a notebook
  loads (e.g. the E06c + AdaBN teacher of E09/E12). Weights of other runs stay local. Exception: the submitted
  E06a/E06b/E06c (no AdaBN), E07a and E08a weights were not committed, so those notebooks can only retrain.

## Data sources

- EuroSAT, official Zenodo record: https://zenodo.org/records/7711810
  (`EuroSAT_MS.zip`: 13 Sentinel-2 bands, 27,000 labelled images, 10 classes). MIT license,
  based on Copernicus Sentinel data.
- Kaggle competition `7-854-1-00-machine-learning-2026-coding-challenge`: Level-2A test set
  (4,232 images, 12 bands without B10) and submission format.

## References

1. Helber, P., Bischke, B., Dengel, A., & Borth, D. (2019). "EuroSAT: A Novel Dataset and Deep
   Learning Benchmark for Land Use and Land Cover Classification." IEEE JSTARS.
2. Helber, P., Bischke, B., Dengel, A., & Borth, D. (2018). "Introducing EuroSAT: A Novel Dataset
   and Deep Learning Benchmark for Land Use and Land Cover Classification." IGARSS 2018.
3. Tan, M., & Le, Q. (2019). "EfficientNet: Rethinking Model Scaling for Convolutional Neural
   Networks." ICML. ImageNet weights from torchvision.
4. Last year's solution (team M.A.R.S, 2025) was used as a reference for the problem analysis.
   All code in this repository was written independently.

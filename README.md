# Comparing Compositional Data Preprocessing Methods for Microbiome Machine Learning

Stefan Maniu Secuiu — CSE3000 Research Project, TU Delft

## Overview

Benchmark study comparing 15 compositional and distributional preprocessing methods across 8 classifiers on the HMP2 gut metagenomics dataset. The classification task is 3-class IBD diagnosis: Crohn's disease (CD), ulcerative colitis (UC), and non-IBD controls. Evaluation uses repeated nested 5×5 cross-validation stratified by subject (25 outer folds per combination), with macro-averaged F1 as the primary metric.

## Repository structure

```
scripts/     Python scripts for data preparation, evaluation, and statistical analysis
notebooks/   Jupyter notebooks for results visualisation and feature space analysis
tests/       Unit and integration tests
docs/        Output results, statistics, and figures
data/        Raw and cleaned dataset (not tracked by git — see Data section)
```

## Requirements

Docker and Docker Desktop. All dependencies are managed inside the container.

For notebooks only, install the notebook requirements locally:

```bash
pip install -r requirements-notebooks.txt
nbstripout --install  # strips outputs before git commits
```

On Windows, install `make` via:

```powershell
winget install GnuWin32.Make
```

## Commands

```bash
make build    # build the Docker image
make prepare  # prepare the cleaned dataset from raw files
make stats    # compute dataset statistics
make run      # run the full evaluation (interactive)
make analyse  # run pairwise statistical analysis on results
make test     # run the test suite
```

Alternatively, run Docker commands directly:

```bash
docker compose build
docker compose run --rm benchmark python scripts/prepare_datasets.py
docker compose run --rm benchmark python scripts/dataset_statistics.py
docker compose run --rm benchmark
docker compose run --rm benchmark python scripts/statistical_analysis.py
docker compose run --rm benchmark python -m pytest tests/
```

## Data

Data is not committed to this repository. Download the HMP2 dataset manually and place files as described below.

### HMP2 (IBDMDB)

Source: [https://ibdmdb.org/](https://ibdmdb.org/) — Results page, HMP2 Metagenomics (MGX), week 2018.18, Merged Table tab. Accessed 2026-05-03.

Download:

- `taxonomic_profiles_3.tsv.gz` → extract and rename to `hmp2_mgx_taxonomy.tsv`
- `HMP2 Metadata` button → save as `hmp2_metadata_2018-08-20.csv`

Place both files in: `data/hmp2/`

## Workflow

### Step 1 — Prepare cleaned dataset

Filters to species-level features, unifies class labels (CD / UC / nonIBD), and saves cleaned files alongside the raw data.

```bash
make prepare
```

Output:

- `data/hmp2/hmp2_species.csv`
- `data/hmp2/hmp2_labels.csv`

### Step 2 — Compute dataset statistics

Computes sample count, feature count, sparsity, sequencing depth, and class distribution.

```bash
make stats
```

Output:

- `docs/dataset_statistics.csv`
- `docs/dataset_statistics.json`

### Step 3 — Run evaluation

Runs the full benchmark interactively. Prompts to select classifiers and preprocessing variants, then runs repeated nested cross-validation and saves results.

```bash
make run
```

Output (saved on confirmation):

- `docs/results/results_per_fold_<timestamp>.csv` — per-fold macro F1 and per-class F1
- `docs/results/results_aggregated_<timestamp>.csv` — mean and std across 25 outer folds
- `docs/results/audit_<timestamp>.json` — full fold-level audit log with confusion matrices and inner CV results

To run with verbose output:

```bash
make run-verbose
```

### Step 4 — Statistical analysis

Runs pairwise Wilcoxon signed-rank tests on the 25 per-fold F1 scores for each preprocessing pair, with Benjamini-Hochberg FDR correction (α = 0.05). Prompts to select a results file and classifiers to analyse.

```bash
make analyse
```

Output:

- `docs/results/statistical_analysis_<timestamp>.csv`

## Dataset

| Dataset | Samples | Subjects | Species | Sparsity | CD  | UC  | nonIBD |
| ------- | ------- | -------- | ------- | -------- | --- | --- | ------ |
| HMP2    | 1,626   | 132      | 578     | 91.3%    | 750 | 459 | 417    |

Multiple longitudinal samples per subject; cross-validation folds are split at the subject level to prevent data leakage.

## Classifiers

| Name            | Description                                                                   |
| --------------- | ----------------------------------------------------------------------------- |
| `dummy`         | Majority-class baseline                                                       |
| `random_forest` | Random Forest; `n_estimators` tuned over {100, 300, 500}                     |
| `svm_linear`    | SVM linear kernel; `C` tuned over {0.01, 0.1, 1, 10}                        |
| `svm_rbf`       | SVM RBF kernel; `C` tuned over {0.1, 1, 10}, `gamma` over {scale, auto}     |
| `elastic_net`   | Logistic regression (SAGA, L1+L2, l1_ratio=0.5); `C` tuned over {1, 10, 100}|
| `mlp`           | MLP; hidden size, `alpha`, and learning rate tuned via grid search            |
| `xgboost`       | XGBoost; `n_estimators` over {100, 300}, `learning_rate` over {0.05, 0.1}   |
| `tabpfn`        | TabPFN (in-context learning, no hyperparameter tuning)                        |

All classifiers use `class_weight="balanced"` where supported. Hyperparameter tuning uses inner 5-fold `StratifiedGroupKFold` with macro F1 scoring.

## Preprocessing variants

| Name              | Description                                                   | Family               |
| ----------------- | ------------------------------------------------------------- | -------------------- |
| `raw`             | No preprocessing                                              | Normalization        |
| `tss`             | Total sum scaling (closure to [0, 1])                         | Normalization        |
| `tss_log`         | TSS followed by log(x + 1)                                    | Normalization        |
| `arcsine_sqrt`    | Arcsine square root after TSS                                 | Normalization        |
| `rank`            | Per-sample rank transform, normalized to [0, 1]               | Distribution-shaping |
| `quantile`        | Quantile transform to uniform distribution                    | Distribution-shaping |
| `zscore`          | Per-feature z-score standardization                           | Distribution-shaping |
| `clr`             | Centered log-ratio (multiplicative zero replacement, δ=1/p²)  | Compositional        |
| `ilr`             | Isometric log-ratio (multiplicative zero replacement)         | Compositional        |
| `alr`             | Additive log-ratio (reference = highest mean-abundance taxon) | Compositional        |
| `rclr`            | Robust CLR via DEICODE (non-zero entries only, no pseudocount)| Compositional        |
| `rclr_quantile`   | rCLR followed by quantile transform                           | Chained              |
| `rclr_zscore`     | rCLR followed by z-score                                      | Chained              |
| `tss_log_zscore`  | TSS + log(x+1) followed by z-score                            | Chained              |
| `presence`        | Binary detection encoding (1 if detected, 0 otherwise)        | Binary               |

## Notebooks

Notebooks require `pip install -r requirements-notebooks.txt` and the cleaned dataset (Step 1).

| Notebook                  | Description                                                         |
| ------------------------- | ------------------------------------------------------------------- |
| `01_data_overview.ipynb`  | Dataset statistics, sparsity profiles, class balance                |
| `02_results.ipynb`        | F1 heatmaps, preprocessing sensitivity, significant pairs plots, preprocessing family bars |
| `03_feature_space.ipynb`  | PCA projections of the feature space under each preprocessing variant |
| `04_feature_importance.ipynb` | Feature importance rank correlation across preprocessing pairs   |

Notebook outputs are stripped from git via `nbstripout`.

## Tests

```bash
make test
```

| File                          | Description                              |
| ----------------------------- | ---------------------------------------- |
| `tests/test_preprocessing.py` | Unit tests for all preprocessing transforms |
| `tests/test_integration.py`   | End-to-end pipeline smoke tests          |

## Dependencies

Full dependency freeze from the Docker environment:

```
array-api-compat==1.14.0
biom_format==2.1.17
certifi==2026.4.22
charset-normalizer==3.4.7
click==8.3.3
decorator==5.2.1
deicode==0.2.4
h5py==3.16.0
idna==3.13
iniconfig==2.3.0
joblib==1.5.3
natsort==8.4.0
nose==1.3.7
numpy==2.3.5
packaging==26.2
pandas==3.0.2
patsy==1.0.2
pluggy==1.6.0
prompt_toolkit==3.0.52
Pygments==2.20.0
pytest==9.0.3
python-dateutil==2.9.0.post0
questionary==2.1.1
requests==2.33.1
scikit-bio==0.7.2
scikit-learn==1.8.0
scipy==1.17.1
six==1.17.0
statsmodels==0.14.6
threadpoolctl==3.6.0
tqdm==4.67.3
urllib3==2.7.0
wcwidth==0.7.0
```

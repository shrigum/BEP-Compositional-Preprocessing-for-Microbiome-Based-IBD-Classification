# Comparing Compositional Data Preprocessing Methods for Microbiome Machine Learning Tasks

Stefan Maniu Secuiu - CSE3000 Research Project

## Overview

This repository contains the code and results for a benchmark study comparing compositional data preprocessing methods (TSS, CLR, ILR, ALR, log, rarefaction, VST, etc.) across multiple classifiers (Random Forest, SVM, Elastic Net, MLP) on human gut microbiome data. The classification task is multi-class diagnosis: Crohn's disease (CD), ulcerative colitis (UC), and non-IBD/healthy controls.

## Repository structure

```
scripts/   Python scripts for data preparation and analysis
docs/      Output statistics and results
data/      Raw and cleaned datasets (not tracked by git - see Data section below)
```

## Requirements

Docker and Docker Desktop. All dependencies are managed inside the container.

### Commands

```bash
make build    # build the Docker image
make test     # run the test suite
make run      # run evaluate.py interactively
make prepare  # run prepare_datasets.py
make stats    # run dataset_statistics.py
```

On Windows, install `make` via:

```powershell
winget install GnuWin32.Make
```

Alternatively, run the raw Docker commands directly:

```bash
docker compose build
docker compose run --rm benchmark python -m pytest tests/
docker compose run --rm benchmark
```

## Data

Data is not committed to this repository. Download the three datasets manually and place them as described below.

### 1. HMP2 (IBDMDB)

Source: [https://ibdmdb.org/](https://ibdmdb.org/) - Results page, HMP2 Metagenomics (MGX), week 2018.18, Merged Table tab.

Download:

- `taxonomic_profiles_3.tsv.gz` → extract and rename to `hmp2_mgx_taxonomy.tsv`
- `HMP2 Metadata` button → save as `hmp2_metadata_2018-08-20 (1).csv`

Place in: `data/hmp2/`

### 2. Sun et al. - GM common diseases

Source: [https://github.com/yexianingyue/GM_common_diseases](https://github.com/yexianingyue/GM_common_diseases)

Download from `data/` folder:

- `mpa4_species.profile`
- `sample.group`

Place in: `data/gmcommondiseases/`

### 3. Franzosa IBD 2019

Source: [https://github.com/borenstein-lab/microbiome-metabolome-curated-data](https://github.com/borenstein-lab/microbiome-metabolome-curated-data) - folder `data/processed_data/FRANZOSA_IBD_2019/`

Download:

- `species.tsv`
- `metadata.tsv`

Place in: `data/franzosa_ibd_2019/`

## Data Analysis

### Step 1 - Prepare cleaned datasets

Filters each dataset to species-level features only, unifies class labels (CD / UC / nonIBD), and saves cleaned files alongside the raw data.

```bash
python scripts/prepare_datasets.py
```

Output:

- `data/hmp2/hmp2_species.csv` + `hmp2_labels.csv`
- `data/franzosa_ibd_2019/franzosa_species.csv` + `franzosa_labels.csv`
- `data/gmcommondiseases/sun_species.csv` + `sun_labels.csv`

### Step 2 - Compute dataset statistics

Computes sample count, feature count, sparsity, sequencing depth, and class distribution per dataset.

```bash
python scripts/dataset_statistics.py
```

Output:

- `docs/dataset_statistics.csv`
- `docs/dataset_statistics.json`

### Step 3 - Run evaluation

Runs the full benchmark interactively. Prompts to select datasets, classifiers, and preprocessing variants, then runs nested cross-validation and prints results.

```bash
python scripts/evaluate.py
```

Classifiers: dummy (majority baseline), random forest, elastic net logistic regression.

Preprocessing variants: raw counts, TSS (total sum scaling).

Cross-validation: outer 5-fold `StratifiedGroupKFold` for evaluation, inner 5-fold `StratifiedGroupKFold` for elastic net hyperparameter tuning (`C` grid: 0.01, 0.1, 1, 10, 100). Folds are split at the subject level to prevent data leakage from repeated measures (HMP2 has multiple samples per patient).

Metrics: macro F1 (primary), per-class F1 (CD, UC, nonIBD).

Output (saved on confirmation):

- `docs/results/results_per_fold_<timestamp>.csv`
- `docs/results/results_aggregated_<timestamp>.csv`

## Datasets summary

| Dataset           | Samples | Subjects | Species | Sparsity | CD  | UC  | nonIBD |
| ----------------- | ------- | -------- | ------- | -------- | --- | --- | ------ |
| HMP2              | 1,626   | 130      | 124     | 91.3%    | 750 | 459 | 429    |
| Franzosa IBD 2019 | 220     | 220      | 17,433  | 85.3%    | 88  | 76  | 56     |
| Sun et al.        | 2,125   | 2,125    | 302     | 95.0%    | 87  | 25  | 2,172  |

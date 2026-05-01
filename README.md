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

Python 3.11+. Install dependencies with:

```bash
pip install pandas numpy
```

## Data

Data is not committed to this repository. Download the three datasets manually and place them as described below.

### 1. HMP2 (IBDMDB)

Source: https://ibdmdb.org/ - Results page, HMP2 Metagenomics (MGX), week 2018.18, Merged Table tab.

Download:
- `taxonomic_profiles_3.tsv.gz` → extract and rename to `hmp2_mgx_taxonomy.tsv`
- `HMP2 Metadata` button → save as `hmp2_metadata_2018-08-20 (1).csv`

Place in: `data/hmp2/`

### 2. Sun et al. - GM common diseases

Source: https://github.com/yexianingyue/GM_common_diseases

Download from `data/` folder:
- `mpa4_species.profile`
- `sample.group`

Place in: `data/gmcommondiseases/`

### 3. Franzosa IBD 2019

Source: https://github.com/borenstein-lab/microbiome-metabolome-curated-data - folder `data/processed_data/FRANZOSA_IBD_2019/`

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

## Datasets summary

| Dataset | Samples | Species | Sparsity | CD | UC | nonIBD |
|---|---|---|---|---|---|---|
| HMP2 | 1,638 | 578 | 91.3% | 750 | 459 | 429 |
| Franzosa IBD 2019 | 220 | 55,882* | 85.3% | 88 | 76 | 56 |
| Sun et al. | 2,131 | 2,557 | 95.0% | 87 | 25 | 2,172 |

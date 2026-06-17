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
annotated-doc==0.0.4
annotated-types==0.7.0
anyio==4.13.0
array-api-compat==1.14.0
arrow==1.4.0
astunparse==1.6.3
async-lru==2.3.0
babel==2.18.0
backoff==2.2.1
biom_format==2.1.17
bleach==6.3.0
certifi==2026.4.22
cffi==1.17.1
chardet==5.2.0
charset-normalizer==3.4.7
click==8.4.1
comm==0.2.3
contourpy==1.3.3
cycler==0.12.1
debugpy==1.8.20
decorator==5.2.1
defusedxml==0.7.1
deicode==0.2.4
distro==1.9.0
dnspython==2.7.0
einops==0.8.2
eval_type_backport==0.3.1
expecttest==0.2.1
fastjsonschema==2.21.2
filelock==3.29.0
fonttools==4.63.0
frozendict==2.4.6
fsspec==2024.10.0
h11==0.16.0
h5py==3.16.0
hf-xet==1.5.0
httpcore==1.0.9
httpx==0.28.1
huggingface_hub==1.17.0
hypothesis==6.115.5
idna==3.10.0
importlib_resources==6.4.5
iniconfig==2.3.0
ipykernel==7.2.0
isoduration==20.11.0
Jinja2==3.1.4
joblib==1.5.3
json5==0.14.0
jsonschema==4.23.0
jupyter-events==0.12.1
jupyter-lsp==2.3.1
jupyter_client==8.8.0
jupyter_core==5.9.1
jupyter_server==2.19.0
jupyter_server_terminals==0.5.4
jupyterlab==4.5.7
jupyterlab_pygments==0.3.0
jupyterlab_server==2.28.0
kiwisolver==1.5.0
lightgbm==4.6.0
lintrunner==0.12.5
markdown-it-py==4.2.0
MarkupSafe==3.0.2
matplotlib==3.10.8
mdurl==0.1.2
mistune==3.2.1
mpmath==1.3.0
natsort==8.4.0
nbclient==0.10.4
nbconvert==7.17.1
nbformat==5.10.4
nbstripout==0.9.1
nest-asyncio==1.6.0
networkx==3.4.2
ninja==1.11.1.1
nose==1.3.7
numpy==2.3.5
nvidia-cublas-cu12==12.4.5.8
nvidia-cuda-cupti-cu12==12.4.127
nvidia-cuda-nvrtc-cu12==12.4.127
nvidia-cuda-runtime-cu12==12.4.127
nvidia-cudnn-cu12==9.1.0.70
nvidia-cufft-cu12==11.2.1.3
nvidia-curand-cu12==10.3.5.147
nvidia-cusolver-cu12==11.6.1.9
nvidia-cusparse-cu12==12.3.1.170
nvidia-ml-py==13.595.45
nvidia-nccl-cu12==2.21.5
nvidia-nvjitlink-cu12==12.4.127
nvidia-nvtx-cu12==12.4.127
optree==0.13.0
overrides==7.7.0
packaging==24.2
pandas==3.0.2
pandocfilters==1.5.1
patsy==1.0.2
pillow==10.2.0
platformdirs==4.3.6
pluggy==1.5.0
posthog==7.16.2
prometheus_client==0.25.0
prompt_toolkit==3.0.48
psutil==6.1.0
pydantic==2.13.4
pydantic-settings==2.14.1
pydantic_core==2.46.4
Pygments==2.18.0
pyparsing==3.3.2
pytest==9.0.3
python-dateutil==2.9.0.post0
python-dotenv==1.2.2
python-json-logger==4.1.0
pytz==2024.2
PyYAML==6.0.2
pyzmq==27.1.0
questionary==2.1.1
referencing==0.35.1
requests==2.34.2
rfc3339-validator==0.1.4
rfc3986-validator==0.1.1
rich==15.0.0
ruamel.yaml==0.18.6
scikit-bio==0.7.2
scikit-learn==1.8.0
scipy==1.17.1
Send2Trash==2.1.0
shellingham==1.5.4
six==1.17.0
sortedcontainers==2.4.0
statsmodels==0.14.6
sympy==1.13.1
tabpfn==8.0.3
tabpfn-common-utils==0.2.21
terminado==0.18.1
threadpoolctl==3.6.0
tinycss2==1.4.0
torch==2.5.1+cu124
torchaudio==2.5.1+cu124
torchelastic==0.2.2
torchvision==0.20.1+cu124
tornado==6.5.6
tqdm==4.67.3
triton==3.1.0
typer==0.25.1
types-dataclasses==0.6.6
typing-inspection==0.4.2
typing_extensions==4.15.0
tzdata==2026.2
urllib3==2.3.0
wcwidth==0.0.5
webcolors==25.10.0
webencodings==0.5.1
websocket-client==1.9.0
xgboost==3.2.0
zstandard==0.23.0
```

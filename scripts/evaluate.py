import sys
import json
import argparse
import warnings
import tracemalloc
import subprocess
import importlib.metadata
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from collections import Counter
from time import perf_counter
from tqdm import tqdm
import questionary
from sklearn.base import clone
from sklearn.metrics import f1_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from classifiers import CLASSIFIERS
from config import RANDOM_STATE, N_FOLDS, N_REPEATS, INNER_CV_FOLDS, inner_cv
from dataset_statistics import load_hmp2, load_franzosa, load_sun
from preprocessing import PREPROCESSING_VARIANTS

DOCS = ROOT / "docs"
RESULTS = DOCS / "results"
CLASSES_3 = ["CD", "UC", "nonIBD"]
CLASSES_2 = ["IBD", "nonIBD"]


def get_git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return None


def get_package_versions() -> dict:
    packages = ["scikit-learn", "numpy", "pandas", "scipy", "skbio", "deicode"]
    versions = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pass
    return versions


def build_pipeline(preprocessing_steps: list, clf) -> Pipeline:
    # avoid leaking train statistics into later folds from stateful QuantileTransformer and StandardScaler
    cloned_steps = [(name, clone(step)) for name, step in preprocessing_steps]
    return Pipeline(cloned_steps + [("clf", clone(clf))])



def extract_feature_importance(clf_step, feature_names: list[str], class_names: list[str]) -> dict | None:
    """Extract feature importances or coefficients from the fitted classifier step.
    Returns None for classifiers that don't expose weights (MLP, SVM-RBF, TabPFN).
    Returns None when feature count doesn't match (e.g. ILR reduces dimensionality).
    """
    estimator = clf_step.best_estimator_ if isinstance(clf_step, GridSearchCV) else clf_step

    if hasattr(estimator, "feature_importances_"):
        fi = estimator.feature_importances_
        if len(fi) != len(feature_names):
            return None
        return {
            "type": "feature_importances",
            "scores": dict(zip(feature_names, [round(float(v), 6) for v in fi])),
        }

    if hasattr(estimator, "coef_"):
        coef = estimator.coef_
        if coef.ndim == 1:
            coef = coef[np.newaxis, :]
        if coef.shape[1] != len(feature_names):
            return None
        # For multiclass SVC (OvO), coef_ has n_pairs rows, not n_classes.
        # Label rows by pair (e.g. "CD_vs_UC") to avoid mislabelling.
        n_classes = len(class_names)
        if coef.shape[0] == n_classes:
            row_labels = class_names
        else:
            from itertools import combinations
            row_labels = [f"{a}_vs_{b}" for a, b in combinations(class_names, 2)]
            if coef.shape[0] != len(row_labels):
                row_labels = [f"row_{i}" for i in range(coef.shape[0])]
        return {
            "type": "coef",
            "row_labels": row_labels,
            "coef": {
                label: dict(zip(feature_names, [round(float(v), 6) for v in coef[i]]))
                for i, label in enumerate(row_labels)
            },
        }

    return None


def evaluate_dataset(
    name: str,
    tax: pd.DataFrame,
    labels: pd.Series,
    groups: pd.Series,
    clf_name: str,
    clf,
    selected_preprocessing: list[str],
    binary: bool = False,
    checkpoint_path: Path | None = None,
    checkpoint_columns: list[str] | None = None,
    completed: set | None = None,
    verbose: bool = False,
    audit_path: Path | None = None,
    importance_path: Path | None = None,
) -> tuple[list[dict], list[dict], list[dict], list[str]]:
    X = tax.values
    feature_names = list(tax.columns)
    y_raw = labels.values
    g = groups.values

    if binary:
        classes = CLASSES_2
        y = np.array(["IBD" if c in ("CD", "UC") else "nonIBD" for c in y_raw])
    else:
        classes = CLASSES_3
        y = y_raw

    label_encoder = {c: i for i, c in enumerate(classes)}
    y_enc = np.array([label_encoder[c] for c in y])
    n_classes = len(classes)

    rows = []
    audit_entries = []
    importance_rows = []
    global_warnings = []

    variants = {k: v for k, v in PREPROCESSING_VARIANTS.items() if k in selected_preprocessing}
    total = len(variants) * N_FOLDS * N_REPEATS
    with tqdm(total=total, desc=f"  {name}/{clf_name}", leave=True, unit="fold") as pbar:
        for preprocessing_name, steps in variants.items():
            for repeat in range(N_REPEATS):
                outer_cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE + repeat)
                for fold, (train_idx, test_idx) in enumerate(outer_cv.split(X, y_enc, groups=g)):
                    if completed and (name, clf_name, preprocessing_name, repeat, fold) in completed:
                        pbar.update(1)
                        continue

                    pipe = build_pipeline(steps, clf)
                    X_train, X_test = X[train_idx], X[test_idx]
                    y_train, y_test = y_enc[train_idx], y_enc[test_idx]
                    g_train = g[train_idx]

                    # per-fold warning capture + memory tracking
                    if not tracemalloc.is_tracing():
                        tracemalloc.start()
                    with warnings.catch_warnings(record=True) as fold_w:
                        warnings.simplefilter("always")

                        # preprocessing timing
                        preprocessor = pipe[:-1]
                        clf_step = pipe.named_steps["clf"]
                        t0 = perf_counter()
                        if preprocessor.steps:
                            preprocessor.fit(X_train, y_train)
                            X_train_t = preprocessor.transform(X_train)
                            X_test_t  = preprocessor.transform(X_test)
                        else:
                            X_train_t, X_test_t = X_train, X_test
                        preprocess_duration = round(perf_counter() - t0, 3)

                        # classifier timing
                        t1 = perf_counter()
                        if isinstance(clf_step, GridSearchCV):
                            clf_step.fit(X_train_t, y_train, groups=g_train)
                        else:
                            clf_step.fit(X_train_t, y_train)
                        clf_duration = round(perf_counter() - t1, 3)

                        _, peak_bytes = tracemalloc.get_traced_memory()
                    tracemalloc.stop()
                    peak_mb = round(peak_bytes / 1024 / 1024, 2)

                    fold_warnings = [
                        f"{w.category.__name__}: {str(w.message)}"
                        for w in fold_w
                        if w.category.__name__ not in ("UserWarning",) or "sklearn.utils.parallel" not in str(w.message)
                    ]

                    y_pred = clf_step.predict(X_test_t)
                    auroc = None
                    if binary:
                        try:
                            y_prob = clf_step.predict_proba(X_test_t)
                            ibd_idx = label_encoder["IBD"]
                            auroc = round(roc_auc_score(y_test, y_prob[:, ibd_idx]), 4)
                        except (AttributeError, NotImplementedError):
                            pass

                    if preprocessor.steps:
                        last_step = preprocessor.steps[-1][1]
                        n_features = getattr(last_step, "n_features_out_", None) or X_train_t.shape[1]
                    else:
                        n_features = X_train.shape[1]

                    # ALR reference taxon
                    alr_ref_taxon = None
                    for _, step in preprocessor.steps:
                        if hasattr(step, "ref_idx_"):
                            alr_ref_taxon = feature_names[step.ref_idx_]

                    # GPU usage (TabPFN reports device)
                    device_used = None
                    estimator = clf_step.best_estimator_ if isinstance(clf_step, GridSearchCV) else clf_step
                    if hasattr(estimator, "device_"):
                        device_used = str(estimator.device_)
                    elif hasattr(estimator, "device"):
                        try:
                            device_used = str(estimator.device)
                        except Exception:
                            pass

                    inner_cv_results = None
                    best_params = {}
                    best_inner_cv_score = None
                    if isinstance(clf_step, GridSearchCV):
                        gs = clf_step
                        best_params = gs.best_params_
                        best_inner_cv_score = round(float(gs.best_score_), 6)
                        pbar.set_postfix(**best_params)
                        cv_df = pd.DataFrame(gs.cv_results_)
                        inner_cv_results = [
                            {
                                "params": r["params"],
                                "mean_test_score": round(r["mean_test_score"], 6),
                                "std_test_score": round(r["std_test_score"], 6),
                                "rank": int(r["rank_test_score"]),
                            }
                            for _, r in cv_df[["params", "mean_test_score", "std_test_score", "rank_test_score"]].iterrows()
                        ]
                        if verbose:
                            tqdm.write(f"\n  [{name}/{clf_name}/repeat {repeat}/fold {fold}] inner CV results:")
                            for r in inner_cv_results:
                                tqdm.write(f"    {r['params']}  mean_f1={r['mean_test_score']:.4f} +/- {r['std_test_score']:.4f}  rank={r['rank']}")
                    pbar.update(1)

                    label_indices = list(range(n_classes))
                    per_class_f1 = f1_score(y_test, y_pred, labels=label_indices, average=None, zero_division=0)
                    cm = confusion_matrix(y_test, y_pred, labels=label_indices)
                    macro_f1 = round(f1_score(y_test, y_pred, average="macro", zero_division=0), 4)

                    row = {
                        "dataset": name,
                        "classifier": clf_name,
                        "preprocessing": preprocessing_name,
                        "repeat": repeat,
                        "fold": fold,
                        "macro_f1": macro_f1,
                    }
                    for i, cls in enumerate(classes):
                        row[f"f1_{cls}"] = round(per_class_f1[i], 4)
                    if auroc is not None:
                        row["auroc"] = auroc
                    for k, v in best_params.items():
                        row[f"best_{k}"] = v
                    rows.append(row)

                    if checkpoint_path is not None and checkpoint_columns is not None:
                        pd.DataFrame([row], columns=checkpoint_columns).to_csv(checkpoint_path, mode="a", header=not checkpoint_path.exists(), index=False)

                    fi = extract_feature_importance(clf_step, feature_names, classes)
                    if fi is not None:
                        fi_entry = {
                            "dataset": name,
                            "classifier": clf_name,
                            "preprocessing": preprocessing_name,
                            "repeat": repeat,
                            "fold": fold,
                            **fi,
                        }
                        importance_rows.append(fi_entry)
                        if importance_path is not None:
                            with open(importance_path, "a", encoding="utf-8") as ipf:
                                ipf.write(json.dumps(fi_entry) + "\n")

                    audit_entry = {
                        "dataset": name,
                        "classifier": clf_name,
                        "preprocessing": preprocessing_name,
                        "repeat": repeat,
                        "fold": fold,
                        "random_seed": RANDOM_STATE + repeat,
                        "timing": {
                            "preprocess_s": preprocess_duration,
                            "clf_fit_s": clf_duration,
                            "total_s": round(preprocess_duration + clf_duration, 3),
                        },
                        "peak_memory_mb": peak_mb,
                        "device": device_used,
                        "n_features": int(n_features),
                        "alr_ref_taxon": alr_ref_taxon,
                        "split": {
                            "n_train": int(len(train_idx)),
                            "n_test": int(len(test_idx)),
                            "train_class_counts": {classes[i]: int((y_enc[train_idx] == i).sum()) for i in range(n_classes)},
                            "test_class_counts": {classes[i]: int((y_enc[test_idx] == i).sum()) for i in range(n_classes)},
                            "train_sample_ids": list(tax.index[train_idx]),
                            "test_sample_ids": list(tax.index[test_idx]),
                        },
                        "best_params": best_params,
                        "best_inner_cv_score": best_inner_cv_score,
                        "inner_cv_results": inner_cv_results,
                        "convergence_warnings": fold_warnings,
                        "metrics": {"macro_f1": macro_f1, **{f"f1_{classes[i]}": round(per_class_f1[i], 4) for i in range(n_classes)}, **({"auroc": auroc} if auroc is not None else {})},
                        "confusion_matrix": {
                            "labels": classes,
                            "matrix": cm.tolist(),
                        },
                    }
                    audit_entries.append(audit_entry)
                    if audit_path is not None:
                        with open(audit_path, "a", encoding="utf-8") as af:
                            af.write(json.dumps(audit_entry) + "\n")

    return rows, audit_entries, importance_rows, global_warnings


def build_manifest(dataset_names: list[str], clf_names: list[str], preprocessing: list[str]) -> set:
    return {
        (dataset, clf, prep, repeat, fold)
        for dataset in dataset_names
        for clf in clf_names
        for prep in preprocessing
        for repeat in range(N_REPEATS)
        for fold in range(N_FOLDS)
    }


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    metrics = [c for c in df.columns if c in ("macro_f1", "auroc") or c.startswith("f1_")]
    agg = (
        df.groupby(["dataset", "classifier", "preprocessing"], sort=False)[metrics]
        .agg(["mean", "std"])
    )
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    return agg.round(4).reset_index()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--verbose", action="store_true", help="Print inner CV results and aggregated table to console")
    args = parser.parse_args()
    verbose = args.verbose

    datasets = [
        ("HMP2", load_hmp2),
        ("Franzosa_IBD_2019", load_franzosa),
        ("Sun_et_al", load_sun),
    ]

    RESULTS.mkdir(parents=True, exist_ok=True)

    # ask about resuming first — if resuming, skip all selection prompts
    existing_checkpoints = sorted(
        f for f in list(RESULTS.glob("checkpoint_*.csv")) + list(RESULTS.glob("*/checkpoint_*.csv"))
        if ".manifest." not in f.name
    )
    completed: set = set()
    binary = False

    if existing_checkpoints:
        resume = questionary.select(
            "Resume from a previous run or start fresh?",
            choices=["Start fresh"] + [str(f.relative_to(RESULTS)) for f in existing_checkpoints],
        ).ask()
    else:
        resume = "Start fresh"

    if resume and resume != "Start fresh":
        checkpoint_path = RESULTS / resume
        ts = checkpoint_path.stem.replace("checkpoint_", "")
        run_dir = checkpoint_path.parent
        manifest_path = checkpoint_path.with_suffix(".manifest.csv")
        if not manifest_path.exists():
            print(f"  Manifest not found for {resume}, cannot resume.")
            return
        manifest_df = pd.read_csv(manifest_path)
        manifest = set(map(tuple, manifest_df.values.tolist()))
        selected_dataset_names = manifest_df["dataset"].unique().tolist()
        selected_clf_names = manifest_df["classifier"].unique().tolist()
        selected_preprocessing = manifest_df["preprocessing"].unique().tolist()

        ckpt_df = pd.read_csv(checkpoint_path, on_bad_lines="skip")
        completed = set(
            zip(ckpt_df["dataset"], ckpt_df["classifier"], ckpt_df["preprocessing"], ckpt_df["repeat"].astype(int), ckpt_df["fold"].astype(int))
        )
        # detect binary mode from checkpoint columns
        binary = "f1_IBD" in ckpt_df.columns
        remaining = len(manifest - completed)
        print(f"  Resuming {resume}: {len(completed)}/{len(manifest)} folds done, {remaining} remaining.")
        if verbose:
            print(f"  Datasets: {selected_dataset_names}")
            print(f"  Classifiers: {selected_clf_names}")
            print(f"  Preprocessing: {selected_preprocessing}")
            print(f"  Mode: {'binary' if binary else '3-class'}")
    else:
        selected_dataset_names = questionary.checkbox(
            "Select datasets:",
            choices=[questionary.Choice(name, checked=True) for name, _ in datasets],
        ).ask()

        selected_clf_names = questionary.checkbox(
            "Select classifiers:",
            choices=[questionary.Choice(name, checked=True) for name, _ in CLASSIFIERS],
        ).ask()

        selected_preprocessing = questionary.checkbox(
            "Select preprocessing variants:",
            choices=[questionary.Choice(k, checked=True) for k in PREPROCESSING_VARIANTS],
        ).ask()

        classification_mode = questionary.select(
            "Classification mode:",
            choices=["3-class (CD / UC / nonIBD)", "binary (IBD vs nonIBD)"],
        ).ask()

        if not selected_dataset_names or not selected_clf_names or not selected_preprocessing or not classification_mode:
            print("Nothing selected, exiting.")
            return

        binary = classification_mode.startswith("binary")
        ts = datetime.now().strftime("%d%m%Y_%H%M")
        run_dir = RESULTS / ts
        run_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = run_dir / f"checkpoint_{ts}.csv"
        manifest = build_manifest(selected_dataset_names, selected_clf_names, selected_preprocessing)
        manifest_path = checkpoint_path.with_suffix(".manifest.csv")
        pd.DataFrame(list(manifest), columns=["dataset", "classifier", "preprocessing", "repeat", "fold"]).to_csv(manifest_path, index=False)
        if verbose:
            print(f"  Manifest written: {len(manifest)} total folds to run.")

    selected_datasets = [(n, l) for n, l in datasets if n in selected_dataset_names]
    selected_classifiers = [(n, c) for n, c in CLASSIFIERS if n in selected_clf_names]

    # build a fixed column schema so all checkpoint rows have identical columns
    classes = CLASSES_2 if binary else CLASSES_3
    all_best_params = []
    for _, clf in selected_classifiers:
        inner = clf.estimator if isinstance(clf, GridSearchCV) else None
        if inner is not None:
            all_best_params.extend([f"best_{p}" for p in clf.param_grid.keys()])
    checkpoint_columns = (
        ["dataset", "classifier", "preprocessing", "repeat", "fold", "macro_f1"]
        + [f"f1_{c}" for c in classes]
        + (["auroc"] if binary else [])
        + sorted(set(all_best_params))
    )

    all_rows = []
    all_audit = []
    all_importance = []
    all_global_warnings = []
    audit_jsonl_path = run_dir / f"audit_{ts}.jsonl"
    importance_jsonl_path = run_dir / f"feature_importance_{ts}.jsonl"
    run_start = perf_counter()
    for dataset_name, loader in tqdm(selected_datasets, desc="Datasets", unit="dataset"):
        try:
            tax, labels, groups = loader()
        except FileNotFoundError as e:
            print(f"\nSkipping {dataset_name}: {e}")
            continue
        for clf_name, clf in selected_classifiers:
            rows, audit_entries, importance_rows, global_warnings = evaluate_dataset(
                dataset_name, tax, labels, groups, clf_name, clf, selected_preprocessing,
                binary=binary, checkpoint_path=checkpoint_path, checkpoint_columns=checkpoint_columns,
                completed=completed, verbose=verbose, audit_path=audit_jsonl_path, importance_path=importance_jsonl_path,
            )
            all_rows.extend(rows)
            all_audit.extend(audit_entries)
            all_importance.extend(importance_rows)
            all_global_warnings.extend(global_warnings)

    # merge newly computed rows with any resumed rows from checkpoint
    if checkpoint_path.exists():
        per_fold_df = pd.read_csv(checkpoint_path, on_bad_lines="skip")
    elif all_rows:
        per_fold_df = pd.DataFrame(all_rows)
    else:
        print("\nNo datasets available. Nothing to evaluate.")
        return

    now_completed = set(
        zip(per_fold_df["dataset"], per_fold_df["classifier"], per_fold_df["preprocessing"], per_fold_df["repeat"].astype(int), per_fold_df["fold"].astype(int))
    )
    remaining = manifest - now_completed
    if remaining:
        print(f"\nRun incomplete: {len(now_completed)}/{len(manifest)} folds done, {len(remaining)} remaining.")
    else:
        print(f"\nRun complete: all {len(manifest)} folds done.")

    agg_df = aggregate(per_fold_df)

    if verbose:
        print("\n" + "=" * 70)
        print(agg_df.to_string(index=False))
        print("=" * 70)

        best_cols = [c for c in per_fold_df.columns if c.startswith("best_")]
        if best_cols:
            for col in best_cols:
                summary = (
                    per_fold_df.dropna(subset=[col])
                    .groupby(["dataset", "classifier", "preprocessing"])[col]
                    .agg(list)
                    .reset_index()
                )
                print(f"\nBest {col.removeprefix('best_')} per fold:")
                for _, row in summary.iterrows():
                    print(f"  {row['dataset']} / {row['classifier']} / {row['preprocessing']}: {row[col]}")

    if not questionary.confirm("Save results?", default=True).ask():
        print("Results not saved.")
        return

    run_dir.mkdir(parents=True, exist_ok=True)

    per_fold_path = run_dir / f"results_per_fold_{ts}.csv"
    per_fold_df.to_csv(per_fold_path, index=False)
    print(f"Saved per-fold results to {per_fold_path.relative_to(ROOT)}")

    agg_path = run_dir / f"results_aggregated_{ts}.csv"
    agg_df.to_csv(agg_path, index=False)
    print(f"Saved aggregated results to {agg_path.relative_to(ROOT)}")

    if importance_jsonl_path.exists():
        all_importance_complete = [json.loads(l) for l in importance_jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        all_importance_complete = all_importance
    if all_importance_complete:
        importance_path = run_dir / f"feature_importance_{ts}.json"
        with open(importance_path, "w") as f:
            json.dump(all_importance_complete, f, indent=2)
        print(f"Saved feature importances to {importance_path.relative_to(ROOT)}")

    runtime_s = round(perf_counter() - run_start, 3)

    warning_counts = Counter(all_global_warnings)

    audit_log = {
        "timestamp": datetime.now().isoformat(),
        "runtime_s": runtime_s,
        "environment": {
            "python_version": sys.version,
            "git_commit": get_git_commit(),
            "packages": get_package_versions(),
        },
        "config": {
            "n_folds": N_FOLDS,
            "n_repeats": N_REPEATS,
            "random_state": RANDOM_STATE,
            "inner_cv_folds": INNER_CV_FOLDS,
            "classification_mode": "binary" if binary else "3-class",
            "classifiers": {
                name: str(clf) for name, clf in selected_classifiers
            },
            "preprocessing_variants": list(selected_preprocessing),
            "datasets": list(selected_dataset_names),
        },
        "warnings": [{"message": msg, "count": count} for msg, count in warning_counts.most_common()],
        "folds": all_audit,
    }
    audit_path = run_dir / f"audit_{ts}.json"
    with open(audit_path, "w") as f:
        json.dump(audit_log, f, indent=2)
    print(f"Saved audit log to {audit_path.relative_to(ROOT)}")
    print(f"Incremental audit (JSONL) at {audit_jsonl_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

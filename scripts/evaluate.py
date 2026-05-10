import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
import questionary
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.metrics import f1_score, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler, QuantileTransformer

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from dataset_statistics import load_hmp2, load_franzosa, load_sun
from preprocessing import tss, tss_log, clr_transform, ilr_transform, arcsine_sqrt, rclr, rank_transform, ALRTransformer

DOCS = ROOT / "docs"
RESULTS = DOCS / "results"
CLASSES_3 = ["CD", "UC", "nonIBD"]
CLASSES_2 = ["IBD", "nonIBD"]
N_FOLDS = 5
RANDOM_STATE = 42

_inner_cv = StratifiedGroupKFold(n_splits=5)

CLASSIFIERS = [
    ("dummy", DummyClassifier(strategy="most_frequent", random_state=RANDOM_STATE)),
    (
        "random_forest",
        GridSearchCV(
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            param_grid={"n_estimators": [100, 300, 500]},
            cv=_inner_cv,
            scoring="f1_macro",
            n_jobs=-1,
            refit=True,
        ),
    ),
    (
        "elastic_net",
        GridSearchCV(
            LogisticRegression(
                solver="saga", l1_ratio=0.5,
                max_iter=10000, random_state=RANDOM_STATE,
            ),
            param_grid={"C": [1, 10, 100]},
            cv=_inner_cv,
            scoring="f1_macro",
            n_jobs=-1,
            refit=True,
        ),
    ),
]


def build_pipeline(preprocessing_steps: list, clf) -> Pipeline:
    # avoid leaking train statistics into later folds from stateful QuantileTransformer and StandardScaler
    cloned_steps = [(name, clone(step)) for name, step in preprocessing_steps]
    return Pipeline(cloned_steps + [("clf", clone(clf))])


PREPROCESSING_VARIANTS: dict[str, list] = {
    "raw": [],
    "tss": [("tss", FunctionTransformer(tss))],
    "tss_log": [("tss_log", FunctionTransformer(tss_log))],
    "clr": [("clr", FunctionTransformer(clr_transform))],
    "ilr": [("ilr", FunctionTransformer(ilr_transform))],
    "alr": [("alr", ALRTransformer())],
    "arcsine_sqrt": [("arcsine_sqrt", FunctionTransformer(arcsine_sqrt))],
    "zscore": [("zscore", StandardScaler())],
    "rclr": [("rclr", FunctionTransformer(rclr))],
    "rank": [("rank", FunctionTransformer(rank_transform))],
    "quantile": [("quantile", QuantileTransformer(output_distribution="uniform", random_state=RANDOM_STATE))],
    "rclr_quantile": [("rclr", FunctionTransformer(rclr)), ("quantile", QuantileTransformer(output_distribution="uniform", random_state=RANDOM_STATE))],
    "rclr_zscore": [("rclr", FunctionTransformer(rclr)), ("zscore", StandardScaler())],
    "tss_log_zscore": [("tss_log", FunctionTransformer(tss_log)), ("zscore", StandardScaler())],
}


def evaluate_dataset(
    name: str,
    tax: pd.DataFrame,
    labels: pd.Series,
    groups: pd.Series,
    clf_name: str,
    clf,
    selected_preprocessing: list[str],
    binary: bool = False,
) -> tuple[list[dict], list[dict]]:
    X = tax.values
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

    outer_cv = StratifiedGroupKFold(n_splits=N_FOLDS)
    rows = []
    audit_entries = []

    variants = {k: v for k, v in PREPROCESSING_VARIANTS.items() if k in selected_preprocessing}
    total = len(variants) * N_FOLDS
    with tqdm(total=total, desc=f"  {name}/{clf_name}", leave=True, unit="fold") as pbar:
        for preprocessing_name, steps in variants.items():
            for fold, (train_idx, test_idx) in enumerate(outer_cv.split(X, y_enc, groups=g)):
                pipe = build_pipeline(steps, clf)
                X_train, X_test = X[train_idx], X[test_idx]
                y_train, y_test = y_enc[train_idx], y_enc[test_idx]
                g_train = g[train_idx]

                fit_params = {}
                if clf_name in ("elastic_net", "random_forest"):
                    fit_params["clf__groups"] = g_train

                pipe.fit(X_train, y_train, **fit_params)
                y_pred = pipe.predict(X_test)

                inner_cv_results = None
                best_params = {}
                if clf_name in ("elastic_net", "random_forest"):
                    gs = pipe.named_steps["clf"]
                    best_params = gs.best_params_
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
                    tqdm.write(f"\n  [{name}/{clf_name}/fold {fold}] inner CV results:")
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
                    "fold": fold,
                    "macro_f1": macro_f1,
                }
                for i, cls in enumerate(classes):
                    row[f"f1_{cls}"] = round(per_class_f1[i], 4)
                for k, v in best_params.items():
                    row[f"best_{k}"] = v
                rows.append(row)

                audit_entries.append({
                    "dataset": name,
                    "classifier": clf_name,
                    "preprocessing": preprocessing_name,
                    "fold": fold,
                    "split": {
                        "n_train": int(len(train_idx)),
                        "n_test": int(len(test_idx)),
                        "train_class_counts": {classes[i]: int((y_enc[train_idx] == i).sum()) for i in range(n_classes)},
                        "test_class_counts": {classes[i]: int((y_enc[test_idx] == i).sum()) for i in range(n_classes)},
                    },
                    "best_params": best_params,
                    "inner_cv_results": inner_cv_results,
                    "metrics": {"macro_f1": macro_f1, **{f"f1_{classes[i]}": round(per_class_f1[i], 4) for i in range(n_classes)}},
                    "confusion_matrix": {
                        "labels": classes,
                        "matrix": cm.tolist(),
                    },
                })

    return rows, audit_entries


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    metrics = [c for c in df.columns if c == "macro_f1" or c.startswith("f1_")]
    agg = (
        df.groupby(["dataset", "classifier", "preprocessing"], sort=False)[metrics]
        .agg(["mean", "std"])
    )
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    return agg.round(4).reset_index()


def main():
    datasets = [
        ("HMP2", load_hmp2),
        ("Franzosa_IBD_2019", load_franzosa),
        ("Sun_et_al", load_sun),
    ]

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

    selected_datasets = [(n, l) for n, l in datasets if n in selected_dataset_names]
    selected_classifiers = [(n, c) for n, c in CLASSIFIERS if n in selected_clf_names]

    all_rows = []
    all_audit = []
    for dataset_name, loader in tqdm(selected_datasets, desc="Datasets", unit="dataset"):
        try:
            tax, labels, groups = loader()
        except FileNotFoundError as e:
            print(f"\nSkipping {dataset_name}: {e}")
            continue
        for clf_name, clf in selected_classifiers:
            rows, audit_entries = evaluate_dataset(dataset_name, tax, labels, groups, clf_name, clf, selected_preprocessing, binary=binary)
            all_rows.extend(rows)
            all_audit.extend(audit_entries)

    if not all_rows:
        print("\nNo datasets available. Nothing to evaluate.")
        return

    per_fold_df = pd.DataFrame(all_rows)
    agg_df = aggregate(per_fold_df)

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

    RESULTS.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%d%m%Y_%H%M")

    per_fold_path = RESULTS / f"results_per_fold_{ts}.csv"
    per_fold_df.to_csv(per_fold_path, index=False)
    print(f"Saved per-fold results to {per_fold_path.relative_to(ROOT)}")

    agg_path = RESULTS / f"results_aggregated_{ts}.csv"
    agg_df.to_csv(agg_path, index=False)
    print(f"Saved aggregated results to {agg_path.relative_to(ROOT)}")

    audit_log = {
        "timestamp": datetime.now().isoformat(),
        "config": {
            "n_folds": N_FOLDS,
            "random_state": RANDOM_STATE,
            "inner_cv_folds": _inner_cv.n_splits,
            "classification_mode": "binary" if binary else "3-class",
            "classifiers": {
                name: str(clf) for name, clf in selected_classifiers
            },
            "preprocessing_variants": list(selected_preprocessing),
            "datasets": list(selected_dataset_names),
        },
        "folds": all_audit,
    }
    audit_path = RESULTS / f"audit_{ts}.json"
    with open(audit_path, "w") as f:
        json.dump(audit_log, f, indent=2)
    print(f"Saved audit log to {audit_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

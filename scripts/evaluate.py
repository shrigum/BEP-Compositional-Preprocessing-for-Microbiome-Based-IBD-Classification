import sys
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
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from dataset_statistics import load_hmp2, load_franzosa, load_sun
from preprocessing import tss

DOCS = ROOT / "docs"
RESULTS = DOCS / "results"
CLASSES = ["CD", "UC", "nonIBD"]
N_FOLDS = 5
RANDOM_STATE = 42

# inner 5-fold CV tunes C for elastic net
_inner_cv = StratifiedGroupKFold(n_splits=5)

CLASSIFIERS = [
    ("dummy", DummyClassifier(strategy="most_frequent", random_state=RANDOM_STATE)),
    ("random_forest", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)),
    (
        "elastic_net",
        GridSearchCV(
            LogisticRegression(
                solver="saga", l1_ratio=0.5,
                max_iter=10000, random_state=RANDOM_STATE,
            ),
            param_grid={"C": [0.01, 0.1, 1, 10, 100]},
            cv=_inner_cv,
            scoring="f1_macro",
            n_jobs=-1,
            refit=True,
        ),
    ),
]


def build_pipeline(preprocessing_steps: list, clf) -> Pipeline:
    return Pipeline(preprocessing_steps + [("clf", clone(clf))])


PREPROCESSING_VARIANTS: dict[str, list] = {
    "raw": [],
    "tss": [("tss", FunctionTransformer(tss))],
}


def evaluate_dataset(
    name: str,
    tax: pd.DataFrame,
    labels: pd.Series,
    groups: pd.Series,
    clf_name: str,
    clf,
    selected_preprocessing: list[str],
) -> list[dict]:
    X = tax.values
    y = labels.values
    g = groups.values
    label_encoder = {c: i for i, c in enumerate(CLASSES)}
    y_enc = np.array([label_encoder[c] for c in y])

    outer_cv = StratifiedGroupKFold(n_splits=N_FOLDS)
    rows = []

    variants = {k: v for k, v in PREPROCESSING_VARIANTS.items() if k in selected_preprocessing}
    total = len(variants) * N_FOLDS
    with tqdm(total=total, desc=f"  {name}/{clf_name}", leave=True, unit="fold") as pbar:
        for preprocessing_name, steps in variants.items():
            for fold, (train_idx, test_idx) in enumerate(outer_cv.split(X, y_enc, groups=g)):
                pipe = build_pipeline(steps, clf)
                X_train, X_test = X[train_idx], X[test_idx]
                y_train, y_test = y_enc[train_idx], y_enc[test_idx]
                g_train = g[train_idx]

                # pass groups to inner CV so GridSearchCV respects subject boundaries
                fit_params = {}
                if clf_name == "elastic_net":
                    fit_params["clf__groups"] = g_train

                pipe.fit(X_train, y_train, **fit_params)
                y_pred = pipe.predict(X_test)

                if clf_name == "elastic_net":
                    best_C = pipe.named_steps["clf"].best_params_["C"]
                    pbar.set_postfix(best_C=best_C)
                pbar.update(1)

                per_class_f1 = f1_score(y_test, y_pred, labels=[0, 1, 2], average=None, zero_division=0)

                row = {
                    "dataset": name,
                    "classifier": clf_name,
                    "preprocessing": preprocessing_name,
                    "fold": fold,
                    "macro_f1": round(f1_score(y_test, y_pred, average="macro", zero_division=0), 4),
                    "f1_CD": round(per_class_f1[0], 4),
                    "f1_UC": round(per_class_f1[1], 4),
                    "f1_nonIBD": round(per_class_f1[2], 4),
                }
                if clf_name == "elastic_net":
                    row["best_C"] = best_C
                rows.append(row)

    return rows


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    metrics = ["macro_f1", "f1_CD", "f1_UC", "f1_nonIBD"]
    agg = (
        df.groupby(["dataset", "classifier", "preprocessing"])[metrics]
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

    if not selected_dataset_names or not selected_clf_names or not selected_preprocessing:
        print("Nothing selected, exiting.")
        return

    selected_datasets = [(n, l) for n, l in datasets if n in selected_dataset_names]
    selected_classifiers = [(n, c) for n, c in CLASSIFIERS if n in selected_clf_names]

    all_rows = []
    for dataset_name, loader in tqdm(selected_datasets, desc="Datasets", unit="dataset"):
        try:
            tax, labels, groups = loader()
        except FileNotFoundError as e:
            print(f"\nSkipping {dataset_name}: {e}")
            continue
        for clf_name, clf in selected_classifiers:
            rows = evaluate_dataset(dataset_name, tax, labels, groups, clf_name, clf, selected_preprocessing)
            all_rows.extend(rows)

    if not all_rows:
        print("\nNo datasets available. Nothing to evaluate.")
        return

    per_fold_df = pd.DataFrame(all_rows)
    agg_df = aggregate(per_fold_df)

    print("\n" + "=" * 70)
    print(agg_df.to_string(index=False))
    print("=" * 70)

    if "best_C" in per_fold_df.columns:
        c_summary = (
            per_fold_df.dropna(subset=["best_C"])
            .groupby(["dataset", "preprocessing"])["best_C"]
            .agg(list)
            .reset_index()
        )
        print("\nElastic net best C per fold:")
        for _, row in c_summary.iterrows():
            print(f"  {row['dataset']} / {row['preprocessing']}: {row['best_C']}")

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


if __name__ == "__main__":
    main()

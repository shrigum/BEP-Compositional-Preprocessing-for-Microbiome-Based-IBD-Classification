import sys
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, balanced_accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from dataset_statistics import load_hmp2, load_franzosa, load_sun
from preprocessing import tss

DOCS = ROOT / "docs"
RESULTS = DOCS / "results"
CLASSES = ["CD", "UC", "nonIBD"]
N_FOLDS = 5
RANDOM_STATE = 42


def build_pipeline(preprocessing_steps: list, clf) -> Pipeline:
    return Pipeline(preprocessing_steps + [("clf", clone(clf))])


def get_preprocessing_variants(clf_name: str) -> dict[str, list]:
    tss_step = ("tss", FunctionTransformer(tss))
    scale_step = ("scaler", StandardScaler())
    variants = {
        "raw": [],
        "tss": [tss_step],
    }
    if clf_name == "elastic_net":
        variants["raw_scaled"] = [scale_step]
        variants["tss_scaled"] = [tss_step, scale_step]
    return variants


def evaluate_dataset(name: str, tax: pd.DataFrame, labels: pd.Series, clf_name: str, clf) -> list[dict]:
    X = tax.values
    y = labels.values
    label_encoder = {c: i for i, c in enumerate(CLASSES)}
    y_enc = np.array([label_encoder[c] for c in y])

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rows = []

    variants = get_preprocessing_variants(clf_name)
    total = len(variants) * N_FOLDS
    with tqdm(total=total, desc=f"  {name}/{clf_name}", leave=True, unit="fold") as pbar:
        for preprocessing_name, steps in variants.items():
            for fold, (train_idx, test_idx) in enumerate(skf.split(X, y_enc)):
                pipe = build_pipeline(steps, clf)
                X_train, X_test = X[train_idx], X[test_idx]
                y_train, y_test = y_enc[train_idx], y_enc[test_idx]

                pipe.fit(X_train, y_train)
                y_pred = pipe.predict(X_test)
                pbar.update(1)

                per_class_f1 = f1_score(y_test, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
                rows.append({
                    "dataset": name,
                    "classifier": clf_name,
                    "preprocessing": preprocessing_name,
                    "fold": fold,
                    "macro_f1": round(f1_score(y_test, y_pred, average="macro", zero_division=0), 4),
                    "balanced_accuracy": round(balanced_accuracy_score(y_test, y_pred), 4),
                    "f1_CD": round(per_class_f1[0], 4),
                    "f1_UC": round(per_class_f1[1], 4),
                    "f1_nonIBD": round(per_class_f1[2], 4),
                })

    return rows


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    metrics = ["macro_f1", "balanced_accuracy", "f1_CD", "f1_UC", "f1_nonIBD"]
    agg = (
        df.groupby(["dataset", "classifier", "preprocessing"])[metrics]
        .agg(["mean", "std"])
    )
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    return agg.round(4).reset_index()


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)

    datasets = [
        ("HMP2", load_hmp2),
        ("Franzosa_IBD_2019", load_franzosa),
        ("Sun_et_al", load_sun),
    ]

    classifiers = [
        ("dummy", DummyClassifier(strategy="most_frequent", random_state=RANDOM_STATE)),
        ("random_forest", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)),
        ("elastic_net", LogisticRegression(solver="saga", l1_ratio=0.5, max_iter=5000, random_state=RANDOM_STATE)),
    ]

    all_rows = []
    for dataset_name, loader in tqdm(datasets, desc="Datasets", unit="dataset"):
        tax, labels = loader()
        for clf_name, clf in classifiers:
            rows = evaluate_dataset(dataset_name, tax, labels, clf_name, clf)
            all_rows.extend(rows)

    per_fold_df = pd.DataFrame(all_rows)
    per_fold_df.to_csv(RESULTS / "results_per_fold.csv", index=False)
    print(f"\nSaved per-fold results to docs/results/results_per_fold.csv")

    agg_df = aggregate(per_fold_df)
    agg_df.to_csv(RESULTS / "results_aggregated.csv", index=False)
    print(f"Saved aggregated results to docs/results/results_aggregated.csv")

    print("\n" + "=" * 70)
    print(agg_df.to_string(index=False))


if __name__ == "__main__":
    main()

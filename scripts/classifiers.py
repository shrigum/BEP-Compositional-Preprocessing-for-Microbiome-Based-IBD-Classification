from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from tabpfn import TabPFNClassifier
from xgboost import XGBClassifier

from config import RANDOM_STATE, inner_cv

CLASSIFIERS = [
    ("dummy", DummyClassifier(strategy="most_frequent", random_state=RANDOM_STATE)),
    (
        "random_forest",
        GridSearchCV(
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1, class_weight="balanced"),
            param_grid={"n_estimators": [100, 300, 500]},
            cv=inner_cv,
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
                max_iter=5000, tol=1e-3,
                random_state=RANDOM_STATE, class_weight="balanced",
            ),
            param_grid={"C": [1, 10, 100]},
            cv=inner_cv,
            scoring="f1_macro",
            n_jobs=-1,
            refit=True,
        ),
    ),
    (
        "svm_linear",
        GridSearchCV(
            SVC(kernel="linear", random_state=RANDOM_STATE, class_weight="balanced", probability=True),
            param_grid={"C": [0.01, 0.1, 1, 10]},
            cv=inner_cv,
            scoring="f1_macro",
            n_jobs=-1,
            refit=True,
        ),
    ),
    (
        "svm_rbf",
        GridSearchCV(
            SVC(kernel="rbf", random_state=RANDOM_STATE, class_weight="balanced", probability=True),
            param_grid={"C": [0.1, 1, 10], "gamma": ["scale", "auto"]},
            cv=inner_cv,
            scoring="f1_macro",
            n_jobs=-1,
            refit=True,
        ),
    ),
    (
        "mlp",
        GridSearchCV(
            MLPClassifier(max_iter=5000, early_stopping=True, learning_rate="adaptive", random_state=RANDOM_STATE),
            param_grid={
                "hidden_layer_sizes": [(64,), (128,), (64, 32)],
                "alpha": [1e-4, 1e-3],
                "learning_rate_init": [1e-3, 1e-4],
            },
            cv=inner_cv,
            scoring="f1_macro",
            refit=True,
        ),
    ),
    (
        "xgboost",
        GridSearchCV(
            XGBClassifier(
                random_state=RANDOM_STATE, n_jobs=-1,
                eval_metric="mlogloss", verbosity=0, tree_method="hist",
            ),
            param_grid={"n_estimators": [100, 300], "max_depth": [3], "learning_rate": [0.05, 0.1]},
            cv=inner_cv,
            scoring="f1_macro",
            n_jobs=-1,
            refit=True,
        ),
    ),
    ("tabpfn", TabPFNClassifier(n_estimators=8)),
]

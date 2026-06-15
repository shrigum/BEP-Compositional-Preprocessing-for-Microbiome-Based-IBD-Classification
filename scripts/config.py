from sklearn.model_selection import StratifiedGroupKFold

RANDOM_STATE = 42
N_FOLDS = 5
N_REPEATS = 5
INNER_CV_FOLDS = 5

inner_cv = StratifiedGroupKFold(n_splits=INNER_CV_FOLDS)

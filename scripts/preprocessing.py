import numpy as np
from scipy.stats import rankdata
from sklearn.base import BaseEstimator, TransformerMixin
from skbio.stats.composition import clr, alr, ilr, closure, multi_replace
from deicode.preprocessing import rclr as _deicode_rclr


def tss(X: np.ndarray) -> np.ndarray:
    return closure(X)


def tss_log(X: np.ndarray) -> np.ndarray:
    return np.log1p(closure(X))


def clr_transform(X: np.ndarray) -> np.ndarray:
    return clr(multi_replace(X))


class ALRTransformer(BaseEstimator, TransformerMixin):
    """ALR with reference chosen as the highest mean abundance taxon in the training set."""

    def fit(self, X, y=None):
        self.ref_idx_ = int(np.argmax(X.mean(axis=0)))
        return self

    def transform(self, X):
        return alr(multi_replace(X), ref_idx=self.ref_idx_)


def ilr_transform(X: np.ndarray) -> np.ndarray:
    return ilr(multi_replace(X))


def arcsine_sqrt(X: np.ndarray) -> np.ndarray:
    return np.arcsin(np.sqrt(closure(X)))


def rclr(X: np.ndarray) -> np.ndarray:
    out = _deicode_rclr(X)
    out[~np.isfinite(out)] = 0.0
    return out


def rank_transform(X: np.ndarray) -> np.ndarray:
    ranked = np.apply_along_axis(lambda r: rankdata(r, method="average"), axis=1, arr=X)
    return ranked / X.shape[1]

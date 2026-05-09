import numpy as np
from scipy.linalg import helmert


def tss(X: np.ndarray) -> np.ndarray:
    """Total Sum Scaling: divide each sample by its row sum to get relative abundances in [0, 1]."""
    depths = X.sum(axis=1)
    if (depths == 0).any():
        raise ValueError("TSS: one or more samples have zero total abundance")
    return X / depths[:, np.newaxis]


def clr(X: np.ndarray) -> np.ndarray:
    """Centered log-ratio transform with multiplicative zero replacement.

    Zeros are replaced by a per-dataset pseudocount (0.5 / n_features) before
    log-transformation, which is the standard multiplicative replacement strategy
    (Martín-Fernández et al. 2003).  The pseudocount is scale-invariant: it equals
    half the smallest representable non-zero value in a compositional vector of
    length n_features, so it works correctly whether X is on the 0-1 or 0-100 scale.

    Steps per sample:
        1. replace zeros with delta = 0.5 / n_features
        2. clr(x) = log(x) - mean(log(x))   [i.e. log(x / geometric_mean(x))]

    Output is zero-sum per row (sum of CLR values = 0) and is no longer
    compositional, making it suitable for Euclidean-distance-based methods (PCA,
    linear models, etc.).
    """
    n_features = X.shape[1]
    delta = 0.5 / n_features
    X_imp = np.where(X == 0, delta, X).astype(float)
    log_X = np.log(X_imp)
    return log_X - log_X.mean(axis=1, keepdims=True)


def tss_log(X: np.ndarray) -> np.ndarray:
    """TSS followed by log(x + 1) transform.

    TSS first removes sequencing depth differences, then log1p compresses
    the skewed relative abundance distribution and reduces the influence of
    highly abundant taxa.
    """
    return np.log1p(tss(X))


def arcsine_sqrt(X: np.ndarray) -> np.ndarray:
    """Arcsine square root transform, applied after TSS.

    The arcsine sqrt is the variance-stabilizing transform for proportions
    (binomial distribution). Expects input in [0, 1] so TSS is applied first
    if the data does not already sum to 1.
    """
    X_prop = tss(X)
    return np.arcsin(np.sqrt(X_prop))


def alr(X: np.ndarray, reference: int = -1) -> np.ndarray:
    """Additive log-ratio transform with multiplicative zero replacement.

    Computes log(x_i / x_ref) for all features i != ref. The result has
    D-1 features and is not isometric (distances are reference-dependent),
    but is simpler to interpret than ILR.

    reference: index of the reference feature (default: last feature).
    """
    n_features = X.shape[1]
    delta = 0.5 / n_features
    X_imp = np.where(X == 0, delta, X).astype(float)
    log_X = np.log(X_imp)
    ref_col = log_X[:, reference:reference + 1] if reference != -1 else log_X[:, -1:]
    cols = list(range(n_features))
    ref_idx = reference % n_features
    cols.pop(ref_idx)
    return log_X[:, cols] - ref_col



def ilr(X: np.ndarray) -> np.ndarray:
    """Isometric log-ratio transform with multiplicative zero replacement.

    Uses the Helmert contrast matrix as the orthonormal basis, which is the
    standard default (Egozcue et al. 2003). Produces D-1 orthonormal coordinates
    in Euclidean space, making it strictly more suitable than CLR for linear models
    (CLR output is rank-deficient due to the zero-sum constraint).

    Steps per sample:
        1. replace zeros with delta = 0.5 / n_features (same as CLR)
        2. compute CLR coordinates
        3. project onto the D-1 dimensional Helmert orthonormal basis
    """
    X_clr = clr(X)
    D = X.shape[1]
    # helmert(D) returns a D x D matrix; drop the first row (intercept),
    # normalize remaining D-1 rows to unit length to get the ILR basis
    H = helmert(D, full=True)[1:]
    H = H / np.linalg.norm(H, axis=1, keepdims=True)
    return X_clr @ H.T

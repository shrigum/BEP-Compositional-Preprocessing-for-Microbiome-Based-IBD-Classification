import numpy as np


def tss(X: np.ndarray) -> np.ndarray:
    """Total Sum Scaling: divide each sample by its row sum to get relative abundances in [0, 1]."""
    depths = X.sum(axis=1)
    if (depths == 0).any():
        raise ValueError("TSS: one or more samples have zero total abundance")
    return X / depths[:, np.newaxis]

import numpy as np
import pytest
import sys
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from preprocessing import tss_log, rclr, ALRTransformer


@pytest.fixture
def positive_data():
    rng = np.random.default_rng(0)
    return rng.integers(1, 200, size=(30, 20)).astype(float)


@pytest.fixture
def sparse_data():
    rng = np.random.default_rng(1)
    X = rng.integers(0, 100, size=(30, 20)).astype(float)
    X[rng.random(X.shape) < 0.8] = 0.0
    for i in range(X.shape[0]):
        if X[i].sum() == 0:
            X[i, 0] = 1.0
    return X


class TestPipeline:
    def test_alr_ref_fixed_after_fit(self, positive_data):
        rng = np.random.default_rng(7)
        test = rng.integers(1, 200, size=(5, positive_data.shape[1])).astype(float)
        pipe = Pipeline([("alr", ALRTransformer())])
        pipe.fit(positive_data)
        ref = pipe.named_steps["alr"].ref_idx_
        pipe.transform(test)
        assert pipe.named_steps["alr"].ref_idx_ == ref

    def test_tss_log_zscore(self, positive_data):
        pipe = Pipeline([("tss_log", FunctionTransformer(tss_log)), ("zscore", StandardScaler())])
        out = pipe.fit_transform(positive_data)
        assert out.shape == positive_data.shape
        assert np.isfinite(out).all()
        np.testing.assert_allclose(out.mean(axis=0), np.zeros(positive_data.shape[1]), atol=1e-8)

    def test_rclr_zscore(self, sparse_data):
        pipe = Pipeline([("rclr", FunctionTransformer(rclr)), ("zscore", StandardScaler())])
        out = pipe.fit_transform(sparse_data)
        assert np.isfinite(out).all()
        np.testing.assert_allclose(out.mean(axis=0), np.zeros(sparse_data.shape[1]), atol=1e-8)

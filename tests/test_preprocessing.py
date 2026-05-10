import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from preprocessing import (
    tss,
    tss_log,
    clr_transform,
    ilr_transform,
    arcsine_sqrt,
    rclr,
    rank_transform,
    ALRTransformer,
)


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


class TestTSS:
    def test_rows_sum_to_one(self):
        X = np.array([[10.0, 30.0, 60.0], [50.0, 25.0, 25.0]])
        np.testing.assert_allclose(tss(X).sum(axis=1), np.ones(2))

    def test_values_in_unit_interval(self):
        X = np.array([[1.0, 2.0, 3.0], [4.0, 0.0, 6.0]])
        out = tss(X)
        assert (out >= 0).all() and (out <= 1).all()

    def test_preserves_shape(self):
        X = np.random.rand(20, 100)
        assert tss(X).shape == X.shape

    def test_raises_on_zero_row(self):
        X = np.array([[1.0, 2.0], [0.0, 0.0]])
        with pytest.raises(ValueError):
            tss(X)

    def test_uniform_sample_unchanged(self):
        X = np.array([[25.0, 25.0, 25.0, 25.0]])
        np.testing.assert_allclose(tss(X), np.full((1, 4), 0.25))

    def test_preserves_relative_order(self, positive_data):
        out = tss(positive_data)
        for i in range(positive_data.shape[0]):
            np.testing.assert_array_equal(np.argsort(positive_data[i]), np.argsort(out[i]))

    def test_scale_invariant(self, positive_data):
        np.testing.assert_allclose(tss(positive_data), tss(positive_data * 7.3), rtol=1e-10)


class TestTSSLog:
    def test_preserves_shape(self, positive_data):
        assert tss_log(positive_data).shape == positive_data.shape

    def test_non_negative(self, positive_data):
        assert (tss_log(positive_data) >= 0).all()

    def test_bounded_above(self, positive_data):
        assert (tss_log(positive_data) <= np.log(2) + 1e-12).all()

    def test_zero_entry_stays_zero(self, positive_data):
        X = positive_data.copy()
        X[0, 0] = 0.0
        assert tss_log(X)[0, 0] == pytest.approx(0.0)

    def test_preserves_within_sample_order(self, positive_data):
        for i in range(positive_data.shape[0]):
            np.testing.assert_array_equal(
                np.argsort(tss(positive_data)[i]), np.argsort(tss_log(positive_data)[i])
            )


class TestCLR:
    def test_preserves_shape(self, positive_data):
        assert clr_transform(positive_data).shape == positive_data.shape

    def test_rows_sum_to_zero(self, positive_data):
        out = clr_transform(positive_data)
        np.testing.assert_allclose(out.sum(axis=1), np.zeros(positive_data.shape[0]), atol=1e-8)

    def test_finite_on_sparse_data(self, sparse_data):
        assert np.isfinite(clr_transform(sparse_data)).all()

    def test_scale_invariant(self, positive_data):
        out1 = clr_transform(positive_data)
        out2 = clr_transform(positive_data * 5.0)
        np.testing.assert_allclose(out1 - out1[:, [0]], out2 - out2[:, [0]], atol=1e-8)

    def test_no_nan(self, positive_data):
        assert not np.isnan(clr_transform(positive_data)).any()


class TestILR:
    def test_preserves_sample_count(self, positive_data):
        assert ilr_transform(positive_data).shape[0] == positive_data.shape[0]

    def test_reduces_dimension_by_one(self, positive_data):
        assert ilr_transform(positive_data).shape[1] == positive_data.shape[1] - 1

    def test_finite_on_sparse_data(self, sparse_data):
        assert np.isfinite(ilr_transform(sparse_data)).all()

    def test_no_nan(self, positive_data):
        assert not np.isnan(ilr_transform(positive_data)).any()

    def test_identical_samples_give_identical_output(self, positive_data):
        X = np.vstack([positive_data[0], positive_data[0]])
        out = ilr_transform(X)
        np.testing.assert_allclose(out[0], out[1])


class TestALRTransformer:
    def test_fit_sets_ref_idx(self, positive_data):
        t = ALRTransformer().fit(positive_data)
        assert hasattr(t, "ref_idx_")
        assert 0 <= t.ref_idx_ < positive_data.shape[1]

    def test_ref_idx_is_highest_mean_column(self, positive_data):
        t = ALRTransformer().fit(positive_data)
        assert t.ref_idx_ == int(np.argmax(positive_data.mean(axis=0)))

    def test_transform_reduces_dimension_by_one(self, positive_data):
        t = ALRTransformer().fit(positive_data)
        assert t.transform(positive_data).shape == (positive_data.shape[0], positive_data.shape[1] - 1)

    def test_finite_on_sparse_data(self, sparse_data):
        t = ALRTransformer().fit(sparse_data)
        assert np.isfinite(t.transform(sparse_data)).all()

    def test_fit_transform_consistent(self, positive_data):
        out1 = ALRTransformer().fit_transform(positive_data)
        t = ALRTransformer().fit(positive_data)
        np.testing.assert_allclose(out1, t.transform(positive_data))

    def test_ref_determined_by_training_data_only(self, positive_data):
        t = ALRTransformer().fit(positive_data)
        ref_before = t.ref_idx_
        rng = np.random.default_rng(99)
        test = rng.integers(1, 200, size=(5, positive_data.shape[1])).astype(float)
        t.transform(test)
        assert t.ref_idx_ == ref_before


class TestArcsincSqrt:
    def test_preserves_shape(self, positive_data):
        assert arcsine_sqrt(positive_data).shape == positive_data.shape

    def test_range(self, positive_data):
        out = arcsine_sqrt(positive_data)
        assert (out >= 0).all() and (out <= np.pi / 2 + 1e-10).all()

    def test_zero_entry_gives_zero(self, positive_data):
        X = positive_data.copy()
        X[0, 0] = 0.0
        assert arcsine_sqrt(X)[0, 0] == pytest.approx(0.0)

    def test_preserves_within_sample_order(self, positive_data):
        for i in range(positive_data.shape[0]):
            np.testing.assert_array_equal(
                np.argsort(tss(positive_data)[i]), np.argsort(arcsine_sqrt(positive_data)[i])
            )

    def test_finite(self, positive_data):
        assert np.isfinite(arcsine_sqrt(positive_data)).all()


class TestRCLR:
    def test_preserves_shape(self, sparse_data):
        assert rclr(sparse_data).shape == sparse_data.shape

    def test_all_finite(self, sparse_data):
        assert np.isfinite(rclr(sparse_data)).all()

    def test_zeros_map_to_zero(self, sparse_data):
        out = rclr(sparse_data)
        assert (out[sparse_data == 0.0] == 0.0).all()

    def test_no_nan(self, sparse_data):
        assert not np.isnan(rclr(sparse_data)).any()


class TestRankTransform:
    def test_preserves_shape(self, positive_data):
        assert rank_transform(positive_data).shape == positive_data.shape

    def test_range(self, positive_data):
        out = rank_transform(positive_data)
        assert (out > 0).all() and (out <= 1.0 + 1e-12).all()

    def test_preserves_within_row_ordering(self, positive_data):
        out = rank_transform(positive_data)
        for i in range(positive_data.shape[0]):
            np.testing.assert_array_equal(np.argsort(positive_data[i]), np.argsort(out[i]))

    def test_tied_values_get_equal_rank(self, positive_data):
        X = positive_data.copy()
        X[0, 0] = X[0, 1] = 999.0
        out = rank_transform(X)
        assert out[0, 0] == pytest.approx(out[0, 1])

    def test_row_independent(self, positive_data):
        out1 = rank_transform(positive_data)
        X2 = positive_data.copy()
        X2[0] = X2[0] * 100
        out2 = rank_transform(X2)
        np.testing.assert_allclose(out1[1:], out2[1:])



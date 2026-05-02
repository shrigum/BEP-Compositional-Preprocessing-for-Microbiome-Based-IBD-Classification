import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from preprocessing import tss


def test_tss_rows_sum_to_one():
    X = np.array([[10.0, 30.0, 60.0], [50.0, 25.0, 25.0]])
    out = tss(X)
    np.testing.assert_allclose(out.sum(axis=1), np.ones(2))


def test_tss_values_in_unit_interval():
    X = np.array([[1.0, 2.0, 3.0], [4.0, 0.0, 6.0]])
    out = tss(X)
    assert (out >= 0).all() and (out <= 1).all()


def test_tss_preserves_shape():
    X = np.random.rand(20, 100)
    assert tss(X).shape == X.shape


def test_tss_raises_on_zero_row():
    X = np.array([[1.0, 2.0], [0.0, 0.0]])
    with pytest.raises(ValueError, match="zero total abundance"):
        tss(X)


def test_tss_uniform_sample_unchanged():
    X = np.array([[25.0, 25.0, 25.0, 25.0]])
    out = tss(X)
    np.testing.assert_allclose(out, np.full((1, 4), 0.25))

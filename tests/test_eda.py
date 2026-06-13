"""Unit tests for mmm.eda (synthetic data only)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mmm.eda import ccf_lags, correlation_matrix, vif


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


class TestCorrelationMatrix:
    def test_diagonal_is_one_and_symmetric(self, rng):
        df = pd.DataFrame(rng.normal(size=(100, 3)), columns=["a", "b", "c"])
        corr = correlation_matrix(df, ["a", "b", "c"])
        np.testing.assert_allclose(np.diag(corr.to_numpy()), 1.0)
        np.testing.assert_allclose(corr.to_numpy(), corr.to_numpy().T)

    def test_perfectly_correlated_columns(self, rng):
        a = rng.normal(size=50)
        df = pd.DataFrame({"a": a, "double_a": 2 * a})
        corr = correlation_matrix(df, ["a", "double_a"])
        assert corr.loc["a", "double_a"] == pytest.approx(1.0)


class TestVif:
    def test_independent_columns_near_one(self, rng):
        df = pd.DataFrame(rng.normal(size=(200, 3)), columns=["x1", "x2", "x3"])
        out = vif(df, ["x1", "x2", "x3"])
        assert list(out.columns) == ["feature", "vif"]
        assert (out["vif"] < 2.0).all()

    def test_collinear_column_has_high_vif(self, rng):
        x1 = rng.normal(size=200)
        x2 = rng.normal(size=200)
        x3 = x1 + x2 + rng.normal(scale=1e-3, size=200)  # near-collinear
        df = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3})
        out = vif(df, ["x1", "x2", "x3"]).set_index("feature")
        assert out.loc["x3", "vif"] > 10.0


class TestCcfLags:
    def test_peak_at_true_lag(self, rng):
        n = 200
        channel = rng.normal(size=n)
        outcome = np.empty(n)
        outcome[:2] = 0.0
        outcome[2:] = channel[:-2]  # outcome[t] = channel[t-2]

        out = ccf_lags(pd.Series(outcome), pd.Series(channel), max_lag=6)
        assert list(out.columns) == ["lag", "ccf"]
        assert (out["lag"].to_numpy() == np.arange(7)).all()
        peak_lag = int(out.loc[out["ccf"].abs().idxmax(), "lag"])
        assert peak_lag == 2

    def test_lag_zero_is_plain_correlation(self, rng):
        s = pd.Series(rng.normal(size=100))
        out = ccf_lags(s, s, max_lag=3)
        assert out.loc[out["lag"] == 0, "ccf"].iloc[0] == pytest.approx(1.0)

"""Unit tests for mmm.eda (synthetic data only)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mmm.eda import (
    ccf_lags,
    correlation_matrix,
    drop_collinear,
    group_collinear,
    principal_components,
    recommend_shrinkage,
    vif,
)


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


def _collinear_frame(rng: np.random.Generator) -> pd.DataFrame:
    """x3 ~= x1 + x2 (strongly collinear); x4 independent."""
    x1 = rng.normal(size=300)
    x2 = rng.normal(size=300)
    x3 = x1 + x2 + rng.normal(scale=1e-3, size=300)
    x4 = rng.normal(size=300)
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "x4": x4})


class TestRecommendShrinkage:
    def test_low_vif_returns_base_scale(self, rng):
        df = pd.DataFrame(rng.normal(size=(200, 3)), columns=["a", "b", "c"])
        scale = recommend_shrinkage(vif(df, ["a", "b", "c"]))
        assert scale == pytest.approx(1.0)

    def test_high_vif_tightens_scale(self, rng):
        df = _collinear_frame(rng)
        scale = recommend_shrinkage(vif(df, ["x1", "x2", "x3"]))
        assert scale < 1.0

    def test_monotone_non_increasing_in_vif(self):
        mild = pd.DataFrame({"feature": ["a"], "vif": [6.0]})
        severe = pd.DataFrame({"feature": ["a"], "vif": [40.0]})
        assert recommend_shrinkage(severe) <= recommend_shrinkage(mild)

    def test_invalid_args_raise(self):
        table = pd.DataFrame({"feature": ["a"], "vif": [3.0]})
        with pytest.raises(ValueError):
            recommend_shrinkage(table, base_scale=0.0)
        with pytest.raises(ValueError):
            recommend_shrinkage(pd.DataFrame({"feature": ["a"]}))


class TestDropCollinear:
    def test_drops_redundant_column(self, rng):
        df = _collinear_frame(rng)
        result = drop_collinear(df, ["x1", "x2", "x3", "x4"], threshold=10.0)
        assert "x3" in list(result.log["dropped"])
        remaining = vif(df, list(result.kept))
        assert (remaining["vif"] < 10.0).all()

    def test_keeps_independent_columns(self, rng):
        df = pd.DataFrame(rng.normal(size=(200, 3)), columns=["a", "b", "c"])
        result = drop_collinear(df, ["a", "b", "c"], threshold=10.0)
        assert set(result.kept) == {"a", "b", "c"}
        assert len(result.log) == 0


class TestGroupCollinear:
    def test_groups_correlated_and_isolates_independent(self, rng):
        a = rng.normal(size=200)
        df = pd.DataFrame({"a": a, "double_a": 2 * a, "b": rng.normal(size=200)})
        groups = group_collinear(df, ["a", "double_a", "b"], threshold=0.9)
        assert {"a", "double_a"} in [set(g) for g in groups]
        assert ["b"] in groups

    def test_all_independent_are_singletons(self, rng):
        df = pd.DataFrame(rng.normal(size=(200, 3)), columns=["a", "b", "c"])
        groups = group_collinear(df, ["a", "b", "c"], threshold=0.9)
        assert sorted(len(g) for g in groups) == [1, 1, 1]


class TestPrincipalComponents:
    def test_explained_variance_sums_to_one_and_sorted(self, rng):
        df = pd.DataFrame(rng.normal(size=(200, 4)), columns=list("abcd"))
        res = principal_components(df, list("abcd"))
        evr = res.explained_variance_ratio
        assert evr.sum() == pytest.approx(1.0)
        assert np.all(np.diff(evr) <= 1e-12)

    def test_collinear_data_concentrates_variance(self, rng):
        df = _collinear_frame(rng)
        res = principal_components(df, ["x1", "x2", "x3"])
        # x3 is a linear combo of x1,x2 -> last component carries ~no variance.
        assert res.explained_variance_ratio[-1] < 1e-3

    def test_scores_and_loadings_shapes(self, rng):
        df = pd.DataFrame(rng.normal(size=(50, 3)), columns=["a", "b", "c"])
        res = principal_components(df, ["a", "b", "c"], n_components=2)
        assert res.scores.shape == (50, 2)
        assert res.loadings.shape == (3, 2)

    def test_requires_at_least_two_columns(self, rng):
        df = pd.DataFrame({"a": rng.normal(size=10)})
        with pytest.raises(ValueError):
            principal_components(df, ["a"])

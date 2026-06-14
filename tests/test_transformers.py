"""Tests for the scikit-learn-compatible transformer wrappers (mmm.transformers).

These exercise the sklearn estimator contract — ``get_params``/``set_params``,
``clone``, ``fit`` returning self, ``n_features_in_``, ``fit_transform`` — and
confirm the transforms compose inside a real :class:`sklearn.pipeline.Pipeline`.
They are pure-numpy and need no PyMC.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from mmm.adstock import geometric_adstock, weibull_adstock
from mmm.saturation import hill_saturation, logistic_saturation
from mmm.transformers import (
    FIRAdstock,
    GeometricAdstock,
    HillSaturation,
    LogisticSaturation,
    LogSaturation,
    PowerSaturation,
    WeibullAdstock,
)

ALL = [
    GeometricAdstock,
    WeibullAdstock,
    FIRAdstock,
    HillSaturation,
    LogisticSaturation,
    LogSaturation,
    PowerSaturation,
]


def _X(n: int = 12, c: int = 2, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.abs(rng.normal(1.0, 0.3, size=(n, c)))  # non-negative for saturation


class TestEstimatorContract:
    @pytest.mark.parametrize("cls", ALL)
    def test_default_construct_and_clone(self, cls):
        est = cls()
        cloned = clone(est)
        assert cloned.get_params() == est.get_params()
        assert type(cloned) is cls

    @pytest.mark.parametrize("cls", ALL)
    def test_fit_returns_self_and_sets_n_features(self, cls):
        X = _X()
        est = cls()
        assert est.fit(X) is est
        assert est.n_features_in_ == X.shape[1]

    def test_get_set_params_roundtrip(self):
        est = GeometricAdstock(alpha=0.5, l_max=4)
        assert est.get_params()["alpha"] == 0.5
        est.set_params(alpha=0.9, l_max=6)
        assert est.alpha == 0.9
        assert est.l_max == 6

    @pytest.mark.parametrize("cls", ALL)
    def test_transform_requires_fit(self, cls):
        from sklearn.exceptions import NotFittedError

        with pytest.raises(NotFittedError):
            cls().transform(_X())

    def test_transform_rejects_wrong_width(self):
        est = GeometricAdstock().fit(_X(c=2))
        with pytest.raises(ValueError, match="features"):
            est.transform(_X(c=3))


class TestAdstockTransforms:
    def test_geometric_matches_pure_function(self):
        X = _X(c=1)
        out = GeometricAdstock(alpha=0.5, l_max=4).fit_transform(X)
        expected = geometric_adstock(X[:, 0], alpha=0.5, l_max=4, normalize=True)
        np.testing.assert_allclose(out[:, 0], expected)

    def test_per_channel_alpha(self):
        X = _X(c=2)
        out = GeometricAdstock(alpha=[0.3, 0.7], l_max=4).fit_transform(X)
        np.testing.assert_allclose(out[:, 0], geometric_adstock(X[:, 0], 0.3, 4, True))
        np.testing.assert_allclose(out[:, 1], geometric_adstock(X[:, 1], 0.7, 4, True))

    def test_param_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="scalar or length"):
            GeometricAdstock(alpha=[0.3, 0.7]).fit_transform(_X(c=1))

    def test_bad_alpha_raises(self):
        with pytest.raises(ValueError):
            GeometricAdstock(alpha=1.5).fit_transform(_X(c=1))

    def test_weibull_matches_pure_function(self):
        X = _X(c=2)
        out = WeibullAdstock(shape=[2.0, 1.5], scale=[2.0, 3.0], l_max=8).fit_transform(X)
        np.testing.assert_allclose(out[:, 0], weibull_adstock(X[:, 0], 2.0, 2.0, 8, True))
        np.testing.assert_allclose(out[:, 1], weibull_adstock(X[:, 1], 1.5, 3.0, 8, True))

    def test_fir_applies_kernel_to_all_columns(self):
        X = _X(c=2)
        out = FIRAdstock(weights=[1.0, 0.5]).fit_transform(X)
        assert out.shape == X.shape


class TestSaturationTransforms:
    def test_logistic_matches_pure_function(self):
        X = _X()
        out = LogisticSaturation(lam=1.5).fit_transform(X)
        for j in range(X.shape[1]):
            np.testing.assert_allclose(out[:, j], logistic_saturation(X[:, j], 1.5))

    def test_hill_matches_pure_function(self):
        X = _X()
        out = HillSaturation(half_saturation=0.6, slope=1.2).fit_transform(X)
        for j in range(X.shape[1]):
            np.testing.assert_allclose(out[:, j], hill_saturation(X[:, j], 0.6, 1.2))

    def test_logistic_bounded_unit_interval(self):
        out = LogisticSaturation(lam=2.0).fit_transform(_X())
        assert np.all((out >= 0.0) & (out < 1.0))

    def test_log_and_power_run(self):
        X = _X()
        assert LogSaturation(beta=2.0).fit_transform(X).shape == X.shape
        assert PowerSaturation(exponent=0.5).fit_transform(X).shape == X.shape


class TestPipelineComposition:
    def test_adstock_then_saturation_pipeline(self):
        X = _X(c=2)
        pipe = Pipeline(
            [
                ("adstock", GeometricAdstock(alpha=0.5, l_max=4)),
                ("saturation", LogisticSaturation(lam=1.0)),
            ]
        )
        out = pipe.fit_transform(X)
        # Equivalent to applying the two pure transforms in sequence, column-wise.
        for j in range(X.shape[1]):
            carry = geometric_adstock(X[:, j], 0.5, 4, True)
            np.testing.assert_allclose(out[:, j], logistic_saturation(carry, 1.0))

    def test_pipeline_is_cloneable(self):
        pipe = Pipeline(
            [("adstock", GeometricAdstock(0.4)), ("sat", HillSaturation(0.5))]
        )
        cloned = clone(pipe)
        assert cloned.named_steps["adstock"].alpha == 0.4

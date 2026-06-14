"""Unit tests for mmm.adstock."""

from __future__ import annotations

import os

import numpy as np
import pytest

from mmm.adstock import fir_adstock, geometric_adstock, weibull_adstock


class TestGeometricAdstock:
    def test_impulse_response_matches_decay_weights(self):
        # A unit impulse at t=0 reveals the (normalized) weights directly.
        x = np.array([1.0, 0.0, 0.0, 0.0])
        out = geometric_adstock(x, alpha=0.5, l_max=4, normalize=False)
        np.testing.assert_allclose(out, [1.0, 0.5, 0.25, 0.125])

    def test_normalize_preserves_total_volume(self):
        x = np.array([10.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        out = geometric_adstock(x, alpha=0.7, l_max=4, normalize=True)
        assert out.sum() == pytest.approx(x.sum())

    def test_alpha_zero_is_identity(self):
        x = np.array([3.0, 7.0, 1.0])
        out = geometric_adstock(x, alpha=0.0, l_max=4, normalize=False)
        np.testing.assert_allclose(out, x)

    def test_output_shape_preserved(self):
        x = np.arange(20, dtype=float)
        assert geometric_adstock(x, alpha=0.5).shape == x.shape

    def test_higher_alpha_spreads_more_into_future(self):
        x = np.array([1.0, 0.0, 0.0, 0.0])
        low = geometric_adstock(x, alpha=0.2, l_max=4, normalize=False)
        high = geometric_adstock(x, alpha=0.8, l_max=4, normalize=False)
        assert high[-1] > low[-1]

    @pytest.mark.parametrize("alpha", [-0.1, 1.0, 1.5])
    def test_invalid_alpha_raises(self, alpha):
        with pytest.raises(ValueError):
            geometric_adstock(np.ones(3), alpha=alpha)

    def test_invalid_lmax_raises(self):
        with pytest.raises(ValueError):
            geometric_adstock(np.ones(3), alpha=0.5, l_max=0)

    def test_non_1d_raises(self):
        with pytest.raises(ValueError):
            geometric_adstock(np.ones((2, 2)), alpha=0.5)


class TestWeibullAdstock:
    def test_normalized_weights_sum_to_one_effect(self):
        x = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        out = weibull_adstock(x, shape=2.0, scale=2.0, l_max=8, normalize=True)
        assert out.sum() == pytest.approx(1.0)

    def test_can_peak_after_zero_lag(self):
        # shape>1 with scale>1 produces a delayed (humped) carryover.
        x = np.zeros(10)
        x[0] = 1.0
        out = weibull_adstock(x, shape=2.0, scale=3.0, l_max=8, normalize=False)
        assert out.argmax() > 0

    @pytest.mark.parametrize(("shape", "scale"), [(0.0, 1.0), (1.0, 0.0), (-1.0, 2.0)])
    def test_invalid_params_raise(self, shape, scale):
        with pytest.raises(ValueError):
            weibull_adstock(np.ones(5), shape=shape, scale=scale)

    @pytest.mark.pymc
    def test_matches_pymc_marketing_pdf_variant(self):
        os.environ.setdefault("PYTENSOR_FLAGS", "compiledir=/tmp/pytensor-test")
        from pymc_marketing.mmm.transformers import weibull_adstock as pm_weibull

        x = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        got = weibull_adstock(x, shape=1.8, scale=3.0, l_max=8, normalize=True)
        ref = pm_weibull(x, lam=3.0, k=1.8, l_max=8, normalize=True).eval()
        np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-8)


class TestFirAdstock:
    def test_explicit_weights_convolution(self):
        x = np.array([1.0, 2.0, 3.0])
        out = fir_adstock(x, weights=[1.0, 0.5])
        # y[t] = x[t] + 0.5 * x[t-1]
        np.testing.assert_allclose(out, [1.0, 2.5, 4.0])

    def test_normalize(self):
        x = np.array([4.0, 0.0, 0.0])
        out = fir_adstock(x, weights=[3.0, 1.0], normalize=True)
        np.testing.assert_allclose(out, [3.0, 1.0, 0.0])

    def test_negative_weights_raise(self):
        with pytest.raises(ValueError):
            fir_adstock(np.ones(3), weights=[1.0, -0.2])

    def test_empty_weights_raise(self):
        with pytest.raises(ValueError):
            fir_adstock(np.ones(3), weights=[])

"""Unit tests for mmm.saturation."""

from __future__ import annotations

import numpy as np
import pytest

from mmm.saturation import (
    hill_saturation,
    log_saturation,
    logistic_saturation,
    power_saturation,
)


class TestHill:
    def test_half_saturation_gives_one_half(self):
        out = hill_saturation(np.array([5.0]), half_saturation=5.0, slope=1.0)
        assert out[0] == pytest.approx(0.5)

    def test_zero_input_is_zero(self):
        out = hill_saturation(np.array([0.0]), half_saturation=2.0)
        assert out[0] == pytest.approx(0.0)

    def test_bounded_below_one(self):
        out = hill_saturation(np.array([1e6]), half_saturation=2.0, slope=2.0)
        assert out[0] < 1.0

    def test_monotonic_increasing(self):
        x = np.linspace(0, 100, 50)
        out = hill_saturation(x, half_saturation=10.0, slope=1.5)
        assert np.all(np.diff(out) >= 0)

    @pytest.mark.parametrize(("half", "slope"), [(0.0, 1.0), (-1.0, 1.0), (5.0, 0.0)])
    def test_invalid_params_raise(self, half, slope):
        with pytest.raises(ValueError):
            hill_saturation(np.ones(3), half_saturation=half, slope=slope)


class TestLogistic:
    def test_zero_input_is_zero(self):
        out = logistic_saturation(np.array([0.0]), lam=1.0)
        assert out[0] == pytest.approx(0.0)

    def test_bounded_below_one(self):
        # Bounded in [0, 1); at large-but-finite input it approaches 1.
        out = logistic_saturation(np.array([20.0]), lam=0.5)
        assert 0.99 < out[0] < 1.0

    def test_monotonic_increasing(self):
        x = np.linspace(0, 50, 40)
        out = logistic_saturation(x, lam=0.3)
        assert np.all(np.diff(out) >= 0)

    def test_invalid_lam_raises(self):
        with pytest.raises(ValueError):
            logistic_saturation(np.ones(3), lam=0.0)


class TestLog:
    def test_matches_log1p(self):
        x = np.array([0.0, 1.0, np.e - 1.0])
        out = log_saturation(x, beta=2.0)
        np.testing.assert_allclose(out, 2.0 * np.log1p(x))

    def test_concave(self):
        x = np.linspace(0, 100, 50)
        out = log_saturation(x)
        # second difference < 0 => concave
        assert np.all(np.diff(out, 2) <= 1e-9)


class TestPower:
    def test_diminishing_returns(self):
        out = power_saturation(np.array([4.0]), exponent=0.5)
        assert out[0] == pytest.approx(2.0)

    def test_exponent_one_is_identity(self):
        x = np.array([1.0, 2.0, 3.0])
        np.testing.assert_allclose(power_saturation(x, exponent=1.0), x)

    @pytest.mark.parametrize("exponent", [0.0, -0.5, 1.5])
    def test_invalid_exponent_raises(self, exponent):
        with pytest.raises(ValueError):
            power_saturation(np.ones(3), exponent=exponent)


def test_all_transforms_reject_negative_input():
    for fn, kwargs in [
        (hill_saturation, {"half_saturation": 1.0}),
        (logistic_saturation, {"lam": 1.0}),
        (log_saturation, {}),
        (power_saturation, {"exponent": 0.5}),
    ]:
        with pytest.raises(ValueError):
            fn(np.array([-1.0]), **kwargs)

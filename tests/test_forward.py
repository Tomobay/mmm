"""Tests for the shared pure-numpy forward evaluator."""

from __future__ import annotations

import numpy as np
import pytest

from mmm.forward import steady_state_media_response, transform_media


class TestSteadyStateParity:
    @pytest.mark.parametrize("adstock_kind", ["geometric", "weibull"])
    @pytest.mark.parametrize("saturation_kind", ["logistic", "hill"])
    def test_constant_spend_converges_to_steady_state(
        self, adstock_kind: str, saturation_kind: str
    ) -> None:
        spend = np.full((80, 1), 2.5, dtype=float)
        kwargs: dict[str, np.ndarray | int | str] = {
            "media_scale": np.array([1.25], dtype=float),
            "adstock_kind": adstock_kind,
            "saturation_kind": saturation_kind,
            "l_max": 12,
        }
        if adstock_kind == "geometric":
            kwargs["adstock_alpha"] = np.array([0.4], dtype=float)
        else:
            kwargs["adstock_shape"] = np.array([1.8], dtype=float)
            kwargs["adstock_scale"] = np.array([3.0], dtype=float)
        if saturation_kind == "logistic":
            kwargs["sat_lam"] = np.array([1.6], dtype=float)
            steady = steady_state_media_response(
                np.array([[2.5]], dtype=float),
                media_scale=1.25,
                saturation_kind="logistic",
                sat_lam=np.array([1.6], dtype=float),
            )
        else:
            kwargs["hill_slope"] = np.array([1.4], dtype=float)
            kwargs["hill_kappa"] = np.array([0.7], dtype=float)
            steady = steady_state_media_response(
                np.array([[2.5]], dtype=float),
                media_scale=1.25,
                saturation_kind="hill",
                hill_slope=np.array([1.4], dtype=float),
                hill_kappa=np.array([0.7], dtype=float),
            )

        transformed = transform_media(spend, **kwargs)
        assert transformed[-1, 0] == pytest.approx(float(steady[0, 0]), rel=1e-4)


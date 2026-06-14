"""Unit tests for budget optimization (mmm.optimize).

These build small *synthetic* ``InferenceData`` with arviz (no sampling), so the
response-curve / marginal-ROI / allocation logic is exercised without the slow
PyMC stack and is therefore not marked ``pymc``. scipy's SLSQP is exercised
directly.
"""

from __future__ import annotations

import arviz as az
import numpy as np
import pytest

from mmm.optimize import (
    BudgetConstraint,
    marginal_roi,
    optimize_budget,
    response_curve,
)


def _idata(
    *,
    seed: int = 0,
    kind: str = "logistic",
    channels: tuple[str, ...] = ("tv", "digital", "radio"),
    n_region: int = 3,
    media_scale: dict[str, float] | None = None,
) -> az.InferenceData:
    """Synthetic posterior with positive betas and saturation parameters.

    ``beta`` is region x channel (log-normal -> positive); saturation params are
    per channel. Optionally attaches ``media_scale`` as constant_data.
    """
    rng = np.random.default_rng(seed)
    chains, draws = 2, 300
    n_c = len(channels)
    regions = [f"r{i}" for i in range(n_region)]

    beta = rng.lognormal(mean=0.0, sigma=0.2, size=(chains, draws, n_region, n_c))
    posterior: dict[str, np.ndarray] = {"beta": beta}
    dims: dict[str, list[str]] = {"beta": ["region", "channel"]}

    if kind == "logistic":
        posterior["sat_lam"] = np.abs(rng.normal(2.0, 0.1, size=(chains, draws, n_c))) + 0.5
        dims["sat_lam"] = ["channel"]
    elif kind == "hill":
        posterior["hill_slope"] = np.abs(rng.normal(1.0, 0.05, size=(chains, draws, n_c))) + 0.5
        posterior["hill_kappa"] = np.abs(rng.normal(0.5, 0.05, size=(chains, draws, n_c))) + 0.3
        dims["hill_slope"] = ["channel"]
        dims["hill_kappa"] = ["channel"]
    else:  # pragma: no cover - guard for test typos
        raise ValueError(kind)

    constant_data = None
    if media_scale is not None:
        constant_data = {"media_scale": np.array([media_scale[c] for c in channels], dtype=float)}
        dims["media_scale"] = ["channel"]

    return az.from_dict(
        posterior=posterior,
        constant_data=constant_data,
        coords={"region": regions, "channel": list(channels)},
        dims=dims,
    )


class TestResponseCurve:
    def test_returns_expected_columns_and_length(self):
        grid = np.linspace(0.0, 1.0, 25)
        out = response_curve(_idata(), "tv", grid)
        assert list(out.columns) == ["spend", "mean", "hdi_low", "hdi_high"]
        assert len(out) == len(grid)
        np.testing.assert_allclose(out["spend"].to_numpy(), grid)

    def test_monotone_increasing_mean(self):
        out = response_curve(_idata(), "digital", np.linspace(0.0, 1.0, 30))
        diffs = np.diff(out["mean"].to_numpy())
        assert np.all(diffs >= -1e-9)

    def test_hdi_brackets_mean(self):
        out = response_curve(_idata(), "tv", np.linspace(0.1, 1.0, 20))
        assert np.all(out["hdi_low"].to_numpy() <= out["mean"].to_numpy() + 1e-9)
        assert np.all(out["mean"].to_numpy() <= out["hdi_high"].to_numpy() + 1e-9)

    def test_zero_spend_gives_zero_response(self):
        out = response_curve(_idata(), "tv", np.array([0.0]))
        assert out["mean"].iloc[0] == pytest.approx(0.0, abs=1e-12)

    def test_hill_kind_supported(self):
        out = response_curve(_idata(kind="hill"), "radio", np.linspace(0.0, 1.0, 15))
        assert np.all(np.diff(out["mean"].to_numpy()) >= -1e-9)

    def test_rejects_negative_spend(self):
        with pytest.raises(ValueError):
            response_curve(_idata(), "tv", np.array([-1.0, 0.0, 1.0]))

    def test_rejects_non_1d_grid(self):
        with pytest.raises(ValueError):
            response_curve(_idata(), "tv", np.zeros((2, 2)))

    def test_unknown_channel_raises(self):
        with pytest.raises(ValueError):
            response_curve(_idata(), "nope", np.linspace(0, 1, 5))

    def test_missing_saturation_params_raises(self):
        idata = az.from_dict(posterior={"theta": np.zeros((2, 10))})
        with pytest.raises(ValueError):
            response_curve(idata, "tv", np.linspace(0, 1, 5))


class TestMarginalRoi:
    def test_positive_and_diminishing(self):
        idata = _idata()
        low = marginal_roi(idata, "tv", at_spend=0.1)
        high = marginal_roi(idata, "tv", at_spend=0.9)
        assert low["mean"] > 0.0
        assert high["mean"] > 0.0
        assert low["mean"] > high["mean"]  # concave saturation -> diminishing returns

    def test_hdi_brackets_mean(self):
        m = marginal_roi(_idata(), "digital", at_spend=0.3)
        assert m["hdi_low"] <= m["mean"] <= m["hdi_high"]

    def test_rejects_negative_spend(self):
        with pytest.raises(ValueError):
            marginal_roi(_idata(), "tv", at_spend=-0.5)


class TestOptimizeBudget:
    def test_allocation_respects_total_and_returns_all_channels(self):
        idata = _idata()
        out = optimize_budget(idata, BudgetConstraint(total=1.5))
        assert list(out.columns) == [
            "channel",
            "spend",
            "expected_contribution",
            "marginal_roi",
        ]
        assert set(out["channel"]) == {"tv", "digital", "radio"}
        assert out["spend"].sum() == pytest.approx(1.5, rel=1e-6)
        assert np.all(out["spend"].to_numpy() >= -1e-9)

    def test_respects_lower_and_upper_bounds(self):
        idata = _idata()
        constraint = BudgetConstraint(
            total=1.5,
            lower={"tv": 0.4},
            upper={"digital": 0.2},
        )
        out = optimize_budget(idata, constraint).set_index("channel")
        assert out.loc["tv", "spend"] >= 0.4 - 1e-6
        assert out.loc["digital", "spend"] <= 0.2 + 1e-6
        assert out["spend"].sum() == pytest.approx(1.5, rel=1e-6)

    def test_equalizes_marginal_roi_at_interior_optimum(self):
        # Symmetric channels (same seed structure) -> interior optimum equalizes
        # marginal ROI across channels.
        out = optimize_budget(_idata(), BudgetConstraint(total=1.2))
        mroi = out["marginal_roi"].to_numpy()
        assert mroi.std() < 0.05 * abs(mroi.mean())

    def test_infeasible_lower_bounds_raise(self):
        constraint = BudgetConstraint(total=1.0, lower={"tv": 0.6, "digital": 0.6})
        with pytest.raises(ValueError):
            optimize_budget(_idata(), constraint)

    def test_rejects_nonpositive_total(self):
        with pytest.raises(ValueError):
            optimize_budget(_idata(), BudgetConstraint(total=0.0))

    def test_raises_when_solver_fails(self, monkeypatch):
        # A failed SLSQP result must not be silently returned as an allocation.
        import scipy.optimize as scipy_opt

        class _Failed:
            success = False
            message = "iteration limit reached"
            x = np.zeros(3)

        monkeypatch.setattr(scipy_opt, "minimize", lambda *a, **k: _Failed())
        with pytest.raises(RuntimeError, match="SLSQP"):
            optimize_budget(_idata(), BudgetConstraint(total=1.2))


class TestMediaScaleResolution:
    def test_explicit_media_scale_overrides(self):
        idata = _idata()
        # Doubling the scale halves the effective pressure for a given spend, so
        # the response at spend=1.0 with scale=2 equals response at 0.5 with scale=1.
        base = response_curve(idata, "tv", np.array([0.5]))["mean"].iloc[0]
        scaled = response_curve(
            idata, "tv", np.array([1.0]), media_scale={"tv": 2.0}
        )["mean"].iloc[0]
        assert scaled == pytest.approx(base, rel=1e-9)

    def test_media_scale_read_from_constant_data(self):
        scales = {"tv": 2.0, "digital": 1.0, "radio": 1.0}
        idata = _idata(media_scale=scales)
        base = response_curve(_idata(), "tv", np.array([0.5]))["mean"].iloc[0]
        from_const = response_curve(idata, "tv", np.array([1.0]))["mean"].iloc[0]
        assert from_const == pytest.approx(base, rel=1e-9)

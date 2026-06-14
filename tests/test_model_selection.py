"""Unit tests for model selection / checking (mmm.model.loo_compare, PPC).

These build small *synthetic* ``InferenceData`` with arviz (no sampling), so
they exercise the selection/diagnostic logic without the slow PyMC stack and
are therefore not marked ``pymc``.
"""

from __future__ import annotations

import arviz as az
import numpy as np
import pytest

from mmm.model import loo_compare, posterior_predictive_check


def _idata_with_loglik(seed: int, *, noise: float, n_obs: int = 40) -> az.InferenceData:
    """Synthetic idata whose pointwise log-likelihood reflects fit quality.

    Smaller ``noise`` -> higher (better) log-likelihood, so az.compare should
    rank a low-noise model above a high-noise one.
    """
    rng = np.random.default_rng(seed)
    chains, draws = 2, 50
    # Gaussian log density at the observations, jittered across draws.
    base = -0.5 * np.log(2 * np.pi * noise**2) - 0.5
    loglik = base + rng.normal(0.0, 0.01, size=(chains, draws, n_obs))
    return az.from_dict(
        posterior={"theta": rng.normal(size=(chains, draws))},
        log_likelihood={"y": loglik},
    )


def _idata_for_ppc(seed: int = 0, *, n_obs: int = 60, noise: float = 0.1) -> az.InferenceData:
    rng = np.random.default_rng(seed)
    chains, draws = 2, 100
    truth = rng.normal(size=n_obs)
    observed = truth + rng.normal(0.0, noise, size=n_obs)
    pp = truth[None, None, :] + rng.normal(0.0, noise, size=(chains, draws, n_obs))
    return az.from_dict(
        posterior={"theta": rng.normal(size=(chains, draws))},
        posterior_predictive={"y": pp},
        observed_data={"y": observed},
    )


class TestLooCompare:
    def test_ranks_better_fit_first(self):
        idatas = {
            "tight": _idata_with_loglik(0, noise=0.5),
            "loose": _idata_with_loglik(1, noise=2.0),
        }
        out = loo_compare(idatas)
        assert "rank" in out.columns
        assert out.loc["tight", "rank"] == 0  # best model gets rank 0

    def test_waic_criterion_supported(self):
        idatas = {
            "a": _idata_with_loglik(0, noise=0.5),
            "b": _idata_with_loglik(1, noise=2.0),
        }
        out = loo_compare(idatas, ic="waic")
        assert set(idatas).issubset(set(out.index))

    def test_requires_two_models(self):
        with pytest.raises(ValueError):
            loo_compare({"only": _idata_with_loglik(0, noise=1.0)})

    def test_rejects_unknown_criterion(self):
        idatas = {
            "a": _idata_with_loglik(0, noise=0.5),
            "b": _idata_with_loglik(1, noise=2.0),
        }
        with pytest.raises(ValueError):
            loo_compare(idatas, ic="bogus")


class TestPosteriorPredictiveCheck:
    def test_metrics_present_and_finite(self):
        metrics = posterior_predictive_check(_idata_for_ppc())
        for key in ("n_obs", "rmse", "mean_residual", "coverage", "hdi_prob", "r2"):
            assert key in metrics
            assert np.isfinite(metrics[key])

    def test_good_fit_has_high_r2_and_low_rmse(self):
        metrics = posterior_predictive_check(_idata_for_ppc(noise=0.05))
        assert metrics["r2"] > 0.9
        assert metrics["rmse"] < 0.2

    def test_coverage_near_nominal_for_calibrated_model(self):
        metrics = posterior_predictive_check(_idata_for_ppc(n_obs=400), hdi_prob=0.9)
        assert metrics["hdi_prob"] == pytest.approx(0.9)
        assert 0.8 < metrics["coverage"] <= 1.0

    def test_missing_posterior_predictive_raises(self):
        idata = az.from_dict(posterior={"theta": np.zeros((2, 10))})
        with pytest.raises(ValueError):
            posterior_predictive_check(idata)

    def test_unknown_var_name_raises(self):
        with pytest.raises(ValueError):
            posterior_predictive_check(_idata_for_ppc(), var_name="nope")

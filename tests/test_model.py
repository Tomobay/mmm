"""Smoke tests for mmm.model (hierarchical Bayesian MMM).

These exercise the PyMC stack and are marked ``pymc`` so they can be deselected
(``pytest -m "not pymc"``) when only the lightweight layers are under test.

We assert that the model *builds* with the expected latent variables and that
sampling *completes* on tiny synthetic data — not the posterior values, which
are not pinned (per project policy).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mmm.model import MMMConfig, build_model, fit, prior_predictive_check
from mmm.preprocess import WeeklyConfig, build_model_frame

pytestmark = pytest.mark.pymc


def _toy_frame(seed: int = 0) -> pd.DataFrame:
    """Small balanced panel: 2 regions x 30 weeks, 2 media + 1 control."""
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2023-01-02", periods=30, freq="W-MON")
    frames = []
    for region in ("east", "west"):
        tv = rng.gamma(2.0, 1.0, size=30)
        search = rng.gamma(2.0, 1.0, size=30)
        price = 100.0 + rng.normal(0.0, 1.0, size=30)
        signal = 2.0 * (1 - np.exp(-tv)) + 1.5 * (1 - np.exp(-search)) - 0.1 * (price - 100)
        sales = 5.0 + signal + rng.normal(0.0, 0.2, size=30)
        frames.append(
            pd.DataFrame(
                {
                    "date": weeks,
                    "region": region,
                    "tv": tv,
                    "search": search,
                    "price": price,
                    "sales": sales,
                }
            )
        )
    raw = pd.concat(frames, ignore_index=True)
    wcfg = WeeklyConfig(sum_cols=("tv", "search", "sales"), mean_cols=("price",))
    return build_model_frame(
        raw, outcome="sales", media=["tv", "search"], controls=["price"], config=wcfg
    )


# geometric adstock + logistic saturation (exercises adstock_alpha / sat_lam).
CONFIG = MMMConfig(
    outcome="sales", media=["tv", "search"], controls=["price"], saturation_kind="logistic"
)


class TestBuildModel:
    def test_has_expected_latent_variables(self):
        model = build_model(_toy_frame(), CONFIG)
        names = set(model.named_vars)
        for expected in (
            "intercept",
            "beta",
            "adstock_alpha",
            "sat_lam",
            "sigma",
            "y",
            "media_scale",
        ):
            assert expected in names

    def test_beta_has_region_and_channel_dims(self):
        model = build_model(_toy_frame(), CONFIG)
        assert model.named_vars_to_dims["beta"] == ("region", "channel")

    def test_hill_and_weibull_kinds_build(self):
        cfg = MMMConfig(
            outcome="sales",
            media=["tv", "search"],
            controls=["price"],
            adstock_kind="weibull",
            saturation_kind="hill",
        )
        model = build_model(_toy_frame(), cfg)
        names = set(model.named_vars)
        assert {"adstock_lam", "adstock_k", "hill_slope", "hill_kappa"} <= names


class TestFunnelMitigation:
    """PLAN §8: reparameterizations that tame the beta_sigma hierarchy funnel."""

    def test_beta_sigma_scale_is_configurable(self):
        # Tightening the hyper-prior shrinks funnel depth; default is tighter
        # than the original 0.5 so the 47-region hierarchy is better conditioned.
        assert MMMConfig(outcome="y", media=["a"]).beta_sigma_scale == 0.25

    def test_invalid_beta_sigma_scale_raises(self):
        cfg = MMMConfig(outcome="sales", media=["tv", "search"], beta_sigma_scale=0.0)
        with pytest.raises(ValueError, match="beta_sigma_scale"):
            build_model(_toy_frame(), cfg)

    def test_invalid_pooling_raises(self):
        cfg = MMMConfig(outcome="sales", media=["tv", "search"], pooling="nonsense")
        with pytest.raises(ValueError, match="pooling"):
            build_model(_toy_frame(), cfg)

    def test_complete_pooling_drops_region_level_betas(self):
        # Complete pooling removes the per-region z (and its sigma), eliminating
        # the funnel entirely — the robust fallback for weak per-region data.
        cfg = MMMConfig(
            outcome="sales",
            media=["tv", "search"],
            controls=["price"],
            saturation_kind="logistic",
            pooling="complete",
        )
        model = build_model(_toy_frame(), cfg)
        names = set(model.named_vars)
        assert "beta_z" not in names
        assert "beta_sigma" not in names
        assert "beta" in names  # still exposed with (region, channel) dims
        assert model.named_vars_to_dims["beta"] == ("region", "channel")

    def test_partial_pooling_keeps_region_level_betas(self):
        model = build_model(_toy_frame(), CONFIG)  # default pooling="partial"
        names = set(model.named_vars)
        assert {"beta_z", "beta_sigma"} <= names

    def test_logistic_saturation_samples_without_funnel(self):
        # Root cause of the §8 divergences was the Hill ridge (beta x slope x
        # kappa over-parameterize one curve), not the beta_sigma hierarchy:
        # divergences persisted even under complete pooling with Hill, but vanish
        # with single-parameter logistic saturation. This guards against a
        # regression to the Hill-level (~60%) divergence rate. Uses adequate
        # warmup so the assertion reflects geometry, not a short-tune artifact.
        cfg = MMMConfig(
            outcome="sales",
            media=["tv", "search"],
            controls=["price"],
            saturation_kind="logistic",
            pooling="partial",
        )
        idata = fit(
            _toy_frame(),
            cfg,
            draws=300,
            tune=600,
            chains=2,
            cores=2,
            random_seed=0,
            progressbar=False,
            target_accept=0.9,
        )
        n = int(idata.sample_stats["diverging"].size)
        n_div = int(idata.sample_stats["diverging"].to_numpy().sum())
        assert n_div / n < 0.15, f"divergence rate {n_div}/{n} too high — funnel regressed"

    def test_complete_pooling_beta_is_region_invariant(self):
        cfg = MMMConfig(
            outcome="sales",
            media=["tv", "search"],
            controls=["price"],
            saturation_kind="logistic",
            pooling="complete",
        )
        idata = fit(
            _toy_frame(),
            cfg,
            draws=10,
            tune=10,
            chains=1,
            cores=1,
            random_seed=0,
            progressbar=False,
            target_accept=0.9,
        )
        beta = idata.posterior["beta"].to_numpy()  # (chain, draw, region, channel)
        # every region shares the same coefficient within each draw
        assert np.allclose(beta[:, :, 0, :], beta[:, :, 1, :])


class TestLikelihood:
    """PLAN §1: configurable observation model (StudentT / per-region sigma)."""

    def test_normal_default_has_no_nu(self):
        model = build_model(_toy_frame(), CONFIG)
        assert "nu" not in set(model.named_vars)
        assert model.named_vars_to_dims.get("sigma", ()) == ()

    def test_student_t_adds_nu_and_keeps_likelihood(self):
        cfg = MMMConfig(
            outcome="sales",
            media=["tv", "search"],
            controls=["price"],
            saturation_kind="logistic",
            likelihood="student_t",
        )
        model = build_model(_toy_frame(), cfg)
        names = set(model.named_vars)
        assert {"nu", "nu_minus_two", "y"} <= names

    def test_sigma_by_region_has_region_dim(self):
        cfg = MMMConfig(
            outcome="sales",
            media=["tv", "search"],
            controls=["price"],
            saturation_kind="logistic",
            sigma_by_region=True,
        )
        model = build_model(_toy_frame(), cfg)
        assert model.named_vars_to_dims["sigma"] == ("region",)

    def test_invalid_likelihood_raises(self):
        cfg = MMMConfig(outcome="sales", media=["tv", "search"], likelihood="cauchy")
        with pytest.raises(ValueError, match="likelihood"):
            build_model(_toy_frame(), cfg)

    def test_student_t_sampling_completes(self):
        cfg = MMMConfig(
            outcome="sales",
            media=["tv", "search"],
            controls=["price"],
            saturation_kind="logistic",
            likelihood="student_t",
            sigma_by_region=True,
        )
        idata = fit(
            _toy_frame(),
            cfg,
            draws=20,
            tune=20,
            chains=1,
            cores=1,
            random_seed=0,
            progressbar=False,
            target_accept=0.9,
        )
        assert "nu" in idata.posterior.data_vars
        assert idata.posterior["sigma"].sizes["region"] == 2
        assert np.isfinite(idata.posterior["nu"].to_numpy()).all()


class TestTimeVaryingBaseline:
    """PLAN §3: shared in-model seasonal/trend baseline + persisted anchors."""

    def test_default_has_no_baseline_terms(self):
        model = build_model(_toy_frame(), CONFIG)
        names = set(model.named_vars)
        assert "season_beta" not in names
        assert "trend_beta" not in names
        assert "time_origin" not in names

    def test_seasonality_adds_fourier_block_and_anchors(self):
        cfg = MMMConfig(
            outcome="sales",
            media=["tv", "search"],
            controls=["price"],
            saturation_kind="logistic",
            seasonality_period=52,
            fourier_order=3,
        )
        model = build_model(_toy_frame(), cfg)
        names = set(model.named_vars)
        assert {"season_beta", "time_origin", "time_center"} <= names
        assert model.named_vars_to_dims["season_beta"] == ("fourier",)
        assert list(model.coords["fourier"]) == [
            "sin_1",
            "cos_1",
            "sin_2",
            "cos_2",
            "sin_3",
            "cos_3",
        ]

    def test_trend_adds_trend_beta_and_anchors(self):
        cfg = MMMConfig(
            outcome="sales",
            media=["tv", "search"],
            controls=["price"],
            saturation_kind="logistic",
            include_trend=True,
        )
        model = build_model(_toy_frame(), cfg)
        names = set(model.named_vars)
        assert {"trend_beta", "time_origin", "time_center"} <= names

    def test_invalid_seasonality_period_raises(self):
        cfg = MMMConfig(outcome="sales", media=["tv", "search"], seasonality_period=0)
        with pytest.raises(ValueError, match="seasonality_period"):
            build_model(_toy_frame(), cfg)

    def test_invalid_fourier_order_raises(self):
        cfg = MMMConfig(
            outcome="sales", media=["tv", "search"], seasonality_period=52, fourier_order=0
        )
        with pytest.raises(ValueError, match="fourier_order"):
            build_model(_toy_frame(), cfg)

    def test_seasonal_trend_sampling_completes(self):
        cfg = MMMConfig(
            outcome="sales",
            media=["tv", "search"],
            controls=["price"],
            saturation_kind="logistic",
            seasonality_period=52,
            fourier_order=2,
            include_trend=True,
        )
        idata = fit(
            _toy_frame(),
            cfg,
            draws=20,
            tune=20,
            chains=1,
            cores=1,
            random_seed=0,
            progressbar=False,
            target_accept=0.9,
        )
        assert "season_beta" in idata.posterior.data_vars
        assert "trend_beta" in idata.posterior.data_vars
        assert "time_origin" in idata.constant_data
        assert np.isfinite(idata.posterior["season_beta"].to_numpy()).all()


class TestContributionPrior:
    """An informative per-channel contribution share shifts the beta_mu prior."""

    def test_build_with_contribution_prior_succeeds(self):
        cfg = MMMConfig(
            outcome="sales",
            media=["tv", "search"],
            controls=["price"],
            saturation_kind="logistic",
            media_contribution_prior={"tv": 0.3, "search": 0.1},
        )
        model = build_model(_toy_frame(), cfg)
        assert "beta_mu" in set(model.named_vars)

    def test_invalid_contribution_prior_raises_on_build(self):
        cfg = MMMConfig(
            outcome="sales",
            media=["tv", "search"],
            media_contribution_prior={"radio": 0.2},  # unknown channel
        )
        with pytest.raises(ValueError, match="unknown channel"):
            build_model(_toy_frame(), cfg)


class TestPriorPredictiveCheck:
    """PLAN §8/§9: confirm the priors cover the observed data before fitting."""

    def test_reports_coverage_and_flags_well_specified_priors(self):
        out = prior_predictive_check(_toy_frame(), CONFIG, draws=200, random_seed=0)
        assert out["n_obs"] == _toy_frame().shape[0]
        assert 0.0 <= out["coverage"] <= 1.0
        assert 0.0 < out["hdi_prob"] < 1.0
        # The intercept/sigma priors adapt to the outcome's mean/sd, so a
        # well-formed frame's data sits inside the prior predictive envelope.
        assert out["covers_data"] is True

    def test_rejects_bad_hdi_prob(self):
        with pytest.raises(ValueError):
            prior_predictive_check(_toy_frame(), CONFIG, hdi_prob=1.5)


class TestFit:
    def test_sampling_completes_and_returns_inferencedata(self):
        import arviz as az

        idata = fit(
            _toy_frame(),
            CONFIG,
            draws=20,
            tune=20,
            chains=1,
            cores=1,
            random_seed=0,
            progressbar=False,
            target_accept=0.9,
        )
        assert isinstance(idata, az.InferenceData)
        assert "posterior" in idata.groups()
        beta = idata.posterior["beta"]
        assert beta.sizes["region"] == 2
        assert beta.sizes["channel"] == 2
        assert np.isfinite(beta.to_numpy()).all()

    def test_persists_media_scale_for_budget_optimization(self):
        # mmm.optimize relies on this constant_data to convert spend -> pressure.
        idata = fit(
            _toy_frame(),
            CONFIG,
            draws=10,
            tune=10,
            chains=1,
            cores=1,
            random_seed=0,
            progressbar=False,
            target_accept=0.9,
        )
        assert "constant_data" in idata.groups()
        scale = idata.constant_data["media_scale"]
        assert list(scale.coords["channel"].to_numpy()) == ["tv", "search"]
        assert np.all(scale.to_numpy() > 0)

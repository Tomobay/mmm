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

from mmm.model import MMMConfig, build_model, fit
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
                {"date": weeks, "region": region, "tv": tv, "search": search,
                 "price": price, "sales": sales}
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
            "intercept", "beta", "adstock_alpha", "sat_lam", "sigma", "y", "media_scale"
        ):
            assert expected in names

    def test_beta_has_region_and_channel_dims(self):
        model = build_model(_toy_frame(), CONFIG)
        assert model.named_vars_to_dims["beta"] == ("region", "channel")

    def test_hill_and_weibull_kinds_build(self):
        cfg = MMMConfig(
            outcome="sales", media=["tv", "search"], controls=["price"],
            adstock_kind="weibull", saturation_kind="hill",
        )
        model = build_model(_toy_frame(), cfg)
        names = set(model.named_vars)
        assert {"adstock_lam", "adstock_k", "hill_slope", "hill_kappa"} <= names


class TestFit:
    def test_sampling_completes_and_returns_inferencedata(self):
        import arviz as az

        idata = fit(
            _toy_frame(), CONFIG,
            draws=20, tune=20, chains=1, cores=1,
            random_seed=0, progressbar=False, target_accept=0.9,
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
            _toy_frame(), CONFIG,
            draws=10, tune=10, chains=1, cores=1,
            random_seed=0, progressbar=False, target_accept=0.9,
        )
        assert "constant_data" in idata.groups()
        scale = idata.constant_data["media_scale"]
        assert list(scale.coords["channel"].to_numpy()) == ["tv", "search"]
        assert np.all(scale.to_numpy() > 0)

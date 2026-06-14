"""Tests for the high-level MMM facade (mmm.api.MMM).

Most tests inject a small synthetic ``InferenceData`` so the delegation,
prediction, and optimization surface is exercised without sampling (not marked
``pymc``). One ``pymc``-marked smoke test fits a tiny real model end to end.
"""

from __future__ import annotations

import arviz as az
import numpy as np
import pandas as pd
import pytest

from mmm import MMM, MMMConfig


def _idata(
    *,
    regions: tuple[str, ...] = ("a", "b"),
    channels: tuple[str, ...] = ("tv", "digital"),
    seed: int = 0,
) -> az.InferenceData:
    rng = np.random.default_rng(seed)
    chains, draws = 2, 40
    n_r, n_c = len(regions), len(channels)
    return az.from_dict(
        posterior={
            "intercept": rng.normal(2.0, 0.1, size=(chains, draws, n_r)),
            "beta": np.abs(rng.normal(1.0, 0.1, size=(chains, draws, n_r, n_c))) + 0.5,
            "adstock_alpha": rng.uniform(0.2, 0.6, size=(chains, draws, n_c)),
            "sat_lam": np.abs(rng.normal(1.5, 0.1, size=(chains, draws, n_c))) + 0.5,
        },
        constant_data={"media_scale": np.ones(n_c)},
        coords={"region": list(regions), "channel": list(channels)},
        dims={
            "intercept": ["region"],
            "beta": ["region", "channel"],
            "adstock_alpha": ["channel"],
            "sat_lam": ["channel"],
            "media_scale": ["channel"],
        },
    )


def _frame(
    *,
    regions: tuple[str, ...] = ("a", "b"),
    channels: tuple[str, ...] = ("tv", "digital"),
    n_weeks: int = 12,
    spend: float = 1.0,
    seed: int = 0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-01-04", periods=n_weeks, freq="W-MON")
    rows = []
    for r in regions:
        for d in dates:
            row: dict[str, object] = {"date": d, "region": r}
            for c in channels:
                row[c] = float(spend * (1.0 + 0.1 * rng.standard_normal()))
            row["sales"] = float(1.0 + 0.05 * rng.standard_normal())
            rows.append(row)
    return pd.DataFrame(rows)


def _fitted(**kw: object) -> MMM:
    """An MMM with a synthetic posterior injected (no controls)."""
    mmm = MMM(outcome="sales", media=["tv", "digital"], **kw)  # type: ignore[arg-type]
    mmm.idata_ = _idata()
    mmm._train_frame = _frame()
    return mmm


class TestConstruction:
    def test_builds_config_from_kwargs(self):
        mmm = MMM(
            outcome="sales",
            media=["tv", "digital"],
            controls=["price"],
            saturation_kind="hill",
            pooling="complete",
        )
        assert isinstance(mmm.config, MMMConfig)
        assert mmm.config.outcome == "sales"
        assert mmm.config.media == ["tv", "digital"]
        assert mmm.config.controls == ["price"]
        assert mmm.config.saturation_kind == "hill"
        assert mmm.config.pooling == "complete"
        assert mmm.is_fitted is False

    def test_media_as_string_raises_when_config_built(self):
        # sklearn convention: __init__ stays pure; validation happens when the
        # config is materialized (so clone() never raises).
        mmm = MMM(outcome="sales", media="tv")
        with pytest.raises(ValueError, match="list of channel"):
            _ = mmm.config

    def test_constructor_args_stored_verbatim(self):
        mmm = MMM(outcome="sales", media=["tv"], controls=["price"])
        assert mmm.media == ["tv"]
        assert mmm.controls == ["price"]


class TestSklearnContract:
    def test_get_params_exposes_hyperparameters(self):
        mmm = MMM(outcome="sales", media=["tv", "digital"], saturation_kind="hill")
        params = mmm.get_params()
        assert params["outcome"] == "sales"
        assert params["media"] == ["tv", "digital"]
        assert params["saturation_kind"] == "hill"

    def test_set_params_updates_and_returns_self(self):
        mmm = MMM(outcome="sales", media=["tv"])
        assert mmm.set_params(pooling="complete", adstock_max_lag=8) is mmm
        assert mmm.config.pooling == "complete"
        assert mmm.config.adstock_max_lag == 8

    def test_clone_reproduces_params(self):
        from sklearn.base import clone

        mmm = MMM(outcome="sales", media=["tv", "digital"], controls=["price"])
        cloned = clone(mmm)
        assert cloned.get_params() == mmm.get_params()
        assert cloned.is_fitted is False

    def test_score_returns_r2(self):
        mmm = _fitted()
        frame = _frame()
        # y read from the outcome column by default; perfect prediction -> R²=1.
        frame = frame.copy()
        frame["sales"] = mmm.predict(frame)
        assert mmm.score(frame) == pytest.approx(1.0, abs=1e-9)


class TestRequiresFit:
    @pytest.mark.parametrize(
        "call",
        [
            lambda m: m.predict(),
            lambda m: m.response_curve("tv", np.linspace(0, 1, 5)),
            lambda m: m.marginal_roi("tv", 0.5),
            lambda m: m.optimize_budget(10.0),
            lambda m: m.posterior_predictive_check(),
        ],
    )
    def test_methods_raise_before_fit(self, call):
        mmm = MMM(outcome="sales", media=["tv", "digital"])
        with pytest.raises(RuntimeError, match="not fitted"):
            call(mmm)


class TestDelegation:
    def test_predict_returns_row_aligned_array(self):
        mmm = _fitted()
        frame = _frame()
        pred = mmm.predict(frame)
        assert pred.shape == (len(frame),)
        assert np.all(np.isfinite(pred))

    def test_predict_defaults_to_training_frame(self):
        mmm = _fitted()
        pred = mmm.predict()
        assert pred.shape == (len(mmm._train_frame),)

    def test_response_curve_columns(self):
        mmm = _fitted()
        out = mmm.response_curve("tv", np.linspace(0.0, 1.0, 8))
        assert list(out.columns) == ["spend", "mean", "hdi_low", "hdi_high"]
        assert len(out) == 8

    def test_marginal_roi_keys(self):
        mmm = _fitted()
        out = mmm.marginal_roi("digital", 0.5)
        assert {"channel", "at_spend", "mean", "hdi_low", "hdi_high"} <= set(out)

    def test_optimize_budget_allocates_total(self):
        mmm = _fitted()
        plan = mmm.optimize_budget(10.0)
        assert list(plan.columns) == [
            "channel",
            "spend",
            "expected_contribution",
            "marginal_roi",
        ]
        assert plan["spend"].sum() == pytest.approx(10.0, rel=1e-6)

    def test_optimize_budget_respects_bounds(self):
        mmm = _fitted()
        plan = mmm.optimize_budget(10.0, lower={"tv": 4.0}, upper={"digital": 3.0})
        spend = dict(zip(plan["channel"], plan["spend"], strict=True))
        assert spend["tv"] >= 4.0 - 1e-6
        assert spend["digital"] <= 3.0 + 1e-6

    def test_summary_reports_state(self):
        mmm = _fitted()
        summary = mmm.summary()
        assert summary["fitted"] is True
        assert summary["n_channels"] == 2
        assert summary["saturation_kind"] == "logistic"


class TestFitSmoke:
    @pytest.mark.pymc
    def test_fit_then_predict(self):
        frame = _frame(n_weeks=14)
        mmm = MMM(outcome="sales", media=["tv", "digital"])
        mmm.fit(frame, draws=40, tune=40, chains=1, random_seed=0, progressbar=False)
        assert mmm.is_fitted
        assert "beta" in mmm.idata_.posterior
        pred = mmm.predict()
        assert pred.shape == (len(frame),)
        assert np.all(np.isfinite(pred))

    @pytest.mark.pymc
    def test_run_pipeline_then_checks(self):
        frame = _frame(n_weeks=14)
        mmm = MMM(outcome="sales", media=["tv", "digital"])
        result = mmm.run(
            frame,
            draws=40,
            tune=40,
            chains=1,
            budget_total=10.0,
            require_convergence=False,  # tiny smoke won't converge; force allocation
            random_seed=0,
            progressbar=False,
        )
        assert mmm.is_fitted
        assert result.report["data"]["n_channels"] == 2
        # The pipeline already sampled the posterior predictive, so the facade
        # check is cheap and the idempotent sampler short-circuits.
        ppc = mmm.posterior_predictive_check()
        assert {"rmse", "r2", "coverage"} <= set(ppc)
        prior = mmm.prior_predictive_check(frame)
        assert "covers_data" in prior

"""End-to-end integration test: preprocess -> eda -> fit -> optimize.

Exercises the whole pipeline as one flow on a small hierarchical synthetic
panel (the same generator used by ``scripts/e2e_synthetic.py``, downsized for
speed). Marked ``pymc`` because it samples; it asserts the pipeline *runs and
produces well-formed, finite outputs at every stage* — not posterior values,
which are not pinned (per project policy).

The full-scale recovery run (47 regions, longer sampling) lives in the script.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

# Reuse the synthetic generator from the e2e script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from e2e_synthetic import generate_dummy_mmm  # noqa: E402

from mmm.eda import correlation_matrix, recommend_shrinkage, vif  # noqa: E402
from mmm.model import MMMConfig, build_model, fit, posterior_predictive_check  # noqa: E402
from mmm.optimize import BudgetConstraint, marginal_roi, optimize_budget  # noqa: E402
from mmm.preprocess import WeeklyConfig, build_model_frame, impute, to_weekly  # noqa: E402

pytestmark = pytest.mark.pymc


@pytest.fixture(scope="module")
def pipeline():
    """Run the full pipeline once and share the artifacts across assertions."""
    synth = generate_dummy_mmm(weeks=40, n_regions=3, n_channels=6, seed=7)
    wcfg = WeeklyConfig(sum_cols=(*synth.spend_cols, "sales"), mean_cols=("seasonal",))
    frame = build_model_frame(
        impute(to_weekly(synth.raw, wcfg), wcfg),
        outcome="sales",
        media=synth.spend_cols,
        controls=["seasonal"],
        config=wcfg,
    )
    vif_tbl = vif(frame, synth.spend_cols)
    cfg = MMMConfig(
        outcome="sales",
        media=synth.spend_cols,
        controls=["seasonal"],
        adstock_kind="geometric",
        saturation_kind="hill",
        adstock_max_lag=4,
        coef_shrinkage=recommend_shrinkage(vif_tbl),
    )
    idata = fit(
        frame, cfg, draws=30, tune=30, chains=1, cores=1,
        target_accept=0.9, random_seed=7, progressbar=False,
    )
    return synth, frame, cfg, idata


def test_preprocess_produces_balanced_nan_free_frame(pipeline):
    synth, frame, _, _ = pipeline
    assert frame.shape[0] == 40 * synth.n_regions  # balanced weeks x regions
    modeled = [*synth.spend_cols, "sales", "seasonal"]
    assert int(frame[modeled].isna().sum().sum()) == 0
    assert frame["region_idx"].nunique() == synth.n_regions


def test_eda_diagnostics_are_finite_and_well_formed(pipeline):
    synth, frame, _, _ = pipeline
    corr = correlation_matrix(frame, synth.spend_cols)
    assert corr.shape == (synth.n_channels, synth.n_channels)
    assert np.isfinite(corr.to_numpy()).all()
    vif_tbl = vif(frame, synth.spend_cols)
    assert (vif_tbl["vif"] >= 1.0).all()
    assert 0.0 < recommend_shrinkage(vif_tbl) <= 1.0


def test_fit_returns_finite_posterior_with_expected_dims(pipeline):
    synth, _, _, idata = pipeline
    assert "posterior" in idata.groups()
    beta = idata.posterior["beta"]
    assert beta.sizes["region"] == synth.n_regions
    assert beta.sizes["channel"] == synth.n_channels
    assert np.isfinite(beta.to_numpy()).all()
    # media_scale persisted for the downstream optimizer.
    assert "constant_data" in idata.groups()
    assert np.all(idata.constant_data["media_scale"].to_numpy() > 0)


def test_posterior_predictive_check_metrics(pipeline):
    import pymc as pm

    _, frame, cfg, idata = pipeline
    with build_model(frame, cfg):
        pm.sample_posterior_predictive(
            idata, random_seed=7, progressbar=False, extend_inferencedata=True
        )
    ppc = posterior_predictive_check(idata)
    assert ppc["n_obs"] == frame.shape[0]
    assert np.isfinite(ppc["rmse"]) and ppc["rmse"] >= 0.0
    assert 0.0 <= ppc["coverage"] <= 1.0


def test_budget_optimization_allocates_full_budget(pipeline):
    synth, frame, _, idata = pipeline
    total = float(frame.groupby("region")[synth.spend_cols].sum().sum(axis=1).mean())
    alloc = optimize_budget(idata, BudgetConstraint(total=total), region="region_0")
    assert list(alloc["channel"]) == synth.spend_cols
    assert alloc["spend"].sum() == pytest.approx(total, rel=1e-6)
    assert (alloc["spend"] >= 0).all()


def test_marginal_roi_has_uncertainty_band(pipeline):
    synth, frame, _, idata = pipeline
    at = float(frame[synth.spend_cols[0]].mean())
    roi = marginal_roi(idata, synth.spend_cols[0], at, region="region_0")
    assert roi["hdi_low"] <= roi["mean"] <= roi["hdi_high"]

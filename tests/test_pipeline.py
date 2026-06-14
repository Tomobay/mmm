"""Tests for the operational pipeline (PLAN §9).

The report assembly and artifact persistence are PyMC-free, so these run in the
fast (non-``pymc``) suite using a tiny arviz ``InferenceData`` built without
sampling. The ``run_pipeline`` orchestration itself is covered by the
``pymc``-marked end-to-end test.
"""

from __future__ import annotations

import json

import arviz as az
import numpy as np
import pandas as pd
import pytest

from mmm.model import MMMConfig
from mmm.pipeline import (
    PipelineResult,
    assemble_report,
    is_converged,
    report_to_markdown,
    save_artifacts,
)

CONFIG = MMMConfig(outcome="sales", media=["tv", "search"], controls=["price"])
PPC = {"n_obs": 120, "rmse": 0.41, "mean_residual": 0.0, "coverage": 0.93,
       "hdi_prob": 0.94, "r2": 0.78}


def _report(*, divergences: int = 0, max_rhat: float = 1.01, allocation=None) -> dict:
    return assemble_report(
        config=CONFIG, n_obs=120, n_regions=4, n_channels=2,
        n_samples=1000, divergences=divergences, max_rhat=max_rhat, min_ess=250.0,
        ppc=PPC, allocation=allocation, generated_at="2026-06-14T00:00:00+00:00",
    )


class TestIsConverged:
    def test_true_when_clean_and_low_rhat(self):
        assert is_converged(1.01, 0.0) is True

    def test_false_when_rhat_high(self):
        assert is_converged(1.2, 0.0) is False

    def test_false_when_divergent(self):
        assert is_converged(1.01, 0.05) is False

    def test_boundary_rhat_excluded(self):
        # exactly 1.1 must NOT pass (strict bar).
        assert is_converged(1.1, 0.0) is False


class TestAssembleReport:
    def test_is_json_serializable(self):
        json.dumps(_report())  # must not raise

    def test_records_data_and_convergence(self):
        r = _report()
        assert r["data"] == {"n_obs": 120, "n_regions": 4, "n_channels": 2}
        assert r["convergence"]["divergence_rate"] == 0.0
        assert r["convergence"]["converged"] is True

    def test_converged_false_when_rhat_high(self):
        assert _report(max_rhat=1.5)["convergence"]["converged"] is False

    def test_converged_false_when_divergences_present(self):
        # >=1% divergence rate fails the §8 acceptance bar.
        assert _report(divergences=50)["convergence"]["converged"] is False

    def test_allocation_serialized_as_records(self):
        alloc = pd.DataFrame(
            {"channel": ["tv", "search"], "spend": [60.0, 40.0],
             "expected_contribution": [1.2, 0.9], "marginal_roi": [1e-3, 2e-3]}
        )
        r = _report(allocation=alloc)
        assert r["budget_allocation"][0]["channel"] == "tv"
        assert len(r["budget_allocation"]) == 2

    def test_allocation_none_when_not_optimized(self):
        assert _report()["budget_allocation"] is None


class TestReportToMarkdown:
    def test_contains_core_sections(self):
        md = report_to_markdown(_report())
        for heading in ("# MMM Pipeline Report", "## Convergence", "## Posterior Predictive"):
            assert heading in md
        assert "converged" in md

    def test_renders_allocation_table_when_present(self):
        alloc = pd.DataFrame(
            {"channel": ["tv"], "spend": [100.0],
             "expected_contribution": [1.5], "marginal_roi": [1e-3]}
        )
        md = report_to_markdown(_report(allocation=alloc))
        assert "## Budget Allocation" in md
        assert "| tv |" in md


def _toy_idata() -> az.InferenceData:
    rng = np.random.default_rng(0)
    return az.from_dict(
        posterior={"beta": rng.lognormal(0.0, 0.2, size=(2, 50, 4, 2))},
        coords={"region": [f"r{i}" for i in range(4)], "channel": ["tv", "search"]},
        dims={"beta": ["region", "channel"]},
    )


class TestSaveArtifacts:
    def test_writes_three_artifacts(self, tmp_path):
        result = PipelineResult(idata=_toy_idata(), report=_report(), allocation=None)
        paths = save_artifacts(result, tmp_path)
        assert paths["inference"].exists()
        assert paths["report_json"].exists()
        assert paths["report_md"].exists()

    def test_report_json_roundtrips(self, tmp_path):
        result = PipelineResult(idata=_toy_idata(), report=_report(), allocation=None)
        paths = save_artifacts(result, tmp_path)
        loaded = json.loads(paths["report_json"].read_text(encoding="utf-8"))
        assert loaded["convergence"]["converged"] is True
        assert loaded["posterior_predictive"]["r2"] == pytest.approx(0.78)

    def test_inference_netcdf_reloads(self, tmp_path):
        result = PipelineResult(idata=_toy_idata(), report=_report(), allocation=None)
        paths = save_artifacts(result, tmp_path)
        reloaded = az.from_netcdf(str(paths["inference"]))
        assert "posterior" in reloaded.groups()
        assert reloaded.posterior["beta"].sizes["region"] == 4

    def test_creates_nested_output_dir(self, tmp_path):
        result = PipelineResult(idata=_toy_idata(), report=_report(), allocation=None)
        nested = tmp_path / "runs" / "2026-06-14"
        save_artifacts(result, nested)
        assert (nested / "report.md").exists()


@pytest.mark.pymc
class TestRunPipeline:
    """Orchestration smoke (samples) — fit -> PPC -> optimize -> persist."""

    @staticmethod
    def _frame():
        from mmm.preprocess import WeeklyConfig, build_model_frame

        rng = np.random.default_rng(0)
        weeks = pd.date_range("2023-01-02", periods=30, freq="W-MON")
        frames = []
        for region in ("east", "west"):
            tv = rng.gamma(2.0, 1.0, size=30)
            search = rng.gamma(2.0, 1.0, size=30)
            price = 100.0 + rng.normal(0.0, 1.0, size=30)
            signal = 2.0 * (1 - np.exp(-tv)) + 1.5 * (1 - np.exp(-search)) - 0.1 * (price - 100)
            sales = 5.0 + signal + rng.normal(0.0, 0.2, size=30)
            frames.append(pd.DataFrame({"date": weeks, "region": region, "tv": tv,
                                        "search": search, "price": price, "sales": sales}))
        wcfg = WeeklyConfig(sum_cols=("tv", "search", "sales"), mean_cols=("price",))
        return build_model_frame(
            pd.concat(frames, ignore_index=True),
            outcome="sales", media=["tv", "search"], controls=["price"], config=wcfg,
        )

    def test_runs_and_persists_artifacts(self, tmp_path):
        from mmm.pipeline import run_pipeline

        cfg = MMMConfig(outcome="sales", media=["tv", "search"], controls=["price"],
                        saturation_kind="logistic", pooling="partial")
        result = run_pipeline(
            self._frame(), cfg, draws=20, tune=20, chains=1, target_accept=0.9,
            random_seed=0, budget_total=50.0, budget_region="east",
            require_convergence=False, progressbar=False,
        )
        assert "convergence" in result.report
        assert result.report["data"]["n_regions"] == 2
        assert result.allocation is not None
        assert result.report["budget_allocation"] is not None

    def test_withholds_budget_when_not_converged(self, tmp_path):
        # Fail-closed: a tiny fit won't clear the bar, so no allocation is emitted.
        from mmm.pipeline import run_pipeline

        cfg = MMMConfig(outcome="sales", media=["tv", "search"], controls=["price"],
                        saturation_kind="logistic", pooling="partial")
        result = run_pipeline(
            self._frame(), cfg, draws=15, tune=15, chains=1, target_accept=0.9,
            random_seed=0, budget_total=50.0, budget_region="east",
            require_convergence=True, progressbar=False,
        )
        assert result.allocation is None
        assert result.report["budget_skipped_reason"] is not None
        paths = save_artifacts(result, tmp_path)
        assert all(p.exists() for p in paths.values())

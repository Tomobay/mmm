"""Reproducible train -> optimize pipeline and artifact persistence (PLAN §9).

This wires the library into one operational entry point:

    preprocess (caller) -> fit -> posterior-predictive check -> budget optimize
    -> persist (InferenceData + JSON/Markdown report)

so a scheduled job (cron / GitHub Actions ``schedule``) or a Docker ``CMD`` can
retrain and emit versioned artifacts. The report assembly and artifact writing
are deliberately PyMC-free so they unit-test without the sampler; only
``run_pipeline`` imports the heavy stack (lazily, per project convention).

Recommended convergent setting (PLAN §8): ``saturation_kind="logistic"`` — the
single-parameter saturation removes the Hill beta/slope/kappa ridge that drove
the divergences, so even partial pooling samples cleanly at scale.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from .model import MMMConfig

if TYPE_CHECKING:  # avoid importing the heavy stack at module load
    import arviz as az

__all__ = [
    "PipelineResult",
    "is_converged",
    "assemble_report",
    "report_to_markdown",
    "save_artifacts",
    "run_pipeline",
]

# PLAN §8 acceptance bar for trusting the posterior (and thus the allocation).
_RHAT_MAX = 1.1
_MAX_DIVERGENCE_RATE = 0.01


def is_converged(
    max_rhat: float,
    divergence_rate: float,
    *,
    rhat_max: float = _RHAT_MAX,
    max_divergence_rate: float = _MAX_DIVERGENCE_RATE,
) -> bool:
    """Whether the posterior clears the convergence bar (R-hat + divergence rate)."""
    return bool(max_rhat < rhat_max and divergence_rate < max_divergence_rate)


# Hyper-parameters whose convergence we summarize (the big deterministics — mu,
# intercept, beta — are skipped so the diagnostic stays cheap at many regions).
_DIAGNOSTIC_VARS = (
    "intercept_mu",
    "intercept_sigma",
    "beta_mu",
    "beta_sigma",
    "adstock_alpha",
    "adstock_lam",
    "adstock_k",
    "sat_lam",
    "hill_slope",
    "hill_kappa",
    "gamma",
    "sigma",
    "nu",
    "season_beta",
    "trend_beta",
)


@dataclass(frozen=True)
class PipelineResult:
    """Fitted artifacts from one pipeline run."""

    idata: az.InferenceData
    report: dict
    allocation: pd.DataFrame | None


def assemble_report(
    *,
    config: MMMConfig,
    n_obs: int,
    n_regions: int,
    n_channels: int,
    n_samples: int,
    divergences: int,
    max_rhat: float,
    min_ess: float,
    ppc: dict,
    allocation: pd.DataFrame | None,
    prior_check: dict | None = None,
    budget_skipped_reason: str | None = None,
    generated_at: str | None = None,
) -> dict:
    """Build a structured, JSON-serializable run report (no PyMC needed).

    ``converged`` flags the PLAN §8 acceptance bar (R-hat < 1.1 and a low
    divergence rate). ``budget_skipped_reason`` records why no allocation was
    produced (e.g. the posterior failed the bar), so a ``null`` allocation is
    never ambiguous between "not requested" and "withheld".
    """
    div_rate = divergences / n_samples if n_samples else float("nan")
    report = {
        "generated_at": generated_at or datetime.now(UTC).isoformat(timespec="seconds"),
        "config": asdict(config),
        "data": {"n_obs": n_obs, "n_regions": n_regions, "n_channels": n_channels},
        "convergence": {
            "n_samples": n_samples,
            "divergences": divergences,
            "divergence_rate": div_rate,
            "max_rhat": max_rhat,
            "min_ess_bulk": min_ess,
            "converged": is_converged(max_rhat, div_rate),
        },
        "prior_predictive_check": prior_check,
        "posterior_predictive": ppc,
        "budget_allocation": (
            allocation.to_dict(orient="records") if allocation is not None else None
        ),
        "budget_skipped_reason": budget_skipped_reason,
    }
    return report


def report_to_markdown(report: dict) -> str:
    """Render the report dict as a human-readable Markdown summary."""
    conv = report["convergence"]
    ppc = report["posterior_predictive"]
    data = report["data"]
    cfg = report.get("config", {})
    likelihood = cfg.get("likelihood", "normal")
    residual = f"{likelihood}" + (", per-region σ" if cfg.get("sigma_by_region") else ", shared σ")
    verdict = "✅ converged" if conv["converged"] else "⚠️ check diagnostics"
    lines = [
        "# MMM Pipeline Report",
        f"**Generated**: {report['generated_at']}",
        "",
        "## Data",
        f"- observations: {data['n_obs']:,}",
        f"- regions: {data['n_regions']}  channels: {data['n_channels']}",
        f"- likelihood: {residual}",
        "",
        "## Convergence",
        f"- verdict: {verdict}",
        f"- divergences: {conv['divergences']}/{conv['n_samples']} ({conv['divergence_rate']:.1%})",
        f"- max R-hat: {conv['max_rhat']:.3f}   min ESS(bulk): {conv['min_ess_bulk']:.0f}",
        "",
        "## Posterior Predictive Fit",
        f"- r2: {ppc.get('r2', float('nan')):.3f}   rmse: {ppc.get('rmse', float('nan')):.3f}",
        f"- coverage@{ppc.get('hdi_prob', 0.94):.0%}: {ppc.get('coverage', float('nan')):.1%}",
    ]
    prior = report.get("prior_predictive_check")
    if prior:
        ok = "✅" if prior.get("covers_data") else "⚠️ priors miss data"
        lines += [
            "",
            "## Prior Predictive Check",
            f"- coverage: {prior.get('coverage', float('nan')):.1%}  {ok}",
        ]
    alloc = report.get("budget_allocation")
    if alloc:
        lines += [
            "",
            "## Budget Allocation",
            "",
            "| channel | spend | contribution | marginal ROI |",
            "|---|---:|---:|---:|",
        ]
        for row in alloc:
            lines.append(
                f"| {row['channel']} | {row['spend']:,.0f} | "
                f"{row['expected_contribution']:.3f} | {row['marginal_roi']:.2e} |"
            )
    return "\n".join(lines) + "\n"


def save_artifacts(result: PipelineResult, outdir: str | Path) -> dict[str, Path]:
    """Persist InferenceData (NetCDF) + JSON/Markdown report to ``outdir``.

    Returns the written paths. The InferenceData is the source of truth (full
    posterior); the JSON is machine-readable; the Markdown is for humans.
    """
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "inference": out / "inference.nc",
        "report_json": out / "report.json",
        "report_md": out / "report.md",
    }
    result.idata.to_netcdf(str(paths["inference"]))
    paths["report_json"].write_text(json.dumps(result.report, indent=2), encoding="utf-8")
    paths["report_md"].write_text(report_to_markdown(result.report), encoding="utf-8")
    return paths


def run_pipeline(
    frame: pd.DataFrame,
    config: MMMConfig,
    *,
    draws: int = 500,
    tune: int = 1000,
    chains: int = 2,
    target_accept: float = 0.95,
    random_seed: int | None = None,
    budget_total: float | None = None,
    budget_region: str | None = None,
    require_convergence: bool = True,
    prior_check: bool = True,
    progressbar: bool = False,
) -> PipelineResult:
    """Fit, run a posterior-predictive check, and optionally optimize budget.

    ``frame`` must already be a balanced, NaN-free model frame (run
    ``preprocess.build_model_frame`` first). Returns a :class:`PipelineResult`;
    persist it with :func:`save_artifacts`.

    Fail-closed: when ``budget_total`` is set but the posterior misses the
    convergence bar, budget optimization is withheld (a misleading allocation
    from an untrustworthy posterior is worse than none). Set
    ``require_convergence=False`` to force it anyway (e.g. smoke tests).
    """
    from typing import Any, cast

    import arviz as az
    import pymc as pm

    from .model import build_model, fit, posterior_predictive_check, prior_predictive_check
    from .optimize import BudgetConstraint, optimize_budget

    prior_check_result = (
        prior_predictive_check(frame, config, random_seed=random_seed) if prior_check else None
    )

    idata = fit(
        frame,
        config,
        draws=draws,
        tune=tune,
        chains=chains,
        cores=chains,
        target_accept=target_accept,
        random_seed=random_seed,
        progressbar=progressbar,
    )

    # InferenceData groups are dynamic attributes the arviz stubs don't expose.
    groups = cast(Any, idata)
    diverging = groups.sample_stats["diverging"]
    divergences = int(diverging.to_numpy().sum())
    n_samples = int(diverging.size)
    present = [v for v in _DIAGNOSTIC_VARS if v in groups.posterior.data_vars]
    summ = az.summary(idata, var_names=present)
    max_rhat = float(summ["r_hat"].max())
    min_ess = float(summ["ess_bulk"].min())

    with build_model(frame, config):
        pm.sample_posterior_predictive(
            idata, random_seed=random_seed, progressbar=progressbar, extend_inferencedata=True
        )
    ppc = posterior_predictive_check(idata)

    allocation = None
    budget_skipped_reason = None
    if budget_total is not None:
        div_rate = divergences / n_samples if n_samples else float("nan")
        if require_convergence and not is_converged(max_rhat, div_rate):
            budget_skipped_reason = (
                f"posterior failed convergence bar (max_rhat={max_rhat:.3f}, "
                f"divergence_rate={div_rate:.3f}); allocation withheld"
            )
        else:
            allocation = optimize_budget(
                idata, BudgetConstraint(total=budget_total), region=budget_region
            )

    report = assemble_report(
        config=config,
        n_obs=frame.shape[0],
        n_regions=int(frame[config.region_col].nunique()),
        n_channels=len(config.media),
        n_samples=n_samples,
        divergences=divergences,
        max_rhat=max_rhat,
        min_ess=min_ess,
        ppc=ppc,
        allocation=allocation,
        prior_check=prior_check_result,
        budget_skipped_reason=budget_skipped_reason,
    )
    return PipelineResult(idata=idata, report=report, allocation=allocation)

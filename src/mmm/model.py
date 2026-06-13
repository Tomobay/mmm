"""Hierarchical Bayesian MMM built on PyMC / pymc-marketing.

Design (per the implementation plan):
    - regional partial pooling: channel coefficients are drawn from a shared
      hyper-prior, so sparse regions borrow strength from the pool
    - per-channel carryover up to ~4 weeks via geometric/Weibull adstock
    - saturation via Hill / logistic
    - hierarchical L2 (ridge-equivalent) shrinkage encoded as the prior scale on
      the channel coefficients — strong collinearity is controlled by tightening
      this hyper-prior rather than dropping variables blindly

Model selection (LOO-CV / WAIC / posterior predictive checks) lives in the
companion functions so lag length and transform family can be compared.

This module intentionally imports PyMC lazily inside functions so that the
lightweight transform layer and its tests do not require the full PyMC stack.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

__all__ = ["MMMConfig", "build_model", "fit", "loo_compare", "posterior_predictive_check"]


@dataclass(frozen=True)
class MMMConfig:
    """Specification for one MMM fit."""

    outcome: str
    media: list[str]
    controls: list[str] = field(default_factory=list)
    region_col: str = "region"
    date_col: str = "date"
    adstock_max_lag: int = 4
    adstock_kind: str = "geometric"  # "geometric" | "weibull"
    saturation_kind: str = "hill"  # "hill" | "logistic"
    # Hyper-prior scale for the hierarchical L2 shrinkage on channel betas.
    coef_shrinkage: float = 1.0


def build_model(df: pd.DataFrame, config: MMMConfig):
    """Construct (but do not sample) the PyMC model.

    Returns a ``pymc.Model``. Regional partial pooling is implemented with a
    non-centered hierarchy on the per-channel coefficients.
    """
    raise NotImplementedError("TODO: PyMC hierarchical model w/ adstock+saturation")


def fit(df: pd.DataFrame, config: MMMConfig, **sample_kwargs):
    """Build and sample the model; returns an ``arviz.InferenceData``."""
    raise NotImplementedError("TODO: pm.sample with sensible NUTS defaults")


def loo_compare(idatas: dict[str, object]) -> pd.DataFrame:
    """Compare candidate fits by LOO-CV / WAIC (arviz.compare)."""
    raise NotImplementedError("TODO: az.compare for lag-length / transform selection")


def posterior_predictive_check(idata) -> dict:
    """Summarize posterior predictive fit (e.g. coverage, R2, residual stats)."""
    raise NotImplementedError("TODO: az.plot_ppc-style summary metrics")

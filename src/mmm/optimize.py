"""Budget optimization from the MMM posterior.

Once the model is fit, we simulate the response to alternative budget
allocations *propagating posterior uncertainty* (not just point estimates), and
report ROI and marginal ROI per channel.

Two entry points:
    - ``response_curve``: expected outcome vs. spend for one channel
    - ``optimize_budget``: allocate a fixed total budget across channels to
      maximize expected outcome (equalize marginal ROI at the optimum)
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

__all__ = ["BudgetConstraint", "response_curve", "marginal_roi", "optimize_budget"]


@dataclass(frozen=True)
class BudgetConstraint:
    """Constraints for the allocation problem."""

    total: float
    lower: dict[str, float] | None = None  # per-channel min spend
    upper: dict[str, float] | None = None  # per-channel max spend


def response_curve(idata, channel: str, grid) -> pd.DataFrame:
    """Posterior expected outcome across a grid of spend levels for a channel.

    Returns ``[spend, mean, hdi_low, hdi_high]`` so uncertainty is visible.
    """
    raise NotImplementedError("TODO: push grid through adstock+saturation+posterior")


def marginal_roi(idata, channel: str, at_spend: float) -> dict:
    """Marginal ROI (d outcome / d spend) at a given spend level, with HDI."""
    raise NotImplementedError("TODO: finite-difference on the response curve")


def optimize_budget(idata, constraint: BudgetConstraint) -> pd.DataFrame:
    """Allocate ``constraint.total`` across channels to maximize expected outcome.

    Uses the posterior-mean response curves under the constraint set; returns
    ``[channel, spend, expected_contribution, marginal_roi]``.
    """
    raise NotImplementedError("TODO: constrained optimization (e.g. scipy SLSQP)")

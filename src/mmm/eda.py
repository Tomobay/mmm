"""Exploratory data analysis helpers for MMM.

Diagnostics that inform model specification:
    - correlation matrix between media channels (collinearity screening)
    - variance inflation factor (VIF) per channel
    - cross-correlation function (CCF) between each channel and the outcome,
      used to read off a sensible lag / carryover length

These return data (DataFrame / arrays) rather than drawing, so they are easy to
test and to reuse from notebooks. Plotting wrappers are kept thin.
"""

from __future__ import annotations

import pandas as pd

__all__ = ["correlation_matrix", "vif", "ccf_lags"]


def correlation_matrix(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Pearson correlation matrix for the given columns."""
    raise NotImplementedError("TODO: return df[columns].corr()")


def vif(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Variance inflation factor per column.

    Returns a frame with columns ``[feature, vif]``. VIF > 10 (or > 5 strict)
    flags multicollinearity that hurts identifiability — feed this into the
    regularization / variable-reduction decision.
    """
    raise NotImplementedError("TODO: statsmodels variance_inflation_factor")


def ccf_lags(
    outcome: pd.Series,
    channel: pd.Series,
    max_lag: int = 8,
) -> pd.DataFrame:
    """Cross-correlation of a channel against the outcome over 0..max_lag.

    Returns ``[lag, ccf]``; the lag with peak |ccf| is a starting guess for the
    adstock carryover length of that channel.
    """
    raise NotImplementedError("TODO: statsmodels.tsa.stattools.ccf over lags")

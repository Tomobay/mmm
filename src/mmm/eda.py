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

import numpy as np
import pandas as pd

__all__ = ["correlation_matrix", "vif", "ccf_lags"]


def correlation_matrix(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Pearson correlation matrix for the given columns."""
    return df[columns].corr()


def vif(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Variance inflation factor per column.

    Returns a frame with columns ``[feature, vif]``. VIF > 10 (or > 5 strict)
    flags multicollinearity that hurts identifiability — feed this into the
    regularization / variable-reduction decision.
    """
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    if len(columns) < 2:
        raise ValueError("VIF requires at least two columns")

    # Prepend a constant so the intercept is not absorbed into the VIFs.
    design = np.column_stack([np.ones(len(df)), df[columns].to_numpy(dtype=float)])
    vifs = [variance_inflation_factor(design, i) for i in range(1, design.shape[1])]
    return pd.DataFrame({"feature": columns, "vif": vifs})


def ccf_lags(
    outcome: pd.Series,
    channel: pd.Series,
    max_lag: int = 8,
) -> pd.DataFrame:
    """Cross-correlation of a channel against the outcome over 0..max_lag.

    For each lag ``k`` this is the Pearson correlation between ``outcome[t]`` and
    ``channel[t - k]`` (the channel *leading* the outcome). Returns ``[lag, ccf]``;
    the lag with peak ``|ccf|`` is a starting guess for that channel's adstock
    carryover length.
    """
    if max_lag < 0:
        raise ValueError("max_lag must be non-negative")

    y = np.asarray(outcome, dtype=float)
    x = np.asarray(channel, dtype=float)
    if y.shape != x.shape:
        raise ValueError("outcome and channel must have the same length")
    if y.size <= max_lag + 1:
        raise ValueError("series too short for the requested max_lag")

    lags = list(range(max_lag + 1))
    ccfs: list[float] = []
    for k in lags:
        y_k = y[k:]
        x_k = x[: x.size - k] if k > 0 else x
        ccfs.append(float(np.corrcoef(y_k, x_k)[0, 1]))

    return pd.DataFrame({"lag": lags, "ccf": ccfs})

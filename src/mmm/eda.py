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

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "correlation_matrix",
    "vif",
    "ccf_lags",
    "recommend_shrinkage",
    "drop_collinear",
    "group_collinear",
    "principal_components",
    "DropResult",
    "PCAResult",
]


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


# --------------------------------------------------------------------------- #
# Regularization & identifiability (PLAN §4)
# --------------------------------------------------------------------------- #


def recommend_shrinkage(
    vif_table: pd.DataFrame,
    *,
    base_scale: float = 1.0,
    vif_target: float = 5.0,
) -> float:
    """Recommend a hierarchical-L2 prior scale from VIF diagnostics.

    Guideline: the worse the collinearity (higher max VIF), the tighter the
    prior on the channel coefficients should be. With ``max_vif <= vif_target``
    the default ``base_scale`` is kept; above that it shrinks inversely with the
    VIF (e.g. ``max_vif = 2*vif_target`` halves the scale). Feed the result into
    ``MMMConfig.coef_shrinkage``.
    """
    if base_scale <= 0:
        raise ValueError("base_scale must be positive")
    if vif_target <= 0:
        raise ValueError("vif_target must be positive")
    if "vif" not in vif_table.columns:
        raise ValueError("vif_table must have a 'vif' column (output of vif())")

    max_vif = float(vif_table["vif"].max())
    return base_scale * min(1.0, vif_target / max(max_vif, vif_target))


@dataclass(frozen=True)
class DropResult:
    """Outcome of greedy collinearity reduction."""

    kept: tuple[str, ...]
    log: pd.DataFrame  # columns: [dropped, vif] in drop order


def drop_collinear(
    df: pd.DataFrame,
    columns: list[str],
    *,
    threshold: float = 10.0,
) -> DropResult:
    """Greedily drop the highest-VIF column until all VIFs fall below ``threshold``.

    Recomputes VIF after each removal (VIF is conditional on the retained set).
    Stops when the worst VIF is acceptable or only two columns remain.
    """
    if len(columns) < 2:
        raise ValueError("drop_collinear requires at least two columns")
    if threshold <= 1.0:
        raise ValueError("threshold must be > 1")

    kept = list(columns)
    dropped: list[str] = []
    vifs: list[float] = []
    while len(kept) > 2:
        current = vif(df, kept).set_index("feature")["vif"]
        worst_feature = str(current.idxmax())
        worst_vif = float(current.max())
        if worst_vif <= threshold:
            break
        kept.remove(worst_feature)
        dropped.append(worst_feature)
        vifs.append(worst_vif)

    log = pd.DataFrame({"dropped": dropped, "vif": vifs})
    return DropResult(kept=tuple(kept), log=log)


def group_collinear(
    df: pd.DataFrame,
    columns: list[str],
    *,
    threshold: float = 0.8,
) -> list[list[str]]:
    """Cluster columns into groups linked by ``|correlation| >= threshold``.

    Connected components over the thresholded absolute-correlation graph;
    independent columns come back as singletons. Use a group's members as
    candidates for aggregation (sum / index) before modeling.
    """
    if len(columns) < 1:
        raise ValueError("group_collinear requires at least one column")
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be in (0, 1]")

    corr = df[columns].corr().abs().to_numpy()
    n = len(columns)
    seen: set[int] = set()
    groups: list[list[str]] = []
    for i in range(n):
        if i in seen:
            continue
        stack = [i]
        component: list[int] = []
        seen.add(i)
        while stack:
            node = stack.pop()
            component.append(node)
            for j in range(n):
                if j not in seen and node != j and corr[node, j] >= threshold:
                    seen.add(j)
                    stack.append(j)
        groups.append([columns[k] for k in sorted(component)])
    return groups


@dataclass(frozen=True)
class PCAResult:
    """Principal components of the (standardized) design columns."""

    scores: pd.DataFrame  # observation x component (PC1..)
    explained_variance_ratio: np.ndarray  # descending, sums to 1
    loadings: pd.DataFrame  # column x component


def principal_components(
    df: pd.DataFrame,
    columns: list[str],
    *,
    n_components: int | None = None,
    standardize: bool = True,
) -> PCAResult:
    """PCA via SVD (pure numpy) for decorrelating collinear channels.

    Columns are centered (and, by default, scaled to unit variance) before the
    SVD so no single high-variance channel dominates. Returns component scores,
    the descending explained-variance ratio, and the loadings.
    """
    if len(columns) < 2:
        raise ValueError("principal_components requires at least two columns")

    x = df[columns].to_numpy(dtype=float)
    x = x - x.mean(axis=0, keepdims=True)
    if standardize:
        std = x.std(axis=0, keepdims=True)
        x = x / np.where(std == 0.0, 1.0, std)

    u, s, vt = np.linalg.svd(x, full_matrices=False)
    explained = s**2
    evr = explained / explained.sum()

    k = len(columns) if n_components is None else n_components
    if not 1 <= k <= len(columns):
        raise ValueError(f"n_components must be in [1, {len(columns)}]")

    names = [f"PC{i + 1}" for i in range(k)]
    scores = pd.DataFrame((u[:, :k] * s[:k]), index=df.index, columns=names)
    loadings = pd.DataFrame(vt[:k].T, index=columns, columns=names)
    return PCAResult(scores=scores, explained_variance_ratio=evr[:k], loadings=loadings)

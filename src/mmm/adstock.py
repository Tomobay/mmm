"""Adstock (carryover) transforms for marketing mix modeling.

Adstock models the lagged / decayed effect of media spend over time.
All functions here are pure ``numpy`` implementations so they can be unit
tested without a PyMC backend. The same parameterizations are available as
tensor ops in :mod:`pymc_marketing` for use inside the Bayesian model.

Conventions
-----------
- Input ``x`` is a 1-D array of per-period spend, ordered oldest -> newest.
- ``l_max`` is the maximum carryover length in periods (e.g. 4 weeks).
- ``normalize=True`` makes the transform preserve total volume (the weights
  sum to 1), which keeps the response coefficient interpretable as the total
  effect of a unit of spend.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "geometric_adstock",
    "weibull_adstock",
    "fir_adstock",
]


def _as_1d_float(x: NDArray) -> NDArray[np.float64]:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"x must be 1-D, got shape {arr.shape}")
    return arr


def _convolve_weights(x: NDArray[np.float64], weights: NDArray[np.float64]) -> NDArray[np.float64]:
    """Apply a causal FIR filter: y[t] = sum_k weights[k] * x[t-k]."""
    n = x.shape[0]
    out = np.zeros(n, dtype=np.float64)
    for k, w in enumerate(weights):
        if w == 0.0:
            continue
        out[k:] += w * x[: n - k]
    return out


def geometric_adstock(
    x: NDArray,
    alpha: float,
    l_max: int = 4,
    normalize: bool = True,
) -> NDArray[np.float64]:
    """Geometric (exponential) decay adstock.

    weight[k] = alpha ** k for k in 0..l_max-1.

    Parameters
    ----------
    x : array-like
        Per-period spend, oldest first.
    alpha : float
        Retention rate in [0, 1). Higher = slower decay / longer carryover.
    l_max : int
        Number of lag periods to include.
    normalize : bool
        Normalize weights to sum to 1.
    """
    if not 0.0 <= alpha < 1.0:
        raise ValueError(f"alpha must be in [0, 1), got {alpha}")
    if l_max < 1:
        raise ValueError(f"l_max must be >= 1, got {l_max}")
    x = _as_1d_float(x)
    weights = alpha ** np.arange(l_max, dtype=np.float64)
    if normalize:
        weights = weights / weights.sum()
    return _convolve_weights(x, weights)


def weibull_adstock(
    x: NDArray,
    shape: float,
    scale: float,
    l_max: int = 8,
    normalize: bool = True,
) -> NDArray[np.float64]:
    """Weibull-PDF adstock matching ``pymc_marketing``'s default PDF variant.

    The library model path rescales the raw Weibull pdf weights with a min-max
    normalization before the optional sum-to-one normalization. Keeping the
    pure-numpy implementation numerically aligned with that behavior is
    required for model/predict parity.
    """
    if shape <= 0 or scale <= 0:
        raise ValueError("shape and scale must be > 0")
    if l_max < 1:
        raise ValueError(f"l_max must be >= 1, got {l_max}")
    x = _as_1d_float(x)
    k = np.arange(1, l_max + 1, dtype=np.float64)
    weights = (shape / scale) * (k / scale) ** (shape - 1.0) * np.exp(-((k / scale) ** shape))
    w_min = weights.min()
    w_max = weights.max()
    if w_max > w_min:
        weights = (weights - w_min) / (w_max - w_min)
    if normalize:
        total = weights.sum()
        if total > 0:
            weights = weights / total
    return _convolve_weights(x, weights)


def fir_adstock(
    x: NDArray,
    weights: NDArray,
    normalize: bool = False,
) -> NDArray[np.float64]:
    """General finite-impulse-response adstock with explicit weights.

    Use this when lag weights come from cross-correlation (CCF) analysis
    rather than a parametric decay family.

    Parameters
    ----------
    x : array-like
        Per-period spend, oldest first.
    weights : array-like
        Lag weights ``[w0, w1, ...]`` applied to ``[x_t, x_{t-1}, ...]``.
    normalize : bool
        Normalize weights to sum to 1.
    """
    x = _as_1d_float(x)
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1 or w.size == 0:
        raise ValueError("weights must be a non-empty 1-D array")
    if np.any(w < 0):
        raise ValueError("weights must be non-negative")
    if normalize:
        total = w.sum()
        if total > 0:
            w = w / total
    return _convolve_weights(x, w)

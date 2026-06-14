"""Saturation (diminishing returns) transforms for marketing mix modeling.

Saturation captures the non-linear response of an outcome (sales, conversions)
to media pressure: each additional unit of (adstocked) spend yields less
incremental effect. Pure ``numpy`` implementations for unit testing; mirror the
tensor ops available in :mod:`pymc_marketing`.

All functions are monotonically non-decreasing in ``x`` for non-negative input.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "hill_saturation",
    "logistic_saturation",
    "log_saturation",
    "power_saturation",
]


def _as_float(x: NDArray) -> NDArray[np.float64]:
    arr = np.asarray(x, dtype=np.float64)
    if np.any(arr < 0):
        raise ValueError("saturation input must be non-negative")
    return arr


def hill_saturation(
    x: NDArray,
    half_saturation: float,
    slope: float = 1.0,
) -> NDArray[np.float64]:
    """Hill function, bounded in [0, 1).

    f(x) = x**s / (x**s + half_saturation**s)

    Parameters
    ----------
    x : array-like
        Non-negative media pressure (typically post-adstock).
    half_saturation : float
        Value of ``x`` at which the response reaches 0.5. Must be > 0.
    slope : float
        Hill coefficient ``s``; larger = sharper S-curve. Must be > 0.
    """
    if half_saturation <= 0:
        raise ValueError("half_saturation must be > 0")
    if slope <= 0:
        raise ValueError("slope must be > 0")
    x = _as_float(x)
    xs = np.power(x, slope)
    return xs / (xs + half_saturation**slope)


def logistic_saturation(x: NDArray, lam: float) -> NDArray[np.float64]:
    """Logistic saturation as used in pymc-marketing, bounded in [0, 1).

    f(x) = (1 - exp(-lam * x)) / (1 + exp(-lam * x))

    Parameters
    ----------
    lam : float
        Saturation rate ``> 0``; larger = saturates faster.
    """
    if lam <= 0:
        raise ValueError("lam must be > 0")
    x = _as_float(x)
    return (1.0 - np.exp(-lam * x)) / (1.0 + np.exp(-lam * x))


def log_saturation(x: NDArray, beta: float = 1.0) -> NDArray[np.float64]:
    """Logarithmic saturation: f(x) = beta * log(1 + x).

    Unbounded but concave; cheap and robust when curvature is mild.
    """
    if beta <= 0:
        raise ValueError("beta must be > 0")
    x = _as_float(x)
    return beta * np.log1p(x)


def power_saturation(x: NDArray, exponent: float) -> NDArray[np.float64]:
    """Power saturation: f(x) = x ** exponent.

    With ``0 < exponent < 1`` this gives diminishing returns.
    """
    if not 0.0 < exponent <= 1.0:
        raise ValueError("exponent must be in (0, 1]")
    x = _as_float(x)
    return np.power(x, exponent)

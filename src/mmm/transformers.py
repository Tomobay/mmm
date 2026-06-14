"""scikit-learn-compatible transformer wrappers for the MMM transform layer.

These thin classes wrap the pure-numpy adstock / saturation functions
(:mod:`mmm.adstock`, :mod:`mmm.saturation`) in the scikit-learn estimator
contract so they interoperate with :class:`sklearn.pipeline.Pipeline`,
:func:`sklearn.base.clone`, ``get_params`` / ``set_params``, and grid search::

    from sklearn.pipeline import Pipeline
    from mmm.transformers import GeometricAdstock, LogisticSaturation

    pipe = Pipeline([
        ("adstock", GeometricAdstock(alpha=0.5, l_max=4)),
        ("saturation", LogisticSaturation(lam=1.0)),
    ])
    pressure = pipe.fit_transform(spend)  # spend: (n_weeks, n_channels)

Input ``X`` is a 2-D array shaped ``(n_timesteps, n_channels)`` (sklearn's
``(n_samples, n_features)``); each channel column is transformed independently
and, oldest period first. Shape parameters may be a scalar (shared across
channels) or a per-channel array of length ``n_channels``.

The actual numerics live in the pure functions and stay PyMC-free; these
wrappers only add the sklearn plumbing and per-column broadcasting.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_array, check_is_fitted

from .adstock import fir_adstock, geometric_adstock, weibull_adstock
from .saturation import (
    hill_saturation,
    log_saturation,
    logistic_saturation,
    power_saturation,
)

__all__ = [
    "GeometricAdstock",
    "WeibullAdstock",
    "FIRAdstock",
    "HillSaturation",
    "LogisticSaturation",
    "LogSaturation",
    "PowerSaturation",
]


def _broadcast(value: Any, n: int, name: str) -> NDArray[np.float64]:
    """Resolve a scalar-or-per-channel parameter to a length-``n`` array."""
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        return np.full(n, float(arr))
    if arr.shape != (n,):
        raise ValueError(
            f"{name} must be a scalar or length-{n} array (one per channel), "
            f"got shape {arr.shape}"
        )
    return arr


class _Columnwise(BaseEstimator, TransformerMixin):
    """Base class: validate, remember the feature count, transform column-wise."""

    def fit(self, X: Any, y: Any = None) -> _Columnwise:
        X = check_array(X, ensure_2d=True)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: Any) -> NDArray[np.float64]:
        check_is_fitted(self)
        X = check_array(X, ensure_2d=True)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, but this transformer was fit on "
                f"{self.n_features_in_}"
            )
        return self._transform(X)

    def _transform(self, X: NDArray[np.float64]) -> NDArray[np.float64]:  # pragma: no cover
        raise NotImplementedError


class GeometricAdstock(_Columnwise):
    """Geometric (exponential) decay adstock; see :func:`mmm.adstock.geometric_adstock`."""

    def __init__(self, alpha: Any = 0.5, l_max: int = 4, normalize: bool = True) -> None:
        self.alpha = alpha
        self.l_max = l_max
        self.normalize = normalize

    def _transform(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        alphas = _broadcast(self.alpha, X.shape[1], "alpha")
        cols = [
            geometric_adstock(X[:, j], alpha=float(alphas[j]), l_max=self.l_max,
                              normalize=self.normalize)
            for j in range(X.shape[1])
        ]
        return np.column_stack(cols)


class WeibullAdstock(_Columnwise):
    """Weibull-PDF adstock (delayed peak); see :func:`mmm.adstock.weibull_adstock`."""

    def __init__(
        self, shape: Any = 2.0, scale: Any = 2.0, l_max: int = 8, normalize: bool = True
    ) -> None:
        self.shape = shape
        self.scale = scale
        self.l_max = l_max
        self.normalize = normalize

    def _transform(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        shapes = _broadcast(self.shape, X.shape[1], "shape")
        scales = _broadcast(self.scale, X.shape[1], "scale")
        cols = [
            weibull_adstock(X[:, j], shape=float(shapes[j]), scale=float(scales[j]),
                            l_max=self.l_max, normalize=self.normalize)
            for j in range(X.shape[1])
        ]
        return np.column_stack(cols)


class FIRAdstock(_Columnwise):
    """Finite-impulse-response adstock with explicit lag weights (shared across channels)."""

    def __init__(self, weights: Any = (1.0,), normalize: bool = False) -> None:
        self.weights = weights
        self.normalize = normalize

    def _transform(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        cols = [
            fir_adstock(X[:, j], weights=self.weights, normalize=self.normalize)
            for j in range(X.shape[1])
        ]
        return np.column_stack(cols)


class HillSaturation(_Columnwise):
    """Hill saturation, bounded in [0, 1); see :func:`mmm.saturation.hill_saturation`."""

    def __init__(self, half_saturation: Any = 0.5, slope: Any = 1.0) -> None:
        self.half_saturation = half_saturation
        self.slope = slope

    def _transform(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        ks = _broadcast(self.half_saturation, X.shape[1], "half_saturation")
        ss = _broadcast(self.slope, X.shape[1], "slope")
        cols = [
            hill_saturation(X[:, j], half_saturation=float(ks[j]), slope=float(ss[j]))
            for j in range(X.shape[1])
        ]
        return np.column_stack(cols)


class LogisticSaturation(_Columnwise):
    """Logistic saturation, bounded in [0, 1); see :func:`mmm.saturation.logistic_saturation`."""

    def __init__(self, lam: Any = 1.0) -> None:
        self.lam = lam

    def _transform(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        lams = _broadcast(self.lam, X.shape[1], "lam")
        cols = [logistic_saturation(X[:, j], lam=float(lams[j])) for j in range(X.shape[1])]
        return np.column_stack(cols)


class LogSaturation(_Columnwise):
    """Logarithmic saturation ``beta * log1p(x)``; see :func:`mmm.saturation.log_saturation`."""

    def __init__(self, beta: Any = 1.0) -> None:
        self.beta = beta

    def _transform(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        betas = _broadcast(self.beta, X.shape[1], "beta")
        cols = [log_saturation(X[:, j], beta=float(betas[j])) for j in range(X.shape[1])]
        return np.column_stack(cols)


class PowerSaturation(_Columnwise):
    """Power saturation ``x ** exponent``; see :func:`mmm.saturation.power_saturation`."""

    def __init__(self, exponent: Any = 0.5) -> None:
        self.exponent = exponent

    def _transform(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        exps = _broadcast(self.exponent, X.shape[1], "exponent")
        cols = [power_saturation(X[:, j], exponent=float(exps[j])) for j in range(X.shape[1])]
        return np.column_stack(cols)

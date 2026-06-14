"""Shared pure-numpy forward evaluation for prediction and optimization."""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray

from .adstock import geometric_adstock, weibull_adstock

AdstockKind = Literal["geometric", "weibull"]
SaturationKind = Literal["logistic", "hill"]

__all__ = [
    "apply_adstock",
    "apply_saturation",
    "fourier_basis",
    "fourier_feature_names",
    "steady_state_media_response",
    "transform_media",
    "trend_basis",
]


def fourier_basis(
    time_index: NDArray[np.float64], *, period: float, order: int
) -> NDArray[np.float64]:
    """Deterministic seasonal design matrix ``(T, 2*order)`` of sin/cos harmonics.

    ``time_index`` is the (float) number of base-unit periods elapsed since a fixed
    origin (here: weeks since the first training week). Being periodic, the basis
    extrapolates out-of-sample by simply continuing the cycle. Columns are
    interleaved ``[sin_1, cos_1, sin_2, cos_2, ...]`` to match
    :func:`fourier_feature_names`.
    """
    t = np.asarray(time_index, dtype=np.float64)
    if t.ndim != 1:
        raise ValueError(f"time_index must be 1-D, got shape {t.shape}")
    if period <= 0:
        raise ValueError("period must be > 0")
    if order < 1:
        raise ValueError("order must be >= 1")
    cols = []
    for k in range(1, order + 1):
        angle = 2.0 * np.pi * float(k) * t / float(period)
        cols.append(np.sin(angle))
        cols.append(np.cos(angle))
    return np.stack(cols, axis=1)


def fourier_feature_names(order: int) -> list[str]:
    """Coordinate labels for :func:`fourier_basis` columns (``sin_1``/``cos_1``...)."""
    if order < 1:
        raise ValueError("order must be >= 1")
    names: list[str] = []
    for k in range(1, order + 1):
        names.append(f"sin_{k}")
        names.append(f"cos_{k}")
    return names


def trend_basis(time_index: NDArray[np.float64], *, time_center: float) -> NDArray[np.float64]:
    """Centered linear trend ``time_index - time_center`` (``(T,)``).

    Centering on the *training* mean keeps the trend roughly orthogonal to the
    intercept (avoiding the strong correlation that otherwise hurts sampling).
    Out-of-sample the trend extends linearly (it is **not** clipped to the
    training range), so forecasts continue the fitted slope.
    """
    return np.asarray(time_index, dtype=np.float64) - float(time_center)


def apply_adstock(
    x: NDArray[np.float64],
    *,
    kind: AdstockKind,
    l_max: int,
    alpha: float | None = None,
    shape: float | None = None,
    scale: float | None = None,
) -> NDArray[np.float64]:
    """Apply one channel's adstock path with parameters matching ``build_model``."""
    if kind == "geometric":
        if alpha is None:
            raise ValueError("alpha is required for geometric adstock")
        return geometric_adstock(x, alpha=alpha, l_max=l_max, normalize=True)
    if kind == "weibull":
        if shape is None or scale is None:
            raise ValueError("shape and scale are required for weibull adstock")
        return weibull_adstock(x, shape=shape, scale=scale, l_max=l_max, normalize=True)
    raise ValueError(f"unknown adstock kind: {kind!r}")  # pragma: no cover


def apply_saturation(
    x: NDArray[np.float64],
    *,
    kind: SaturationKind,
    lam: float | NDArray[np.float64] | None = None,
    slope: float | NDArray[np.float64] | None = None,
    kappa: float | NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Apply one saturation family with scalar or broadcastable parameters."""
    arr = np.asarray(x, dtype=np.float64)
    if np.any(arr < 0):
        raise ValueError("saturation input must be non-negative")
    if kind == "logistic":
        if lam is None:
            raise ValueError("lam is required for logistic saturation")
        lam_arr = np.asarray(lam, dtype=np.float64)
        if np.any(lam_arr <= 0):
            raise ValueError("lam must be > 0")
        return (1.0 - np.exp(-lam_arr * arr)) / (1.0 + np.exp(-lam_arr * arr))
    if kind == "hill":
        if slope is None or kappa is None:
            raise ValueError("slope and kappa are required for hill saturation")
        slope_arr = np.asarray(slope, dtype=np.float64)
        kappa_arr = np.asarray(kappa, dtype=np.float64)
        if np.any(slope_arr <= 0):
            raise ValueError("slope must be > 0")
        if np.any(kappa_arr <= 0):
            raise ValueError("half_saturation must be > 0")
        xs = np.power(arr, slope_arr)
        return xs / (xs + np.power(kappa_arr, slope_arr))
    raise ValueError(f"unknown saturation kind: {kind!r}")  # pragma: no cover


def transform_media(
    media: NDArray[np.float64],
    *,
    media_scale: NDArray[np.float64],
    adstock_kind: AdstockKind,
    saturation_kind: SaturationKind,
    l_max: int,
    adstock_alpha: NDArray[np.float64] | None = None,
    adstock_shape: NDArray[np.float64] | None = None,
    adstock_scale: NDArray[np.float64] | None = None,
    sat_lam: NDArray[np.float64] | None = None,
    hill_slope: NDArray[np.float64] | None = None,
    hill_kappa: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Transform a ``(time, channel)`` spend matrix into saturated media pressure."""
    arr = np.asarray(media, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"media must be 2-D, got shape {arr.shape}")

    scale = np.asarray(media_scale, dtype=np.float64)
    if scale.shape != (arr.shape[1],):
        raise ValueError(f"media_scale must have shape ({arr.shape[1]},), got {scale.shape}")

    out = np.empty_like(arr)
    scaled_media = arr / scale[None, :]
    for c in range(arr.shape[1]):
        carry = apply_adstock(
            scaled_media[:, c],
            kind=adstock_kind,
            l_max=l_max,
            alpha=None if adstock_alpha is None else float(adstock_alpha[c]),
            shape=None if adstock_shape is None else float(adstock_shape[c]),
            scale=None if adstock_scale is None else float(adstock_scale[c]),
        )
        out[:, c] = apply_saturation(
            carry,
            kind=saturation_kind,
            lam=None if sat_lam is None else float(sat_lam[c]),
            slope=None if hill_slope is None else float(hill_slope[c]),
            kappa=None if hill_kappa is None else float(hill_kappa[c]),
        )
    return out


def steady_state_media_response(
    spend: NDArray[np.float64],
    *,
    media_scale: float,
    saturation_kind: SaturationKind,
    sat_lam: NDArray[np.float64] | None = None,
    hill_slope: NDArray[np.float64] | None = None,
    hill_kappa: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Steady-state response for sustained spend under normalized adstock."""
    pressure = np.asarray(spend, dtype=np.float64) / float(media_scale)
    return apply_saturation(
        pressure,
        kind=saturation_kind,
        lam=sat_lam,
        slope=hill_slope,
        kappa=hill_kappa,
    )

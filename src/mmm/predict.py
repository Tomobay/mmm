"""Deterministic out-of-sample prediction from a fitted MMM posterior.

This produces *point* predictions at the posterior-mean parameters using the
shared pure-numpy forward evaluator (:mod:`mmm.forward`) -- no PyMC is needed,
so it is fast and unit-testable with a synthetic ``InferenceData``.
Uncertainty-aware analysis (response curves, marginal ROI, allocation) lives in
:mod:`mmm.optimize`, which propagates the full posterior.

The forward pass mirrors what :func:`mmm.model.build_model` computes:

    mu[region] = intercept[region]
               + sum_channel beta[region, channel] * saturate(adstock(spend / scale))
               + sum_control gamma[control] * standardize(control)

Media is scaled by the *training* ``media_scale`` and controls are standardized
with the *training* moments, both read from ``idata.constant_data`` so the
posterior is self-describing and new spend plans are scored consistently.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .forward import (
    AdstockKind,
    SaturationKind,
    fourier_basis,
    transform_media,
    trend_basis,
)
from .model import MMMConfig

__all__ = ["predict_outcome"]


def _channels(da: Any, channels: list[str]) -> NDArray[np.float64]:
    """Posterior/constant value selected and ordered to ``channels`` as float64."""
    return np.asarray(da.sel(channel=channels).to_numpy(), dtype=np.float64)


def _opt_channels(da: Any | None, channels: list[str]) -> NDArray[np.float64] | None:
    """``_channels`` but passthrough ``None`` (parameter absent for this kind)."""
    return None if da is None else _channels(da, channels)


def _posterior_mean(idata: Any, name: str) -> Any:
    if name not in idata.posterior:
        raise ValueError(f"posterior has no required variable {name!r}")
    return idata.posterior[name].mean(dim=("chain", "draw"))


def _constant(idata: Any, name: str) -> Any:
    if "constant_data" not in idata.groups() or name not in idata.constant_data:
        raise ValueError(
            f"idata.constant_data missing {name!r}; refit with the current model "
            "so scaling stats are persisted"
        )
    return idata.constant_data[name]


def _check_forward_spec(idata: Any, config: MMMConfig) -> None:
    """Fail fast when ``config`` disagrees with the fitted posterior's forward spec.

    ``predict`` reconstructs the forward pass from ``config``; if a *different*
    config is passed than the one fit, terms present in the posterior would be
    silently dropped (or the wrong transform applied). We catch the reverse
    mismatch ``_posterior_mean`` cannot — a parameter the posterior carries but
    ``config`` does not request — so a stale/mismatched config errors instead of
    quietly mispredicting.
    """
    post = idata.posterior

    def has(name: str) -> bool:
        return name in post.data_vars

    if has("adstock_alpha") and config.adstock_kind != "geometric":
        raise ValueError("posterior was fit with geometric adstock; config.adstock_kind differs")
    if has("adstock_lam") and config.adstock_kind != "weibull":
        raise ValueError("posterior was fit with weibull adstock; config.adstock_kind differs")
    if has("sat_lam") and config.saturation_kind != "logistic":
        raise ValueError(
            "posterior was fit with logistic saturation; config.saturation_kind differs"
        )
    if has("hill_slope") and config.saturation_kind != "hill":
        raise ValueError("posterior was fit with hill saturation; config.saturation_kind differs")
    if has("season_beta") and config.seasonality_period is None:
        raise ValueError(
            "posterior carries a seasonal baseline (season_beta) but "
            "config.seasonality_period is None; pass the training config"
        )
    if has("trend_beta") and not config.include_trend:
        raise ValueError(
            "posterior carries a trend baseline (trend_beta) but config.include_trend "
            "is False; pass the training config"
        )


def predict_outcome(idata: Any, frame: pd.DataFrame, config: MMMConfig) -> NDArray[np.float64]:
    """Predict the outcome for every row of ``frame`` at posterior-mean parameters.

    Returns a 1-D array aligned to ``frame``'s row order. ``frame`` must contain
    the date, region, media, and control columns named in ``config``; its regions
    must be a subset of those the model was fit on.

    """
    if "posterior" not in idata.groups():
        raise ValueError("idata has no posterior group; fit the model first")
    _check_forward_spec(idata, config)

    needed = [config.date_col, config.region_col, *config.media, *config.controls]
    missing = [c for c in needed if c not in frame.columns]
    if missing:
        raise ValueError(f"frame missing required column(s): {missing}")

    fitted_regions = {str(r) for r in idata.posterior.coords["region"].to_numpy()}

    intercept = _posterior_mean(idata, "intercept")
    beta = _posterior_mean(idata, "beta")
    media_scale = _constant(idata, "media_scale")

    alpha = adstock_shape = adstock_scale = None
    if config.adstock_kind == "geometric":
        alpha = _posterior_mean(idata, "adstock_alpha")
    else:
        adstock_scale = _posterior_mean(idata, "adstock_lam")
        adstock_shape = _posterior_mean(idata, "adstock_k")

    sat_lam = hill_slope = hill_kappa = None
    if config.saturation_kind == "logistic":
        sat_lam = _posterior_mean(idata, "sat_lam")
    else:
        hill_slope = _posterior_mean(idata, "hill_slope")
        hill_kappa = _posterior_mean(idata, "hill_kappa")

    controls = list(config.controls)
    if controls:
        gamma = _posterior_mean(idata, "gamma")
        control_mean = _constant(idata, "control_mean")
        control_std = _constant(idata, "control_std")

    # Shared seasonal/trend baseline (PLAN §3): rebuild the identical deterministic
    # basis from the persisted training anchors so out-of-sample mu matches.
    use_season = config.seasonality_period is not None
    use_trend = config.include_trend
    season_beta = trend_beta = time_origin = time_center = None
    if use_season or use_trend:
        time_origin = float(np.asarray(_constant(idata, "time_origin").to_numpy()).ravel()[0])
        time_center = float(np.asarray(_constant(idata, "time_center").to_numpy()).ravel()[0])
    if use_season:
        season_beta = np.asarray(_posterior_mean(idata, "season_beta").to_numpy(), dtype=np.float64)
    if use_trend:
        trend_beta = float(_posterior_mean(idata, "trend_beta"))

    work = frame.reset_index(drop=True).copy()
    work[config.date_col] = pd.to_datetime(work[config.date_col])
    pred = np.empty(len(work), dtype=np.float64)
    l_max = config.adstock_max_lag

    for region, positions in work.groupby(config.region_col).groups.items():
        r = str(region)
        if r not in fitted_regions:
            raise ValueError(f"unknown region {r!r}; not in fitted posterior")
        sub = work.loc[positions].sort_values(config.date_col)
        rows = sub.index.to_numpy()

        mu = np.full(len(sub), float(intercept.sel(region=r)), dtype=np.float64)
        transformed = transform_media(
            sub[config.media].to_numpy(dtype=np.float64),
            media_scale=_channels(media_scale, config.media),
            adstock_kind=cast(AdstockKind, config.adstock_kind),
            saturation_kind=cast(SaturationKind, config.saturation_kind),
            l_max=l_max,
            adstock_alpha=_opt_channels(alpha, config.media),
            adstock_shape=_opt_channels(adstock_shape, config.media),
            adstock_scale=_opt_channels(adstock_scale, config.media),
            sat_lam=_opt_channels(sat_lam, config.media),
            hill_slope=_opt_channels(hill_slope, config.media),
            hill_kappa=_opt_channels(hill_kappa, config.media),
        )
        mu = mu + transformed @ np.asarray(
            beta.sel(region=r, channel=config.media).to_numpy(), dtype=np.float64
        )

        for control in controls:
            std = float(control_std.sel(control=control))
            z = sub[control].to_numpy(dtype=np.float64) - float(control_mean.sel(control=control))
            z = z / (std if std != 0.0 else 1.0)
            mu = mu + float(gamma.sel(control=control)) * z

        if use_season or use_trend:
            days = (sub[config.date_col] - pd.Timestamp(0)).dt.days.to_numpy(dtype=np.float64)
            # The seasonal/trend basis is keyed on absolute weeks since the origin,
            # while adstock convolves positionally; they only agree on a contiguous
            # weekly cadence (the W-MON data contract). Reject gaps rather than
            # silently mixing a date-based baseline with a position-based carryover.
            if len(days) > 1 and not np.allclose(np.diff(days), 7.0):
                raise ValueError(
                    f"region {r!r} has irregular weekly cadence; seasonal/trend prediction "
                    "requires contiguous W-MON weeks (no gaps)"
                )
            t = (days - cast(float, time_origin)) / 7.0
            if use_season:
                basis = fourier_basis(
                    t, period=cast(int, config.seasonality_period), order=config.fourier_order
                )
                mu = mu + basis @ cast(NDArray[np.float64], season_beta)
            if use_trend:
                mu = mu + cast(float, trend_beta) * trend_basis(
                    t, time_center=cast(float, time_center)
                )

        pred[rows] = mu

    return pred

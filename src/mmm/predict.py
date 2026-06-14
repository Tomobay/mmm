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

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .forward import transform_media
from .model import MMMConfig

__all__ = ["predict_outcome"]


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


def predict_outcome(
    idata: Any, frame: pd.DataFrame, config: MMMConfig
) -> NDArray[np.float64]:
    """Predict the outcome for every row of ``frame`` at posterior-mean parameters.

    Returns a 1-D array aligned to ``frame``'s row order. ``frame`` must contain
    the date, region, media, and control columns named in ``config``; its regions
    must be a subset of those the model was fit on.

    """
    if "posterior" not in idata.groups():
        raise ValueError("idata has no posterior group; fit the model first")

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
            media_scale=np.asarray(media_scale.sel(channel=config.media).to_numpy(), dtype=np.float64),
            adstock_kind=config.adstock_kind,
            saturation_kind=config.saturation_kind,
            l_max=l_max,
            adstock_alpha=(
                None
                if alpha is None
                else np.asarray(alpha.sel(channel=config.media).to_numpy(), dtype=np.float64)
            ),
            adstock_shape=(
                None
                if adstock_shape is None
                else np.asarray(adstock_shape.sel(channel=config.media).to_numpy(), dtype=np.float64)
            ),
            adstock_scale=(
                None
                if adstock_scale is None
                else np.asarray(adstock_scale.sel(channel=config.media).to_numpy(), dtype=np.float64)
            ),
            sat_lam=(
                None
                if sat_lam is None
                else np.asarray(sat_lam.sel(channel=config.media).to_numpy(), dtype=np.float64)
            ),
            hill_slope=(
                None
                if hill_slope is None
                else np.asarray(hill_slope.sel(channel=config.media).to_numpy(), dtype=np.float64)
            ),
            hill_kappa=(
                None
                if hill_kappa is None
                else np.asarray(hill_kappa.sel(channel=config.media).to_numpy(), dtype=np.float64)
            ),
        )
        mu = mu + transformed @ np.asarray(
            beta.sel(region=r, channel=config.media).to_numpy(), dtype=np.float64
        )

        for control in controls:
            std = float(control_std.sel(control=control))
            z = (sub[control].to_numpy(dtype=np.float64) - float(control_mean.sel(control=control)))
            z = z / (std if std != 0.0 else 1.0)
            mu = mu + float(gamma.sel(control=control)) * z

        pred[rows] = mu

    return pred

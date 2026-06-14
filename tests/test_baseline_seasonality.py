"""PLAN §3 acceptance: an in-model seasonal baseline improves fit and protects
media coefficients from absorbing seasonality.

Synthetic weekly sales carry a strong seasonal swing that is *independent* of
media. A model without the baseline must launder that seasonality through the
intercept/media terms, hurting fit; enabling the shared Fourier baseline should
raise posterior-predictive R². Both are small real NUTS runs (marked ``pymc``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mmm.model import MMMConfig, fit, posterior_predictive_check
from mmm.preprocess import WeeklyConfig, build_model_frame

pytestmark = pytest.mark.pymc

_PERIOD = 26  # half-year cycle; ~60 weeks gives >2 full cycles to identify it.


def _seasonal_frame(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 60
    weeks = pd.date_range("2022-01-03", periods=n, freq="W-MON")
    t = np.arange(n)
    frames = []
    for region in ("east", "west"):
        tv = rng.gamma(2.0, 1.0, size=n)
        search = rng.gamma(2.0, 1.0, size=n)
        price = 100.0 + rng.normal(0.0, 1.0, size=n)
        media = 1.2 * (1 - np.exp(-tv)) + 0.9 * (1 - np.exp(-search))
        season = 3.0 * np.sin(2 * np.pi * t / _PERIOD) + 1.5 * np.cos(2 * np.pi * t / _PERIOD)
        sales = 8.0 + media + season - 0.05 * (price - 100) + rng.normal(0.0, 0.2, size=n)
        frames.append(
            pd.DataFrame(
                {
                    "date": weeks,
                    "region": region,
                    "tv": tv,
                    "search": search,
                    "price": price,
                    "sales": sales,
                }
            )
        )
    raw = pd.concat(frames, ignore_index=True)
    wcfg = WeeklyConfig(sum_cols=("tv", "search", "sales"), mean_cols=("price",))
    return build_model_frame(
        raw, outcome="sales", media=["tv", "search"], controls=["price"], config=wcfg
    )


def _fit_r2(frame: pd.DataFrame, *, seasonality_period: int | None) -> float:
    import pymc as pm

    from mmm.model import build_model

    cfg = MMMConfig(
        outcome="sales",
        media=["tv", "search"],
        controls=["price"],
        saturation_kind="logistic",
        seasonality_period=seasonality_period,
        fourier_order=2,
    )
    idata = fit(
        frame,
        cfg,
        draws=300,
        tune=600,
        chains=2,
        cores=2,
        random_seed=0,
        progressbar=False,
        target_accept=0.95,
    )
    with build_model(frame, cfg):
        pm.sample_posterior_predictive(
            idata, random_seed=0, progressbar=False, extend_inferencedata=True
        )
    return posterior_predictive_check(idata)["r2"]


def test_seasonality_improves_posterior_predictive_r2():
    frame = _seasonal_frame(seed=0)
    r2_off = _fit_r2(frame, seasonality_period=None)
    r2_on = _fit_r2(frame, seasonality_period=_PERIOD)
    assert r2_on > r2_off

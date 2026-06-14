"""Numerical parity between ``build_model``'s symbolic ``mu`` and ``predict_outcome``.

The deterministic forward pass in :mod:`mmm.predict` (pure numpy) must reproduce
exactly what :func:`mmm.model.build_model` computes symbolically for ``mu``. We
fix every latent at a chosen value, evaluate the model's ``mu`` deterministic via
graph substitution (no sampling), build a degenerate ``InferenceData`` whose
posterior is constant at those values, and assert ``predict_outcome`` matches.

This guards the model/predict split that PLAN §2/§4 exists to close, including the
Weibull adstock path (numpy vs pymc_marketing PDF variant).
"""

from __future__ import annotations

import arviz as az
import numpy as np
import pandas as pd
import pytest

from mmm.forward import fourier_feature_names
from mmm.model import MMMConfig, _prepare_panels, build_model
from mmm.predict import predict_outcome

pytestmark = pytest.mark.pymc


def _frame(seed: int = 0) -> pd.DataFrame:
    """Small balanced panel: 3 regions x 16 weeks, 2 media + 1 control."""
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2023-01-02", periods=16, freq="W-MON")
    frames = []
    for region in ("east", "north", "west"):
        frames.append(
            pd.DataFrame(
                {
                    "date": weeks,
                    "region": region,
                    "tv": rng.gamma(2.0, 1.0, size=16),
                    "search": rng.gamma(2.0, 1.0, size=16),
                    "price": 100.0 + rng.normal(0.0, 1.0, size=16),
                    "sales": 5.0 + rng.normal(0.0, 0.5, size=16),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _eval_mu(model, replacements: dict) -> np.ndarray:
    """Evaluate the model's ``mu`` deterministic with latents fixed to constants."""
    import pytensor.tensor as pt
    from pytensor.graph.replace import graph_replace

    subs = {
        model[name]: pt.constant(np.asarray(v, dtype=float)) for name, v in replacements.items()
    }
    return np.asarray(graph_replace(model["mu"], subs).eval(), dtype=float)  # (week, region)


def _const_idata(panels, config: MMMConfig, values: dict[str, np.ndarray]) -> az.InferenceData:
    """Degenerate posterior (1 chain, 1 draw) plus the training scaling constants."""
    posterior = {k: v[None, None, ...] for k, v in values.items()}
    dims = {
        "intercept": ["region"],
        "beta": ["region", "channel"],
    }
    if config.adstock_kind == "geometric":
        dims["adstock_alpha"] = ["channel"]
    else:
        dims["adstock_lam"] = ["channel"]
        dims["adstock_k"] = ["channel"]
    if config.saturation_kind == "logistic":
        dims["sat_lam"] = ["channel"]
    else:
        dims["hill_slope"] = ["channel"]
        dims["hill_kappa"] = ["channel"]
    constant_data = {"media_scale": panels.media_scale}
    dims["media_scale"] = ["channel"]
    if config.controls:
        dims["gamma"] = ["control"]
        constant_data["control_mean"] = panels.control_mean
        constant_data["control_std"] = panels.control_std
        dims["control_mean"] = ["control"]
        dims["control_std"] = ["control"]
    coords = {
        "region": panels.regions,
        "channel": list(config.media),
        "control": list(config.controls),
    }
    if config.seasonality_period is not None or config.include_trend:
        constant_data["time_origin"] = np.asarray(panels.time_origin)
        constant_data["time_center"] = np.asarray(float(panels.week_index.mean()))
    if config.seasonality_period is not None:
        dims["season_beta"] = ["fourier"]
        coords["fourier"] = fourier_feature_names(config.fourier_order)
    if config.include_trend:
        dims["trend_beta"] = []
    return az.from_dict(
        posterior=posterior,
        constant_data=constant_data,
        coords=coords,
        dims=dims,
    )


def _expected_per_row(frame: pd.DataFrame, panels, config: MMMConfig, mu: np.ndarray) -> np.ndarray:
    """Project the (week, region) ``mu`` panel onto ``frame``'s row order."""
    weeks_sorted = sorted(pd.to_datetime(frame[config.date_col]).unique())
    week_idx = {pd.Timestamp(w): i for i, w in enumerate(weeks_sorted)}
    region_idx = {r: i for i, r in enumerate(panels.regions)}
    dates = pd.to_datetime(frame[config.date_col])
    out = np.empty(len(frame), dtype=float)
    for pos, (d, r) in enumerate(zip(dates, frame[config.region_col].astype(str), strict=True)):
        out[pos] = mu[week_idx[pd.Timestamp(d)], region_idx[str(r)]]
    return out


@pytest.mark.parametrize(
    ("adstock_kind", "saturation_kind"),
    [("geometric", "logistic"), ("weibull", "hill")],
)
def test_predict_matches_build_model_mu(adstock_kind: str, saturation_kind: str) -> None:
    frame = _frame()
    config = MMMConfig(
        outcome="sales",
        media=["tv", "search"],
        controls=["price"],
        adstock_kind=adstock_kind,
        saturation_kind=saturation_kind,
    )
    panels = _prepare_panels(frame, config)
    model = build_model(frame, config)

    n_r, n_c, n_k = len(panels.regions), len(config.media), len(config.controls)
    rng = np.random.default_rng(1)
    values: dict[str, np.ndarray] = {
        "intercept": rng.normal(5.0, 0.3, size=n_r),
        "beta": np.abs(rng.normal(1.0, 0.2, size=(n_r, n_c))) + 0.3,
        "gamma": rng.normal(0.2, 0.1, size=n_k),
    }
    if adstock_kind == "geometric":
        values["adstock_alpha"] = rng.uniform(0.2, 0.6, size=n_c)
    else:
        values["adstock_lam"] = np.abs(rng.normal(2.0, 0.2, size=n_c)) + 0.5
        values["adstock_k"] = np.abs(rng.normal(1.5, 0.2, size=n_c)) + 0.5
    if saturation_kind == "logistic":
        values["sat_lam"] = np.abs(rng.normal(1.5, 0.2, size=n_c)) + 0.5
    else:
        values["hill_slope"] = np.abs(rng.normal(1.2, 0.2, size=n_c)) + 0.5
        values["hill_kappa"] = np.abs(rng.normal(0.6, 0.1, size=n_c)) + 0.3

    mu = _eval_mu(model, values)
    idata = _const_idata(panels, config, values)
    pred = predict_outcome(idata, frame, config)
    expected = _expected_per_row(frame, panels, config, mu)

    np.testing.assert_allclose(pred, expected, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize(
    ("adstock_kind", "saturation_kind"),
    [("geometric", "logistic"), ("weibull", "hill")],
)
def test_predict_reproduces_seasonal_trend_baseline(
    adstock_kind: str, saturation_kind: str
) -> None:
    """PLAN §3 parity: predict rebuilds the exact seasonal + trend basis from the
    persisted anchors (across adstock/saturation families), so its mu matches
    build_model's symbolic mu."""
    frame = _frame()
    config = MMMConfig(
        outcome="sales",
        media=["tv", "search"],
        controls=["price"],
        adstock_kind=adstock_kind,
        saturation_kind=saturation_kind,
        seasonality_period=52,
        fourier_order=3,
        include_trend=True,
    )
    panels = _prepare_panels(frame, config)
    model = build_model(frame, config)

    n_r, n_c, n_k = len(panels.regions), len(config.media), len(config.controls)
    rng = np.random.default_rng(7)
    values: dict[str, np.ndarray] = {
        "intercept": rng.normal(5.0, 0.3, size=n_r),
        "beta": np.abs(rng.normal(1.0, 0.2, size=(n_r, n_c))) + 0.3,
        "gamma": rng.normal(0.2, 0.1, size=n_k),
        "season_beta": rng.normal(0.0, 0.7, size=2 * config.fourier_order),
        "trend_beta": np.asarray(rng.normal(0.0, 0.3)),
    }
    if adstock_kind == "geometric":
        values["adstock_alpha"] = rng.uniform(0.2, 0.6, size=n_c)
    else:
        values["adstock_lam"] = np.abs(rng.normal(2.0, 0.2, size=n_c)) + 0.5
        values["adstock_k"] = np.abs(rng.normal(1.5, 0.2, size=n_c)) + 0.5
    if saturation_kind == "logistic":
        values["sat_lam"] = np.abs(rng.normal(1.5, 0.2, size=n_c)) + 0.5
    else:
        values["hill_slope"] = np.abs(rng.normal(1.2, 0.2, size=n_c)) + 0.5
        values["hill_kappa"] = np.abs(rng.normal(0.6, 0.1, size=n_c)) + 0.3

    mu = _eval_mu(model, values)
    idata = _const_idata(panels, config, values)
    pred = predict_outcome(idata, frame, config)
    expected = _expected_per_row(frame, panels, config, mu)

    np.testing.assert_allclose(pred, expected, rtol=1e-6, atol=1e-8)

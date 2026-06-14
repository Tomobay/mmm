"""Unit tests for deterministic forward prediction (mmm.predict).

Like the optimize tests, these build a small *synthetic* ``InferenceData`` with
arviz (no sampling), so the forward pass at posterior-mean parameters is
exercised without the slow PyMC stack and is therefore not marked ``pymc``.
"""

from __future__ import annotations

import arviz as az
import numpy as np
import pandas as pd
import pytest

from mmm.model import MMMConfig
from mmm.predict import predict_outcome


def _idata(
    *,
    regions: tuple[str, ...] = ("a", "b"),
    channels: tuple[str, ...] = ("tv", "digital"),
    controls: tuple[str, ...] = ("price",),
    media_scale: float = 1.0,
    adstock_kind: str = "geometric",
    saturation_kind: str = "logistic",
    seed: int = 0,
) -> az.InferenceData:
    rng = np.random.default_rng(seed)
    chains, draws = 2, 40
    n_r, n_c, n_k = len(regions), len(channels), len(controls)

    posterior: dict[str, np.ndarray] = {
        "intercept": rng.normal(2.0, 0.1, size=(chains, draws, n_r)),
        "beta": np.abs(rng.normal(1.0, 0.1, size=(chains, draws, n_r, n_c))) + 0.5,
    }
    dims: dict[str, list[str]] = {
        "intercept": ["region"],
        "beta": ["region", "channel"],
    }
    if adstock_kind == "geometric":
        posterior["adstock_alpha"] = rng.uniform(0.2, 0.6, size=(chains, draws, n_c))
        dims["adstock_alpha"] = ["channel"]
    else:
        posterior["adstock_lam"] = np.abs(rng.normal(2.0, 0.1, size=(chains, draws, n_c))) + 0.5
        posterior["adstock_k"] = np.abs(rng.normal(1.5, 0.1, size=(chains, draws, n_c))) + 0.5
        dims["adstock_lam"] = ["channel"]
        dims["adstock_k"] = ["channel"]
    if saturation_kind == "logistic":
        posterior["sat_lam"] = np.abs(rng.normal(1.5, 0.1, size=(chains, draws, n_c))) + 0.5
        dims["sat_lam"] = ["channel"]
    else:
        posterior["hill_slope"] = np.abs(rng.normal(1.0, 0.1, size=(chains, draws, n_c))) + 0.5
        posterior["hill_kappa"] = np.abs(rng.normal(0.5, 0.1, size=(chains, draws, n_c))) + 0.3
        dims["hill_slope"] = ["channel"]
        dims["hill_kappa"] = ["channel"]
    constant_data: dict[str, np.ndarray] = {"media_scale": np.full(n_c, media_scale)}
    dims["media_scale"] = ["channel"]
    if controls:
        posterior["gamma"] = rng.normal(0.3, 0.05, size=(chains, draws, n_k))
        dims["gamma"] = ["control"]
        constant_data["control_mean"] = np.zeros(n_k)
        constant_data["control_std"] = np.ones(n_k)
        dims["control_mean"] = ["control"]
        dims["control_std"] = ["control"]

    return az.from_dict(
        posterior=posterior,
        constant_data=constant_data,
        coords={"region": list(regions), "channel": list(channels), "control": list(controls)},
        dims=dims,
    )


def _frame(
    *,
    regions: tuple[str, ...] = ("a", "b"),
    channels: tuple[str, ...] = ("tv", "digital"),
    controls: tuple[str, ...] = ("price",),
    n_weeks: int = 10,
    spend: float = 1.0,
    price: float = 0.0,
) -> pd.DataFrame:
    dates = pd.date_range("2021-01-04", periods=n_weeks, freq="W-MON")
    rows = []
    for r in regions:
        for d in dates:
            row: dict[str, object] = {"date": d, "region": r, "sales": 1.0}
            for c in channels:
                row[c] = spend
            for k in controls:
                row[k] = price
            rows.append(row)
    return pd.DataFrame(rows)


def _config(controls: tuple[str, ...] = ("price",), **kw: object) -> MMMConfig:
    return MMMConfig(
        outcome="sales",
        media=["tv", "digital"],
        controls=list(controls),
        **kw,  # type: ignore[arg-type]
    )


class TestPredictShape:
    def test_returns_one_value_per_row(self):
        frame = _frame()
        pred = predict_outcome(_idata(), frame, _config())
        assert pred.shape == (len(frame),)
        assert np.all(np.isfinite(pred))

    def test_row_order_is_preserved(self):
        frame = _frame()
        ref = predict_outcome(_idata(), frame, _config())
        shuffled = frame.sample(frac=1.0, random_state=1).reset_index(drop=True)
        out = predict_outcome(_idata(), shuffled, _config())
        # Re-align the shuffled predictions back to the reference ordering.
        key = ["region", "date"]
        ref_df = frame[key].copy()
        ref_df["p"] = ref
        got_df = shuffled[key].copy()
        got_df["p"] = out
        merged = ref_df.merge(got_df, on=key, suffixes=("_ref", "_got"))
        np.testing.assert_allclose(merged["p_ref"], merged["p_got"], rtol=1e-9)


class TestPredictNumerics:
    def test_zero_media_and_centered_controls_gives_intercept(self):
        # spend=0 -> no media effect; price=0 == control mean -> no control effect.
        idata = _idata()
        frame = _frame(spend=0.0, price=0.0)
        pred = predict_outcome(idata, frame, _config())
        intercept = idata.posterior["intercept"].mean(dim=("chain", "draw"))
        for r in ("a", "b"):
            rows = frame["region"].to_numpy() == r
            np.testing.assert_allclose(pred[rows], float(intercept.sel(region=r)), rtol=1e-9)

    def test_more_spend_increases_prediction(self):
        cfg = _config()
        low = predict_outcome(_idata(), _frame(spend=0.5), cfg)
        high = predict_outcome(_idata(), _frame(spend=2.0), cfg)
        assert np.all(high >= low - 1e-9)
        assert np.any(high > low + 1e-6)

    def test_controls_shift_prediction_by_gamma(self):
        idata = _idata()
        cfg = _config()
        base = predict_outcome(idata, _frame(spend=0.0, price=0.0), cfg)
        shifted = predict_outcome(idata, _frame(spend=0.0, price=2.0), cfg)
        gamma = float(idata.posterior["gamma"].mean(dim=("chain", "draw")).sel(control="price"))
        np.testing.assert_allclose(shifted - base, gamma * 2.0, rtol=1e-9)

    def test_media_scale_changes_pressure(self):
        # A larger media_scale shrinks the pressure (spend/scale), so for an
        # increasing saturation the contribution is smaller.
        cfg = _config()
        small = predict_outcome(_idata(media_scale=1.0), _frame(spend=1.0), cfg)
        large = predict_outcome(_idata(media_scale=4.0), _frame(spend=1.0), cfg)
        assert np.all(large <= small + 1e-9)


class TestPredictValidation:
    def test_unknown_region_raises(self):
        frame = _frame(regions=("a", "zzz"))
        with pytest.raises(ValueError, match="unknown region"):
            predict_outcome(_idata(regions=("a", "b")), frame, _config())

    def test_missing_column_raises(self):
        frame = _frame().drop(columns=["tv"])
        with pytest.raises(ValueError, match="missing required column"):
            predict_outcome(_idata(), frame, _config())

    def test_weibull_supported(self):
        pred = predict_outcome(
            _idata(adstock_kind="weibull"),
            _frame(),
            _config(adstock_kind="weibull"),
        )
        assert pred.shape == (len(_frame()),)
        assert np.all(np.isfinite(pred))

    def test_hill_saturation_supported(self):
        idata = _idata(saturation_kind="hill")
        frame = _frame(controls=())
        pred = predict_outcome(idata, frame, _config(controls=(), saturation_kind="hill"))
        assert pred.shape == (len(frame),)
        assert np.all(np.isfinite(pred))

    def test_adstock_kind_mismatch_raises(self):
        # Posterior was fit geometric (has adstock_alpha); predicting with a
        # weibull config would silently apply the wrong transform.
        with pytest.raises(ValueError, match="adstock_kind"):
            predict_outcome(_idata(), _frame(), _config(adstock_kind="weibull"))


def _seasonal_idata(
    *,
    channels: tuple[str, ...] = ("tv", "digital"),
    fourier_order: int = 2,
    include_trend: bool = True,
    seed: int = 0,
) -> az.InferenceData:
    """Synthetic idata carrying a seasonal/trend baseline + its time anchors."""
    base = _idata(channels=channels, controls=(), seed=seed)
    rng = np.random.default_rng(seed + 5)
    extra: dict[str, np.ndarray] = {
        "season_beta": rng.normal(0.0, 0.5, size=(2, 40, 2 * fourier_order)),
    }
    dims = {"season_beta": ["fourier"]}
    constant_data = {"time_origin": np.asarray(0.0), "time_center": np.asarray(4.5)}
    if include_trend:
        extra["trend_beta"] = rng.normal(0.0, 0.2, size=(2, 40))
        dims["trend_beta"] = []
    seasonal = az.from_dict(
        posterior=extra,
        constant_data=constant_data,
        coords={"fourier": [f"f{i}" for i in range(2 * fourier_order)]},
        dims=dims,
    )
    base.posterior = base.posterior.assign(seasonal.posterior)
    base.constant_data = base.constant_data.assign(seasonal.constant_data)
    return base


class TestPredictBaselineGuards:
    def test_seasonal_config_mismatch_raises(self):
        # Posterior carries season_beta but config disables seasonality.
        idata = _seasonal_idata(include_trend=False)
        with pytest.raises(ValueError, match="seasonal baseline"):
            predict_outcome(idata, _frame(controls=()), _config(controls=()))

    def test_trend_config_mismatch_raises(self):
        idata = _seasonal_idata(include_trend=True)
        cfg = _config(controls=(), seasonality_period=52, fourier_order=2, include_trend=False)
        with pytest.raises(ValueError, match="trend baseline"):
            predict_outcome(idata, _frame(controls=()), cfg)

    def test_irregular_week_cadence_raises(self):
        idata = _seasonal_idata(include_trend=True)
        cfg = _config(controls=(), seasonality_period=52, fourier_order=2, include_trend=True)
        frame = _frame(controls=(), n_weeks=6)
        # Drop a middle week to create a gap for region "a".
        gapped = frame.drop(
            frame[(frame["region"] == "a") & (frame["date"] == frame["date"].unique()[2])].index
        )
        with pytest.raises(ValueError, match="irregular weekly cadence"):
            predict_outcome(idata, gapped, cfg)

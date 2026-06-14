"""Unit tests for the contribution-share prior translation (pure numpy, no PyMC).

These exercise the bridge from a target *sales-contribution share* per channel to
the location of the log-normal ``beta_mu`` hyper-prior. The translation lives in
:mod:`mmm.model` but touches only the numpy transform layer, so it runs without
the heavy PyMC stack (no ``pymc`` marker).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mmm.model import (
    MMMConfig,
    _beta_mu_locations,
    _prepare_panels,
    _reference_response_means,
    contribution_prior_beta_mu,
)


def _frame(seed: int = 0) -> pd.DataFrame:
    """Balanced panel: 2 regions x 20 weeks, 2 media + 1 control."""
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2023-01-02", periods=20, freq="W-MON")
    frames = []
    for region in ("east", "west"):
        frames.append(
            pd.DataFrame(
                {
                    "date": weeks,
                    "region": region,
                    "tv": rng.gamma(2.0, 1.0, size=20),
                    "search": rng.gamma(2.0, 1.0, size=20),
                    "price": 100.0 + rng.normal(0.0, 1.0, size=20),
                    "sales": 50.0 + rng.normal(0.0, 1.0, size=20),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _config(prior: dict[str, float] | None = None) -> MMMConfig:
    return MMMConfig(
        outcome="sales",
        media=["tv", "search"],
        controls=["price"],
        saturation_kind="logistic",
        media_contribution_prior=prior,
    )


class TestNoPrior:
    def test_none_prior_returns_all_zero_locations(self):
        out = contribution_prior_beta_mu(_frame(), _config(None))
        assert out == {"tv": 0.0, "search": 0.0}

    def test_empty_prior_returns_all_zero_locations(self):
        out = contribution_prior_beta_mu(_frame(), _config({}))
        assert out == {"tv": 0.0, "search": 0.0}


class TestCalibration:
    def test_roundtrip_recovers_the_target_share(self):
        # By construction, beta's prior median (exp(location)) times the reference
        # response mean, divided by mean(y), must equal the requested share.
        cfg = _config({"tv": 0.3})
        df = _frame()
        loc = contribution_prior_beta_mu(df, cfg)["tv"]

        p = _prepare_panels(df, cfg)
        resp = _reference_response_means(p, cfg)[0]  # tv is channel 0
        recovered = float(np.exp(loc)) * resp / float(p.y.mean())
        assert recovered == pytest.approx(0.3, rel=1e-9)

    def test_larger_share_gives_larger_location(self):
        df = _frame()
        small = contribution_prior_beta_mu(df, _config({"tv": 0.1}))["tv"]
        large = contribution_prior_beta_mu(df, _config({"tv": 0.4}))["tv"]
        assert large > small

    def test_unspecified_channels_keep_zero_location(self):
        out = contribution_prior_beta_mu(_frame(), _config({"tv": 0.25}))
        assert out["tv"] != 0.0
        assert out["search"] == 0.0

    def test_locations_are_finite(self):
        out = contribution_prior_beta_mu(_frame(), _config({"tv": 0.2, "search": 0.15}))
        assert all(np.isfinite(v) for v in out.values())


class TestValidation:
    def test_unknown_channel_raises(self):
        with pytest.raises(ValueError, match="unknown channel"):
            contribution_prior_beta_mu(_frame(), _config({"radio": 0.2}))

    @pytest.mark.parametrize("bad", [0.0, -0.1, 1.0, 1.5])
    def test_share_outside_open_unit_interval_raises(self, bad: float):
        with pytest.raises(ValueError, match="must be in"):
            contribution_prior_beta_mu(_frame(), _config({"tv": bad}))

    def test_shares_summing_to_one_or_more_raise(self):
        with pytest.raises(ValueError, match="sum to < 1"):
            contribution_prior_beta_mu(_frame(), _config({"tv": 0.6, "search": 0.5}))

    def test_channel_without_spend_cannot_be_calibrated(self):
        df = _frame()
        df["tv"] = 0.0  # no spend -> reference response is 0 -> not calibratable
        with pytest.raises(ValueError, match="no.*spend"):
            contribution_prior_beta_mu(df, _config({"tv": 0.2}))


class TestBetaMuLocationsArray:
    def test_returns_one_location_per_channel_in_order(self):
        cfg = _config({"search": 0.2})
        p = _prepare_panels(_frame(), cfg)
        loc = _beta_mu_locations(p, cfg)
        assert loc.shape == (2,)
        assert loc[0] == 0.0  # tv unspecified
        assert loc[1] != 0.0  # search specified

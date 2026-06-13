"""Unit tests for mmm.preprocess (synthetic data only)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mmm.preprocess import WeeklyConfig, build_model_frame, impute, to_weekly


def _daily_single_region() -> pd.DataFrame:
    """14 daily rows for one region: spend=1/day, price=100/day."""
    dates = pd.date_range("2024-01-01", periods=14, freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "region": "A",
            "spend": 1.0,
            "price": 100.0,
        }
    )


CFG = WeeklyConfig(sum_cols=("spend",), mean_cols=("price",))


class TestToWeekly:
    def test_sum_conserves_total_volume(self):
        df = _daily_single_region()
        weekly = to_weekly(df, CFG)
        assert weekly["spend"].sum() == pytest.approx(14.0)

    def test_mean_columns_are_averaged(self):
        df = _daily_single_region()
        weekly = to_weekly(df, CFG)
        prices = weekly["price"].dropna()
        np.testing.assert_allclose(prices.to_numpy(), 100.0)

    def test_regions_share_a_common_week_grid(self):
        # Region A: 14 days. Region B: only the last 7 days -> earlier weeks NaN.
        a = _daily_single_region()
        b = _daily_single_region().assign(region="B").iloc[7:].copy()
        df = pd.concat([a, b], ignore_index=True)

        weekly = to_weekly(df, CFG)

        dates_a = set(weekly.loc[weekly["region"] == "A", "date"])
        dates_b = set(weekly.loc[weekly["region"] == "B", "date"])
        assert dates_a == dates_b  # shared, reindexed grid
        # B's earliest week(s) have no data -> NaN spend before imputation.
        assert weekly.loc[weekly["region"] == "B", "spend"].isna().any()
        assert not weekly.loc[weekly["region"] == "A", "spend"].isna().any()

    def test_does_not_mutate_input(self):
        df = _daily_single_region()
        snapshot = df.copy(deep=True)
        to_weekly(df, CFG)
        pd.testing.assert_frame_equal(df, snapshot)

    def test_missing_column_raises(self):
        df = _daily_single_region()
        bad = WeeklyConfig(sum_cols=("does_not_exist",))
        with pytest.raises(ValueError):
            to_weekly(df, bad)


class TestImpute:
    def _frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "date": pd.to_datetime(
                    [
                        "2024-01-08",
                        "2024-01-15",
                        "2024-01-22",
                        "2024-01-08",
                        "2024-01-15",
                        "2024-01-22",
                    ]
                ),
                "region": ["A", "A", "A", "B", "B", "B"],
                "spend": [10.0, np.nan, 5.0, np.nan, 2.0, 3.0],
                "price": [100.0, np.nan, 120.0, np.nan, 90.0, np.nan],
            }
        )

    def test_media_missing_becomes_zero(self):
        out = impute(self._frame(), CFG)
        a = out[out["region"] == "A"].reset_index(drop=True)
        b = out[out["region"] == "B"].reset_index(drop=True)
        assert a.loc[1, "spend"] == 0.0  # was NaN
        assert b.loc[0, "spend"] == 0.0  # was NaN

    def test_control_interpolated_within_region(self):
        out = impute(self._frame(), CFG)
        a = out[out["region"] == "A"].reset_index(drop=True)
        # price 100 -> NaN -> 120 interpolates to 110 (region A only).
        assert a.loc[1, "price"] == pytest.approx(110.0)

    def test_control_edges_filled(self):
        out = impute(self._frame(), CFG)
        b = out[out["region"] == "B"].reset_index(drop=True)
        # leading and trailing NaN around the single known value 90 -> all 90.
        np.testing.assert_allclose(b["price"].to_numpy(), 90.0)

    def test_no_missing_remains(self):
        out = impute(self._frame(), CFG)
        assert not out[["spend", "price"]].isna().any().any()


class TestBuildModelFrame:
    def _frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-08", "2024-01-15"] * 2),
                "region": ["west", "west", "east", "east"],
                "sales": [10.0, 12.0, 8.0, 9.0],
                "tv": [3.0, 4.0, 2.0, 1.0],
                "price": [100.0, 101.0, 99.0, 98.0],
            }
        )

    def test_region_idx_is_consistent_integer_code(self):
        out = build_model_frame(
            self._frame(), outcome="sales", media=["tv"], controls=["price"], config=CFG
        )
        assert "region_idx" in out.columns
        assert pd.api.types.is_integer_dtype(out["region_idx"])
        codes = out.groupby("region")["region_idx"].nunique()
        assert (codes == 1).all()  # one code per region
        assert out["region_idx"].nunique() == 2

    def test_modeled_columns_present(self):
        out = build_model_frame(
            self._frame(), outcome="sales", media=["tv"], controls=["price"], config=CFG
        )
        for col in ("sales", "tv", "price", "region", "date", "region_idx"):
            assert col in out.columns

    def test_remaining_nan_raises(self):
        df = self._frame()
        df.loc[0, "tv"] = np.nan
        with pytest.raises(ValueError):
            build_model_frame(
                df, outcome="sales", media=["tv"], controls=["price"], config=CFG
            )

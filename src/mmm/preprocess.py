"""Data preprocessing for MMM.

Responsibilities:
    - resample raw data to a weekly grid (W-MON anchored)
    - impute missing values (media -> 0, controls -> interpolate/ffill)
    - build the modeling frame: outcome, media channels, controls, region index

The functions return *new* frames (no in-place mutation) so the pipeline stays
side-effect free and reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

__all__ = ["WeeklyConfig", "to_weekly", "impute", "build_model_frame"]


@dataclass(frozen=True)
class WeeklyConfig:
    """Configuration for weekly aggregation."""

    date_col: str = "date"
    region_col: str = "region"
    rule: str = "W-MON"  # weekly buckets anchored on Monday
    sum_cols: tuple[str, ...] = ()  # media spend / volume -> sum
    mean_cols: tuple[str, ...] = ()  # prices / indices -> mean


def to_weekly(df: pd.DataFrame, config: WeeklyConfig) -> pd.DataFrame:
    """Resample a (region, date) frame to a regular weekly grid.

    Sum columns are summed within the week; mean columns are averaged. The
    result is reindexed so every region shares the same continuous week range,
    inserting NaN for gaps (handled later by :func:`impute`).
    """
    raise NotImplementedError("TODO: weekly resample + per-region reindex")


def impute(df: pd.DataFrame, config: WeeklyConfig) -> pd.DataFrame:
    """Impute missing values.

    Strategy:
        - media columns: missing => 0 (no spend that week)
        - control columns: time interpolation within region, then ffill/bfill
    """
    raise NotImplementedError("TODO: media zero-fill + control interpolation")


def build_model_frame(
    df: pd.DataFrame,
    outcome: str,
    media: list[str],
    controls: list[str],
    config: WeeklyConfig,
) -> pd.DataFrame:
    """Assemble the final tidy frame consumed by :mod:`mmm.model`.

    Adds an integer ``region_idx`` for the hierarchical model and validates
    that there are no remaining NaNs in modeled columns.
    """
    raise NotImplementedError("TODO: assemble tidy frame + region_idx + validation")

"""Data preprocessing for MMM.

Responsibilities:
    - resample raw data to a weekly grid (W-MON anchored)
    - impute missing values (media -> 0, controls -> interpolate/ffill)
    - build the modeling frame: outcome, media channels, controls, region index

Column roles are derived from :class:`WeeklyConfig`:
    - ``sum_cols``  = media (spend / volume): summed weekly, zero-filled
    - ``mean_cols`` = controls (price / index): averaged weekly, interpolated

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


def _require_columns(df: pd.DataFrame, columns: list[str]) -> None:
    """Fail fast if any required column is absent."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"missing required column(s): {missing}")


def to_weekly(df: pd.DataFrame, config: WeeklyConfig) -> pd.DataFrame:
    """Resample a (region, date) frame to a regular weekly grid.

    Sum columns are summed within the week; mean columns are averaged. The
    result is reindexed so every region shares the same continuous week range,
    inserting NaN for gaps (handled later by :func:`impute`).
    """
    sum_cols = list(config.sum_cols)
    mean_cols = list(config.mean_cols)
    _require_columns(df, [config.date_col, config.region_col, *sum_cols, *mean_cols])

    work = df.copy()
    work[config.date_col] = pd.to_datetime(work[config.date_col])
    work = work.set_index(config.date_col).sort_index()
    grouped = work.groupby(config.region_col)

    parts: list[pd.DataFrame] = []
    if sum_cols:
        parts.append(grouped[sum_cols].resample(config.rule).sum())
    if mean_cols:
        parts.append(grouped[mean_cols].resample(config.rule).mean())
    weekly = pd.concat(parts, axis=1) if parts else pd.DataFrame()

    # Reindex every region onto one shared, continuous weekly grid.
    dates = weekly.index.get_level_values(config.date_col)
    full_weeks = pd.date_range(dates.min(), dates.max(), freq=config.rule)
    regions = weekly.index.get_level_values(config.region_col).unique()
    full_index = pd.MultiIndex.from_product(
        [regions, full_weeks], names=[config.region_col, config.date_col]
    )
    weekly = weekly.reindex(full_index)

    return weekly.reset_index().sort_values(
        [config.region_col, config.date_col], ignore_index=True
    )


def impute(df: pd.DataFrame, config: WeeklyConfig) -> pd.DataFrame:
    """Impute missing values.

    Strategy:
        - media columns (``sum_cols``): missing => 0 (no spend that week)
        - control columns (``mean_cols``): linear time interpolation within
          region, then edge fill (ffill/bfill) for leading/trailing gaps
    """
    _require_columns(df, [config.region_col, *config.sum_cols, *config.mean_cols])

    out = df.copy()
    if config.date_col in out.columns:
        out = out.sort_values([config.region_col, config.date_col], ignore_index=True)

    for col in config.sum_cols:
        out[col] = out[col].fillna(0.0)

    for col in config.mean_cols:
        out[col] = out.groupby(config.region_col)[col].transform(
            lambda s: s.interpolate(method="linear", limit_direction="both")
            .ffill()
            .bfill()
        )

    return out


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
    modeled = [outcome, *media, *controls]
    _require_columns(df, [config.date_col, config.region_col, *modeled])

    out = df.copy()
    # Deterministic integer code per region (sorted category order).
    out["region_idx"] = out[config.region_col].astype("category").cat.codes.astype(int)

    nan_cols = [c for c in modeled if out[c].isna().any()]
    if nan_cols:
        raise ValueError(f"NaN remains in modeled column(s): {nan_cols}; run impute() first")

    cols = [config.date_col, config.region_col, "region_idx", *modeled]
    return out[cols].reset_index(drop=True)

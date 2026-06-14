"""Unit tests for the synthetic MMM data generator."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from mmm.synthetic import (
    HierarchyLevelConfig,
    SyntheticMMMConfig,
    generate_hierarchical_mmm_data,
    save_synthetic_artifacts,
)


def test_hierarchical_generator_returns_balanced_panel_and_truth() -> None:
    cfg = SyntheticMMMConfig(
        weeks=24,
        hierarchy=(
            HierarchyLevelConfig("division", 2, beta_scale=0.05),
            HierarchyLevelConfig("region", 3, beta_scale=0.12),
        ),
        n_channels=4,
        seed=7,
    )

    synth = generate_hierarchical_mmm_data(cfg)

    assert synth.raw.shape[0] == cfg.weeks * 6
    assert synth.raw[cfg.region_col].nunique() == 6
    assert synth.raw["division"].nunique() == 2
    assert synth.raw["region_level"].nunique() == 3
    assert synth.true_params.shape[0] == 6 * cfg.n_channels
    assert set(synth.spend_cols) <= set(synth.raw.columns)
    assert np.isclose(synth.true_channel_share.sum(), 1.0)

    beta_by_region = synth.true_params.pivot(index=cfg.region_col, columns="channel", values="beta")
    assert (beta_by_region.std(axis=0) > 0.0).all()


def test_contribution_table_reconstructs_observed_outcome() -> None:
    cfg = SyntheticMMMConfig(
        weeks=18,
        hierarchy=(HierarchyLevelConfig("region", 3),),
        n_channels=3,
        seed=11,
    )
    synth = generate_hierarchical_mmm_data(cfg)

    keys = [cfg.date_col, cfg.region_col]
    if "region" in synth.true_contributions.columns and "region" not in keys:
        keys.append("region")
    merged = synth.raw.merge(
        synth.true_contributions,
        on=keys,
        how="inner",
        suffixes=("", "_truth"),
    )
    total = (
        merged["baseline"]
        + merged["trend_truth"]
        + merged["seasonal_truth"]
        + merged["noise"]
        + merged["media_total"]
    )
    if "price_index_effect" in merged:
        total = total + merged["price_index_effect"]
    if "promo_effect" in merged:
        total = total + merged["promo_effect"]

    np.testing.assert_allclose(merged[cfg.outcome].to_numpy(), total.to_numpy())


def test_transform_family_is_reflected_in_truth_schema() -> None:
    geo_log = generate_hierarchical_mmm_data(
        SyntheticMMMConfig(
            weeks=16,
            hierarchy=(HierarchyLevelConfig("region", 2),),
            n_channels=2,
            adstock_kind="geometric",
            saturation_kind="logistic",
            seed=3,
        )
    )
    wei_hill = generate_hierarchical_mmm_data(
        SyntheticMMMConfig(
            weeks=16,
            hierarchy=(HierarchyLevelConfig("region", 2),),
            n_channels=2,
            adstock_kind="weibull",
            saturation_kind="hill",
            seed=3,
        )
    )

    assert {"adstock_alpha", "sat_lam"} <= set(geo_log.true_params.columns)
    assert {"adstock_shape", "adstock_scale", "hill_kappa", "hill_slope"} <= set(
        wei_hill.true_params.columns
    )


def test_save_synthetic_artifacts_writes_expected_files(tmp_path) -> None:
    synth = generate_hierarchical_mmm_data(
        SyntheticMMMConfig(
            weeks=12,
            hierarchy=(HierarchyLevelConfig("region", 2),),
            n_channels=2,
            seed=5,
        )
    )

    paths = save_synthetic_artifacts(synth, tmp_path)

    for path in paths.values():
        assert path.exists()

    manifest = json.loads(paths["manifest_json"].read_text(encoding="utf-8"))
    assert manifest["spend_cols"] == synth.spend_cols
    assert pd.read_csv(paths["truth_params_csv"]).shape[0] == synth.true_params.shape[0]

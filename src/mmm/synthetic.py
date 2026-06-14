"""Synthetic hierarchical MMM data generation for model validation.

The generator is designed for *accuracy evaluation*, not just smoke tests:
it returns the observed panel plus the latent truth needed to score recovery of
channel coefficients, carryover, saturation, and contribution shares.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from .forward import apply_adstock, apply_saturation

AdstockKind = Literal["geometric", "weibull"]
SaturationKind = Literal["logistic", "hill"]

__all__ = [
    "HierarchyLevelConfig",
    "SyntheticMMMConfig",
    "SyntheticMMMData",
    "generate_hierarchical_mmm_data",
    "generate_dummy_mmm",
    "save_synthetic_artifacts",
]


@dataclass(frozen=True)
class HierarchyLevelConfig:
    """One hierarchy level contributing shared parameter offsets."""

    name: str
    n_nodes: int
    intercept_scale: float = 0.08
    beta_scale: float = 0.10
    adstock_scale: float = 0.04
    saturation_scale: float = 0.08
    spend_scale: float = 0.12


@dataclass(frozen=True)
class SyntheticMMMConfig:
    """Configuration for a hierarchical synthetic MMM panel."""

    weeks: int = 104
    hierarchy: tuple[HierarchyLevelConfig, ...] = (
        HierarchyLevelConfig("market", 4),
        HierarchyLevelConfig("region", 6, intercept_scale=0.10, beta_scale=0.12),
    )
    n_channels: int = 6
    seed: int = 123
    start_date: str = "2020-01-06"
    freq: str = "W-MON"
    outcome: str = "sales"
    region_col: str = "region"
    date_col: str = "date"
    baseline_level: float = 5.0
    seasonal_amp: float = 0.6
    trend_slope: float = 0.02
    noise_sigma: float = 0.25
    adstock_kind: AdstockKind = "geometric"
    saturation_kind: SaturationKind = "logistic"
    adstock_l_max: int = 4
    channel_names: tuple[str, ...] | None = None
    include_price_control: bool = True
    include_promo_control: bool = True

    def resolved_channel_names(self) -> list[str]:
        if self.channel_names is not None:
            if len(self.channel_names) != self.n_channels:
                raise ValueError("channel_names length must match n_channels")
            return list(self.channel_names)
        return [f"spend_ch_{i + 1}" for i in range(self.n_channels)]

    @property
    def n_leaf_regions(self) -> int:
        total = 1
        for level in self.hierarchy:
            total *= level.n_nodes
        return total


@dataclass(frozen=True)
class SyntheticMMMData:
    """Generated dataset plus ground truth needed for recovery scoring."""

    config: SyntheticMMMConfig
    raw: pd.DataFrame
    spend_cols: list[str]
    control_cols: list[str]
    hierarchy_cols: list[str]
    true_params: pd.DataFrame
    true_contributions: pd.DataFrame
    true_channel_share: np.ndarray
    true_effect_share_by_region: pd.DataFrame
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def n_regions(self) -> int:
        return int(self.raw[self.config.region_col].nunique())

    @property
    def n_channels(self) -> int:
        return len(self.spend_cols)


def _node_offsets(
    rng: np.random.Generator, level: HierarchyLevelConfig, n_channels: int
) -> dict[str, np.ndarray]:
    return {
        "intercept": rng.normal(0.0, level.intercept_scale, size=level.n_nodes),
        "beta": rng.normal(0.0, level.beta_scale, size=(level.n_nodes, n_channels)),
        "adstock": rng.normal(0.0, level.adstock_scale, size=(level.n_nodes, n_channels)),
        "saturation": rng.normal(0.0, level.saturation_scale, size=(level.n_nodes, n_channels)),
        "spend": rng.normal(0.0, level.spend_scale, size=(level.n_nodes, n_channels)),
    }


def _global_parameters(
    cfg: SyntheticMMMConfig, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    n_channels = cfg.n_channels
    params: dict[str, np.ndarray] = {
        "beta": rng.uniform(0.6, 1.8, size=n_channels),
        "spend_base": rng.uniform(80.0, 180.0, size=n_channels),
        "spend_vol": rng.uniform(10.0, 35.0, size=n_channels),
        "campaign_prob": rng.uniform(0.03, 0.08, size=n_channels),
        "campaign_lift": rng.uniform(120.0, 480.0, size=n_channels),
    }
    if cfg.adstock_kind == "geometric":
        params["adstock_alpha"] = rng.uniform(0.15, 0.75, size=n_channels)
    else:
        params["adstock_shape"] = rng.uniform(1.2, 2.8, size=n_channels)
        params["adstock_scale"] = rng.uniform(1.5, max(float(cfg.adstock_l_max), 2.0), size=n_channels)
    if cfg.saturation_kind == "logistic":
        params["sat_lam"] = rng.uniform(0.8, 3.0, size=n_channels)
    else:
        params["hill_kappa"] = rng.uniform(0.15, 0.7, size=n_channels)
        params["hill_slope"] = rng.uniform(0.8, 2.0, size=n_channels)
    return params


def _apply_leaf_variation(
    cfg: SyntheticMMMConfig,
    base: dict[str, np.ndarray],
    offsets: list[dict[str, np.ndarray]],
    path: tuple[int, ...],
) -> dict[str, np.ndarray]:
    n_channels = cfg.n_channels
    beta_log = np.log(base["beta"])
    spend_log = np.log(base["spend_base"])
    intercept_shift = 0.0
    adstock_shift = np.zeros(n_channels, dtype=float)
    saturation_shift = np.zeros(n_channels, dtype=float)
    for depth, node_idx in enumerate(path):
        off = offsets[depth]
        intercept_shift += float(off["intercept"][node_idx])
        beta_log = beta_log + off["beta"][node_idx]
        spend_log = spend_log + off["spend"][node_idx]
        adstock_shift = adstock_shift + off["adstock"][node_idx]
        saturation_shift = saturation_shift + off["saturation"][node_idx]

    leaf: dict[str, np.ndarray] = {
        "beta": np.exp(beta_log),
        "spend_base": np.exp(spend_log),
        "spend_vol": base["spend_vol"].copy(),
        "campaign_prob": base["campaign_prob"].copy(),
        "campaign_lift": base["campaign_lift"].copy(),
        "intercept_multiplier": np.array([np.exp(intercept_shift)], dtype=float),
    }
    if cfg.adstock_kind == "geometric":
        leaf["adstock_alpha"] = np.clip(base["adstock_alpha"] + adstock_shift, 0.02, 0.95)
    else:
        leaf["adstock_shape"] = np.clip(np.exp(np.log(base["adstock_shape"]) + adstock_shift), 0.6, 6.0)
        leaf["adstock_scale"] = np.clip(
            np.exp(np.log(base["adstock_scale"]) + 0.5 * adstock_shift),
            0.5,
            max(float(cfg.adstock_l_max) * 2.0, 2.0),
        )
    if cfg.saturation_kind == "logistic":
        leaf["sat_lam"] = np.clip(np.exp(np.log(base["sat_lam"]) + saturation_shift), 0.2, 6.0)
    else:
        leaf["hill_kappa"] = np.clip(
            np.exp(np.log(base["hill_kappa"]) + saturation_shift), 0.02, 2.0
        )
        leaf["hill_slope"] = np.clip(
            np.exp(np.log(base["hill_slope"]) + 0.5 * saturation_shift), 0.3, 4.0
        )
    return leaf


def _iter_leaf_paths(hierarchy: tuple[HierarchyLevelConfig, ...]) -> list[tuple[int, ...]]:
    paths = [()]
    for level in hierarchy:
        paths = [(*prefix, idx) for prefix in paths for idx in range(level.n_nodes)]
    return paths


def _resolved_hierarchy_columns(
    hierarchy: tuple[HierarchyLevelConfig, ...], region_col: str, outcome: str, date_col: str
) -> list[str]:
    used = {region_col, outcome, date_col}
    cols: list[str] = []
    for level in hierarchy:
        name = level.name
        if name in used:
            name = f"{name}_level"
        while name in used:
            name = f"{name}_node"
        cols.append(name)
        used.add(name)
    return cols


def generate_hierarchical_mmm_data(cfg: SyntheticMMMConfig) -> SyntheticMMMData:
    """Generate a hierarchical synthetic panel and its latent truth tables."""
    if cfg.weeks < 8:
        raise ValueError("weeks must be >= 8")
    if cfg.adstock_l_max < 1:
        raise ValueError("adstock_l_max must be >= 1")
    if not cfg.hierarchy:
        raise ValueError("hierarchy must contain at least one level")

    rng = np.random.default_rng(cfg.seed)
    spend_cols = cfg.resolved_channel_names()
    control_cols = []
    if cfg.include_price_control:
        control_cols.append("price_index")
    if cfg.include_promo_control:
        control_cols.append("promo")
    hierarchy_cols = _resolved_hierarchy_columns(
        cfg.hierarchy, cfg.region_col, cfg.outcome, cfg.date_col
    )

    base = _global_parameters(cfg, rng)
    offsets = [_node_offsets(rng, level, cfg.n_channels) for level in cfg.hierarchy]
    dates = pd.date_range(pd.Timestamp(cfg.start_date), periods=cfg.weeks, freq=cfg.freq)
    week_idx = np.arange(cfg.weeks, dtype=float)
    seasonal = cfg.seasonal_amp * np.sin(2.0 * np.pi * week_idx / 52.0)
    trend = cfg.trend_slope * (week_idx / max(cfg.weeks - 1, 1))

    raw_blocks: list[pd.DataFrame] = []
    params_rows: list[dict[str, object]] = []
    contrib_blocks: list[pd.DataFrame] = []
    region_effect_rows: list[dict[str, object]] = []

    leaf_paths = _iter_leaf_paths(cfg.hierarchy)
    for leaf_id, path in enumerate(leaf_paths):
        nodes = {
            col: f"{level.name}_{node_idx}"
            for col, level, node_idx in zip(hierarchy_cols, cfg.hierarchy, path)
        }
        region_name = "__".join(nodes[col] for col in hierarchy_cols)
        leaf = _apply_leaf_variation(cfg, base, offsets, path)
        baseline = cfg.baseline_level * float(leaf["intercept_multiplier"][0])

        spends = np.zeros((cfg.weeks, cfg.n_channels), dtype=float)
        for c in range(cfg.n_channels):
            level_shift = np.sin(2.0 * np.pi * week_idx / 13.0 + (leaf_id + c))
            spend = np.empty(cfg.weeks, dtype=float)
            spend[0] = max(0.0, leaf["spend_base"][c] + rng.normal(0.0, leaf["spend_vol"][c]))
            for t in range(1, cfg.weeks):
                innovation = rng.normal(0.0, leaf["spend_vol"][c])
                spend[t] = max(
                    0.0,
                    0.72 * spend[t - 1]
                    + 0.28 * leaf["spend_base"][c]
                    + 7.0 * level_shift[t]
                    + innovation,
                )
                if rng.random() < leaf["campaign_prob"][c]:
                    spend[t] += leaf["campaign_lift"][c] * rng.uniform(0.5, 1.3)
            spends[:, c] = spend

        media_scale = np.maximum(spends.max(axis=0), 1.0)
        transformed = np.empty_like(spends)
        for c in range(cfg.n_channels):
            scaled = spends[:, c] / media_scale[c]
            carry = apply_adstock(
                scaled,
                kind=cfg.adstock_kind,
                l_max=cfg.adstock_l_max,
                alpha=None if cfg.adstock_kind != "geometric" else float(leaf["adstock_alpha"][c]),
                shape=None if cfg.adstock_kind != "weibull" else float(leaf["adstock_shape"][c]),
                scale=None if cfg.adstock_kind != "weibull" else float(leaf["adstock_scale"][c]),
            )
            transformed[:, c] = apply_saturation(
                carry,
                kind=cfg.saturation_kind,
                lam=None if cfg.saturation_kind != "logistic" else float(leaf["sat_lam"][c]),
                slope=None if cfg.saturation_kind != "hill" else float(leaf["hill_slope"][c]),
                kappa=None if cfg.saturation_kind != "hill" else float(leaf["hill_kappa"][c]),
            )

        channel_contrib = transformed * leaf["beta"][None, :]
        total_media = channel_contrib.sum(axis=1)

        price = 1.0 + 0.03 * np.cos(2.0 * np.pi * week_idx / 26.0 + leaf_id / 3.0)
        price += rng.normal(0.0, 0.01, size=cfg.weeks)
        promo = rng.binomial(1, 0.10, size=cfg.weeks).astype(float)
        control_effect = np.zeros(cfg.weeks, dtype=float)
        if cfg.include_price_control:
            control_effect += -0.9 * (price - price.mean())
        if cfg.include_promo_control:
            control_effect += 0.18 * promo

        noise = rng.normal(0.0, cfg.noise_sigma, size=cfg.weeks)
        outcome = baseline + trend + seasonal + control_effect + total_media + noise

        block = {
            cfg.date_col: dates,
            cfg.region_col: region_name,
            cfg.outcome: outcome,
            "seasonal": seasonal,
            "trend": trend,
        }
        block.update(nodes)
        if cfg.include_price_control:
            block["price_index"] = price
        if cfg.include_promo_control:
            block["promo"] = promo
        for c, col in enumerate(spend_cols):
            block[col] = spends[:, c]
        raw_blocks.append(pd.DataFrame(block))

        contrib_block = pd.DataFrame(
            {
                cfg.date_col: dates,
                cfg.region_col: region_name,
                **nodes,
                "baseline": np.full(cfg.weeks, baseline, dtype=float),
                "trend": trend,
                "seasonal": seasonal,
                "noise": noise,
                "media_total": total_media,
            }
        )
        if cfg.include_price_control:
            contrib_block["price_index_effect"] = -0.9 * (price - price.mean())
        if cfg.include_promo_control:
            contrib_block["promo_effect"] = 0.18 * promo
        for c, col in enumerate(spend_cols):
            contrib_block[f"{col}_contribution"] = channel_contrib[:, c]
            contrib_block[f"{col}_transformed"] = transformed[:, c]
        contrib_blocks.append(contrib_block)

        share = channel_contrib.mean(axis=0)
        share = share / share.sum()
        region_effect = {cfg.region_col: region_name, **nodes}
        for c, col in enumerate(spend_cols):
            region_effect[f"{col}_share"] = float(share[c])
        region_effect_rows.append(region_effect)

        for c, col in enumerate(spend_cols):
            row: dict[str, object] = {
                cfg.region_col: region_name,
                "channel": col,
                "beta": float(leaf["beta"][c]),
                "media_scale": float(media_scale[c]),
                **nodes,
            }
            if cfg.adstock_kind == "geometric":
                row["adstock_alpha"] = float(leaf["adstock_alpha"][c])
            else:
                row["adstock_shape"] = float(leaf["adstock_shape"][c])
                row["adstock_scale"] = float(leaf["adstock_scale"][c])
            if cfg.saturation_kind == "logistic":
                row["sat_lam"] = float(leaf["sat_lam"][c])
            else:
                row["hill_kappa"] = float(leaf["hill_kappa"][c])
                row["hill_slope"] = float(leaf["hill_slope"][c])
            params_rows.append(row)

    raw = pd.concat(raw_blocks, ignore_index=True).sort_values(
        [cfg.region_col, cfg.date_col], ignore_index=True
    )
    true_params = pd.DataFrame(params_rows)
    true_contributions = pd.concat(contrib_blocks, ignore_index=True).sort_values(
        [cfg.region_col, cfg.date_col], ignore_index=True
    )
    true_effect_share_by_region = pd.DataFrame(region_effect_rows).sort_values(
        cfg.region_col, ignore_index=True
    )

    mean_channel_contrib = np.array(
        [
            float(true_contributions[f"{col}_contribution"].mean())
            for col in spend_cols
        ],
        dtype=float,
    )
    true_channel_share = mean_channel_contrib / mean_channel_contrib.sum()

    metadata: dict[str, object] = {
        "adstock_kind": cfg.adstock_kind,
        "saturation_kind": cfg.saturation_kind,
        "adstock_l_max": cfg.adstock_l_max,
        "n_regions": cfg.n_leaf_regions,
        "signal_to_noise": float(mean_channel_contrib.sum() / max(cfg.noise_sigma, 1e-8)),
    }
    return SyntheticMMMData(
        config=cfg,
        raw=raw,
        spend_cols=spend_cols,
        control_cols=control_cols,
        hierarchy_cols=hierarchy_cols,
        true_params=true_params,
        true_contributions=true_contributions,
        true_channel_share=true_channel_share,
        true_effect_share_by_region=true_effect_share_by_region,
        metadata=metadata,
    )


def generate_dummy_mmm(
    weeks: int = 104,
    n_regions: int = 47,
    n_channels: int = 6,
    *,
    seed: int = 123,
    baseline_level: float = 5.0,
    seasonal_amp: float = 0.5,
    noise_sigma: float = 0.3,
    adstock_kind: AdstockKind = "geometric",
    saturation_kind: SaturationKind = "hill",
    adstock_l_max: int = 4,
) -> SyntheticMMMData:
    """Backward-compatible wrapper used by the demo / E2E scripts."""
    hierarchy = (HierarchyLevelConfig("region", n_regions),)
    cfg = SyntheticMMMConfig(
        weeks=weeks,
        hierarchy=hierarchy,
        n_channels=n_channels,
        seed=seed,
        baseline_level=baseline_level,
        seasonal_amp=seasonal_amp,
        noise_sigma=noise_sigma,
        adstock_kind=adstock_kind,
        saturation_kind=saturation_kind,
        adstock_l_max=adstock_l_max,
    )
    return generate_hierarchical_mmm_data(cfg)


def save_synthetic_artifacts(data: SyntheticMMMData, outdir: str | Path) -> dict[str, Path]:
    """Persist the synthetic panel and ground truth for offline evaluation."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "raw_csv": out / "synthetic_raw.csv",
        "truth_params_csv": out / "synthetic_truth_params.csv",
        "truth_contrib_csv": out / "synthetic_truth_contributions.csv",
        "truth_share_csv": out / "synthetic_truth_channel_share.csv",
        "manifest_json": out / "synthetic_manifest.json",
    }
    data.raw.to_csv(paths["raw_csv"], index=False)
    data.true_params.to_csv(paths["truth_params_csv"], index=False)
    data.true_contributions.to_csv(paths["truth_contrib_csv"], index=False)
    data.true_effect_share_by_region.to_csv(paths["truth_share_csv"], index=False)
    manifest = {
        "config": asdict(data.config),
        "spend_cols": data.spend_cols,
        "control_cols": data.control_cols,
        "hierarchy_cols": data.hierarchy_cols,
        "true_channel_share": data.true_channel_share.tolist(),
        "metadata": data.metadata,
    }
    paths["manifest_json"].write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return paths

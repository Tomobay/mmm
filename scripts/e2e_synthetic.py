"""End-to-end run of the MMM pipeline on synthetic panel data.

Drives the full pipeline ``preprocess -> eda -> model.fit -> optimize`` against
a hierarchical, multi-region, carryover+saturation synthetic data generator and
reports whether the pipeline (a) runs cleanly and (b) recovers the data-generating
structure (channel importance ranking, lag-4 carryover, control sign).

Synthetic design (per the requested spec):
    - weekly data, 104 weeks (2 years), W-MON anchored
    - 47 regions (region_0 .. region_46), partial-pooled coefficients
    - 6 channels (ch_1 .. ch_6)
    - geometric (Koyck) adstock with carryover up to 4 weeks
    - Hill saturation per channel
    - regional jitter on betas / decay (exercises partial pooling)

Deviation from the literal spec, by design: the requested generator's media
amplitude (Hill ``a`` ~ 1, ``beta`` ~ 1) is ~18 at most against a baseline of
~1000 with noise sigma ~50, i.e. signal << noise, which makes identifiability
*impossible in principle*. We keep the structure (104w / 47r / 6ch / lag-4 /
geometric adstock / Hill / hierarchy) but scale the effect amplitude so media is
a meaningful share of sales, so the "recover the truth" check is actually
testable. Everything else follows the spec.

Run:
    python scripts/e2e_synthetic.py            # full 47-region fit (slow)
    python scripts/e2e_synthetic.py --quick    # fewer regions / draws for a smoke run
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

# Allow running from the repo root without installing the package.
sys.path.insert(0, "src")

from mmm.eda import ccf_lags, correlation_matrix, recommend_shrinkage, vif  # noqa: E402
from mmm.model import (  # noqa: E402
    MMMConfig,
    build_model,
    fit,
    posterior_predictive_check,
)
from mmm.optimize import BudgetConstraint, optimize_budget  # noqa: E402
from mmm.preprocess import WeeklyConfig, build_model_frame, impute, to_weekly  # noqa: E402


@dataclass(frozen=True)
class Synth:
    """Synthetic dataset plus the ground truth needed for the recovery checks."""

    raw: pd.DataFrame
    spend_cols: list[str]
    true_channel_share: np.ndarray  # (C,) mean media contribution share per channel
    true_decay: np.ndarray  # (C,) global geometric decay
    n_regions: int
    n_channels: int


def generate_dummy_mmm(
    weeks: int = 104,
    n_regions: int = 47,
    n_channels: int = 6,
    *,
    seed: int = 123,
    baseline_level: float = 5.0,
    seasonal_amp: float = 0.5,
    noise_sigma: float = 0.3,
) -> Synth:
    """Generate a hierarchical MMM panel with carryover + Hill saturation.

    Returns a long ``(region, date)`` frame with ``spend_ch_i``, a ``seasonal``
    control, and ``sales`` — plus the ground-truth channel importance shares used
    for the identifiability check.

    Scale note: the outcome is kept at O(1)-O(10) (baseline ~5) so it matches the
    model's coefficient priors (``beta_mu ~ N(0, ~1)``, ``gamma ~ N(0, 1)`` on
    standardized regressors, saturation output in ``[0, 1)``). The literal spec's
    absolute magnitudes (baseline ~1000) are arbitrary level shifts that the
    intercept absorbs, but their *amplitudes* (~100-190) exceed what those priors
    can represent, which underfits and breaks sampling — so we rescale while
    preserving every structural feature (104w / 47r / 6ch / lag-4 / Hill / hierarchy).
    """
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2020-01-06")  # a Monday
    dates = pd.date_range(start, periods=weeks, freq="W-MON")

    # Global (pooled) channel parameters.
    global_beta = rng.uniform(0.5, 2.0, size=n_channels)
    global_decay = rng.uniform(0.2, 0.6, size=n_channels)  # geometric carryover
    hill_a = rng.uniform(1.0, 2.5, size=n_channels)  # per-channel max saturated effect
    hill_b = rng.uniform(50.0, 200.0, size=n_channels)
    hill_n = rng.uniform(1.0, 2.0, size=n_channels)

    week_idx = np.arange(weeks)
    seasonal = seasonal_amp * np.sin(2.0 * np.pi * week_idx / 52.0)  # annual seasonality

    frames: list[pd.DataFrame] = []
    contrib_accum = np.zeros(n_channels)  # for the true importance share
    for r in range(n_regions):
        # Region-level shifts -> partial pooling target.
        beta_r = global_beta * (1.0 + rng.normal(0.0, 0.1, size=n_channels))
        decay_r = np.clip(global_decay + rng.normal(0.0, 0.05, size=n_channels), 0.05, 0.9)
        baseline = baseline_level + rng.normal(0.0, 0.1 * baseline_level)

        # Channel spends: random walk + occasional campaign spikes.
        spends = np.zeros((weeks, n_channels))
        for m in range(n_channels):
            s = 100.0 + rng.normal(0.0, 10.0)
            for t in range(weeks):
                s = max(0.0, s + rng.normal(0.0, 20.0))
                if rng.random() < 0.05:
                    s += rng.uniform(200.0, 800.0)
                spends[t, m] = s

        # Geometric (Koyck) adstock.
        adstock = np.zeros_like(spends)
        for m in range(n_channels):
            d = decay_r[m]
            for t in range(weeks):
                adstock[t, m] = spends[t, m] + (d * adstock[t - 1, m] if t > 0 else 0.0)

        # Hill saturation: a * x^n / (x^n + b^n).
        sat = np.zeros_like(adstock)
        for m in range(n_channels):
            x = adstock[:, m]
            sat[:, m] = hill_a[m] * x**hill_n[m] / (x**hill_n[m] + hill_b[m] ** hill_n[m])

        channel_contrib = beta_r * sat  # (W, C)
        contrib_accum += channel_contrib.mean(axis=0)
        sales = (
            baseline
            + seasonal
            + channel_contrib.sum(axis=1)
            + rng.normal(0.0, noise_sigma, size=weeks)
        )

        block = {"date": dates, "region": f"region_{r}", "seasonal": seasonal, "sales": sales}
        for m in range(n_channels):
            block[f"spend_ch_{m + 1}"] = spends[:, m]
        frames.append(pd.DataFrame(block))

    raw = pd.concat(frames, ignore_index=True)
    spend_cols = [f"spend_ch_{m + 1}" for m in range(n_channels)]
    mean_contrib = contrib_accum / n_regions
    true_share = mean_contrib / mean_contrib.sum()
    return Synth(
        raw=raw.sort_values(["region", "date"], ignore_index=True),
        spend_cols=spend_cols,
        true_channel_share=true_share,
        true_decay=global_decay,
        n_regions=n_regions,
        n_channels=n_channels,
    )


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation (no scipy dependency needed for length-6 vectors)."""
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def _estimated_channel_share(idata, model_frame: pd.DataFrame, cfg: MMMConfig) -> np.ndarray:
    """Posterior-mean media contribution share per channel.

    Uses posterior-mean ``beta`` (region x channel) times the channel's mean
    saturated response proxy (the max-scaled spend feeds the same monotone
    saturation), aggregated to a per-channel importance the same way the truth is
    aggregated. This is a *ranking* proxy, robust to the parameterization gap
    between generator and model.
    """
    beta = idata.posterior["beta"].mean(dim=("chain", "draw")).to_numpy()  # (R, C)
    scale = idata.constant_data["media_scale"].to_numpy()  # (C,)
    shares = np.zeros(len(cfg.media))
    for c, ch in enumerate(cfg.media):
        pressure = model_frame.groupby("region")[ch].mean().to_numpy() / scale[c]
        # Mean regional response proxy (monotone in spend) weighted by beta.
        shares[c] = float(np.mean(beta[:, c] * pressure))
    return shares / shares.sum()


def _banner(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="small fit for a fast smoke run")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--regions", type=int, default=None, help="override region count")
    parser.add_argument("--draws", type=int, default=None)
    parser.add_argument("--tune", type=int, default=None)
    parser.add_argument("--chains", type=int, default=None)
    parser.add_argument(
        "--target-accept",
        type=float,
        default=0.95,
        help="NUTS target_accept; raise toward 0.99 to tame hierarchical-funnel divergences.",
    )
    parser.add_argument(
        "--pooling",
        choices=("partial", "complete"),
        default="partial",
        help="beta pooling (PLAN §8). 'complete' drops the per-region funnel and is the "
        "robust setting at ~47 regions where 'partial' diverges hard.",
    )
    parser.add_argument(
        "--beta-sigma-scale",
        type=float,
        default=0.25,
        help="hyper-prior scale on per-channel beta_sigma (partial pooling only); "
        "tighten to shrink funnel depth.",
    )
    parser.add_argument(
        "--saturation",
        choices=("logistic", "hill"),
        default="logistic",
        help="saturation family. 'logistic' (default) has one shape param vs Hill's "
        "two, removing the beta/slope/kappa ridge that drives divergences (PLAN §8).",
    )
    parser.add_argument(
        "--adstock", choices=("geometric", "weibull"), default="geometric",
    )
    args = parser.parse_args()

    n_regions = args.regions if args.regions is not None else (8 if args.quick else 47)
    d_draws, d_tune, d_chains = (200, 200, 2) if args.quick else (500, 1000, 2)
    draws = args.draws if args.draws is not None else d_draws
    tune = args.tune if args.tune is not None else d_tune
    chains = args.chains if args.chains is not None else d_chains

    t0 = time.time()
    _banner("1. SYNTHETIC DATA  (104 weeks x N regions x 6 channels, lag-4, Hill)")
    synth = generate_dummy_mmm(n_regions=n_regions, seed=args.seed)
    raw = synth.raw
    print(f"rows={len(raw):,}  regions={synth.n_regions}  channels={synth.n_channels}")
    print(f"weeks={raw['date'].nunique()}  date range {raw['date'].min().date()} .. "
          f"{raw['date'].max().date()}")
    print("true channel importance share (ground truth):")
    for c, sh in enumerate(synth.true_channel_share):
        print(f"  ch_{c + 1}: {sh:6.1%}   decay={synth.true_decay[c]:.2f}")

    _banner("2. PREPROCESS  (to_weekly -> impute -> build_model_frame)")
    wcfg = WeeklyConfig(sum_cols=(*synth.spend_cols, "sales"), mean_cols=("seasonal",))
    weekly = to_weekly(raw, wcfg)
    weekly = impute(weekly, wcfg)
    frame = build_model_frame(
        weekly, outcome="sales", media=synth.spend_cols, controls=["seasonal"], config=wcfg
    )
    print(f"model frame: {frame.shape[0]:,} rows, "
          f"{frame['region_idx'].nunique()} regions, columns={list(frame.columns)}")
    print(f"NaNs in modeled columns: {int(frame[synth.spend_cols + ['sales']].isna().sum().sum())}")

    _banner("3. EDA  (correlation / VIF / CCF lag detection / shrinkage)")
    corr = correlation_matrix(frame, synth.spend_cols)
    off_diag = corr.to_numpy()[~np.eye(len(synth.spend_cols), dtype=bool)]
    print(f"max |off-diagonal channel corr| = {np.abs(off_diag).max():.3f}")
    vif_tbl = vif(frame, synth.spend_cols)
    print("VIF:\n" + vif_tbl.to_string(index=False))
    shrink = recommend_shrinkage(vif_tbl)
    print(f"recommended coef_shrinkage from VIF: {shrink:.3f}")
    print("CCF (channel leads sales) peak lag per channel — expect carryover within 0..4:")
    one_region = frame[frame["region"] == "region_0"]
    for ch in synth.spend_cols:
        c = ccf_lags(one_region["sales"], one_region[ch], max_lag=6)
        peak = c.loc[c["ccf"].abs().idxmax()]
        print(f"  {ch}: peak lag={int(peak['lag'])}  ccf={peak['ccf']:+.3f}")

    _banner(
        f"4. MODEL FIT  (NUTS draws={draws} tune={tune} chains={chains} "
        f"target_accept={args.target_accept} pooling={args.pooling} "
        f"beta_sigma_scale={args.beta_sigma_scale}) — slow part"
    )
    cfg = MMMConfig(
        outcome="sales",
        media=synth.spend_cols,
        controls=["seasonal"],
        adstock_kind=args.adstock,
        saturation_kind=args.saturation,
        adstock_max_lag=4,
        coef_shrinkage=shrink,
        pooling=args.pooling,
        beta_sigma_scale=args.beta_sigma_scale,
    )
    t_fit = time.time()
    idata = fit(
        frame, cfg,
        draws=draws, tune=tune, chains=chains, cores=chains,
        target_accept=args.target_accept, random_seed=args.seed, progressbar=False,
    )
    n_div = int(idata.sample_stats["diverging"].to_numpy().sum())
    print(f"sampling completed in {time.time() - t_fit:.1f}s  (divergences={n_div})")

    import arviz as az

    conv_vars = ["beta_mu", "sigma"] if args.pooling == "complete" else [
        "beta_mu", "beta_sigma", "sigma"
    ]
    summ = az.summary(idata, var_names=conv_vars)
    max_rhat = float(summ["r_hat"].max())
    min_ess = float(summ["ess_bulk"].min())
    print(f"convergence: max R-hat={max_rhat:.3f}  min ESS(bulk)={min_ess:.0f}")

    _banner("5. IDENTIFIABILITY  (recover channel importance ranking + PPC fit)")
    est_share = _estimated_channel_share(idata, frame, cfg)
    rho = _spearman(synth.true_channel_share, est_share)
    print("channel importance: truth vs estimate")
    for c in range(synth.n_channels):
        print(f"  ch_{c + 1}: true={synth.true_channel_share[c]:6.1%}  est={est_share[c]:6.1%}")
    print(f"Spearman rank correlation (truth vs estimate) = {rho:+.3f}")
    # fit() only draws the posterior; generate the posterior predictive for the PPC.
    import pymc as pm

    with build_model(frame, cfg):
        pm.sample_posterior_predictive(
            idata, random_seed=args.seed, progressbar=False, extend_inferencedata=True
        )
    ppc = posterior_predictive_check(idata)
    print(f"PPC: r2={ppc['r2']:.3f}  rmse={ppc['rmse']:.2f}  "
          f"coverage={ppc['coverage']:.2%}  mean_residual={ppc['mean_residual']:+.3f}")

    _banner("6. BUDGET OPTIMIZATION  (allocate total across 6 channels, SLSQP)")
    region_total = frame.groupby("region")[synth.spend_cols].sum().sum(axis=1).mean()
    total = float(region_total)
    alloc = optimize_budget(idata, BudgetConstraint(total=total), region="region_0")
    print(f"total budget (avg regional historical spend) = {total:,.0f}")
    print(alloc.to_string(index=False))
    mroi = alloc["marginal_roi"].to_numpy()
    print(f"marginal ROI spread at optimum (max-min) = {mroi.max() - mroi.min():.2e} "
          "(small => interior optimum equalizes marginal ROI)")

    _banner("E2E SUMMARY")
    checks = {
        "pipeline ran end-to-end": True,
        "no NaN in model frame": int(frame[synth.spend_cols + ["sales"]].isna().sum().sum()) == 0,
        "sampler converged (R-hat<1.1)": max_rhat < 1.1,
        "channel ranking recovered (Spearman>0.6)": rho > 0.6,
        "PPC fit good (r2>0.7)": ppc["r2"] > 0.7,
        "budget fully allocated": abs(alloc["spend"].sum() - total) < 1e-3 * total,
    }
    for name, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    print(f"\ntotal wall time: {time.time() - t0:.1f}s")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())

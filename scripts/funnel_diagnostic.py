"""Localize the source of NUTS divergences in the hierarchical MMM (PLAN §8).

This is a *diagnostic*, not a deliverable: it fits one configuration with
adequate warmup and prints per-parameter convergence diagnostics so we can see
*which* parameter block funnels — rather than guessing. It separates the
"structural funnel" question from the "too-short warmup" confound by using a
real tune length.

Usage:
    python scripts/funnel_diagnostic.py --pooling complete --saturation hill \
        --regions 6 --weeks 60 --tune 1000 --draws 500 --target-accept 0.95
"""

from __future__ import annotations

import argparse
import sys
import time

sys.path.insert(0, "src")

from e2e_synthetic import generate_dummy_mmm  # noqa: E402

from mmm.eda import recommend_shrinkage, vif  # noqa: E402
from mmm.model import MMMConfig, fit  # noqa: E402
from mmm.preprocess import WeeklyConfig, build_model_frame, impute, to_weekly  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pooling", choices=("partial", "complete"), default="complete")
    parser.add_argument("--saturation", choices=("hill", "logistic"), default="hill")
    parser.add_argument("--adstock", choices=("geometric", "weibull"), default="geometric")
    parser.add_argument("--regions", type=int, default=6)
    parser.add_argument("--weeks", type=int, default=60)
    parser.add_argument("--tune", type=int, default=1000)
    parser.add_argument("--draws", type=int, default=500)
    parser.add_argument("--chains", type=int, default=2)
    parser.add_argument("--target-accept", type=float, default=0.95)
    parser.add_argument("--beta-sigma-scale", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    import arviz as az

    print(
        f"=== funnel diagnostic: pooling={args.pooling} sat={args.saturation} "
        f"adstock={args.adstock} regions={args.regions} weeks={args.weeks} "
        f"tune={args.tune} draws={args.draws} ta={args.target_accept} "
        f"beta_sigma_scale={args.beta_sigma_scale} ==="
    )

    synth = generate_dummy_mmm(weeks=args.weeks, n_regions=args.regions, seed=args.seed)
    wcfg = WeeklyConfig(sum_cols=(*synth.spend_cols, "sales"), mean_cols=("seasonal",))
    frame = build_model_frame(
        impute(to_weekly(synth.raw, wcfg), wcfg),
        outcome="sales", media=synth.spend_cols, controls=["seasonal"], config=wcfg,
    )
    shrink = recommend_shrinkage(vif(frame, synth.spend_cols))
    cfg = MMMConfig(
        outcome="sales", media=synth.spend_cols, controls=["seasonal"],
        adstock_kind=args.adstock, saturation_kind=args.saturation, adstock_max_lag=4,
        coef_shrinkage=shrink, pooling=args.pooling,
        beta_sigma_scale=args.beta_sigma_scale,
    )

    t0 = time.time()
    idata = fit(
        frame, cfg, draws=args.draws, tune=args.tune, chains=args.chains, cores=args.chains,
        target_accept=args.target_accept, random_seed=args.seed, progressbar=False,
    )
    n_samples = args.draws * args.chains
    n_div = int(idata.sample_stats["diverging"].to_numpy().sum())
    print(f"\nsampled in {time.time() - t0:.1f}s   divergences={n_div}/{n_samples} "
          f"({n_div / n_samples:.0%})")

    # Full per-parameter diagnostics — the evidence that localizes the funnel.
    summ = az.summary(idata)
    summ = summ[["mean", "sd", "r_hat", "ess_bulk", "ess_tail"]]
    print(f"\noverall: max R-hat={summ['r_hat'].max():.3f}  "
          f"min ESS(bulk)={summ['ess_bulk'].min():.0f}")

    print("\n--- worst 12 parameters by R-hat (funnel source piles up here) ---")
    print(summ.sort_values("r_hat", ascending=False).head(12).to_string())

    print("\n--- lowest 12 parameters by ESS(bulk) ---")
    print(summ.sort_values("ess_bulk").head(12).to_string())

    # Per-block rollup: group params by their base name (strip the [index]).
    summ = summ.copy()
    summ["block"] = [name.split("[")[0] for name in summ.index]
    rollup = summ.groupby("block").agg(
        max_rhat=("r_hat", "max"), min_ess=("ess_bulk", "min"), n=("r_hat", "size")
    )
    print("\n--- per-block rollup (sorted worst R-hat first) ---")
    print(rollup.sort_values("max_rhat", ascending=False).to_string())

    # Divergence localization for the scale (sigma) hyper-parameters: a funnel
    # shows divergences concentrating at *small* values of the offending sigma.
    if "diverging" in idata.sample_stats:
        div_mask = idata.sample_stats["diverging"].to_numpy().reshape(-1)
        post = idata.posterior
        print("\n--- sigma hyper-params: mean at divergent vs non-divergent draws ---")
        for name in ("intercept_sigma", "beta_sigma", "sigma"):
            if name not in post:
                continue
            vals = post[name].to_numpy()
            flat = vals.reshape(div_mask.size, -1)  # (S, k)
            for j in range(flat.shape[1]):
                col = flat[:, j]
                dv = col[div_mask].mean() if div_mask.any() else float("nan")
                nd = col[~div_mask].mean() if (~div_mask).any() else float("nan")
                label = name if flat.shape[1] == 1 else f"{name}[{j}]"
                print(f"  {label:20s}  divergent_mean={dv:8.4f}  clean_mean={nd:8.4f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

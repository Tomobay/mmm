"""Thin operational entry point: synthetic data -> pipeline -> artifacts (PLAN §9).

A self-contained, reproducible run used by the Docker ``CMD`` and the scheduled
retraining workflow. It generates a synthetic hierarchical panel (no external
data needed), runs the library pipeline with the recommended convergent setting
(logistic saturation; see PLAN §8), and writes versioned artifacts.

    python scripts/run_demo.py --outdir artifacts --quick

For real operations, replace ``generate_dummy_mmm`` + preprocess with your own
data loader and call ``mmm.pipeline.run_pipeline`` directly.
"""

from __future__ import annotations

import argparse
import sys

sys.path.insert(0, "src")

from e2e_synthetic import generate_dummy_mmm  # noqa: E402

from mmm.eda import recommend_shrinkage, vif  # noqa: E402
from mmm.model import MMMConfig  # noqa: E402
from mmm.pipeline import run_pipeline, save_artifacts  # noqa: E402
from mmm.preprocess import WeeklyConfig, build_model_frame, impute, to_weekly  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", default="artifacts", help="where to write artifacts")
    parser.add_argument("--quick", action="store_true", help="small fit for a fast smoke run")
    parser.add_argument("--regions", type=int, default=None)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    n_regions = args.regions if args.regions is not None else (6 if args.quick else 20)
    draws, tune, chains = (150, 400, 2) if args.quick else (500, 1000, 2)

    synth = generate_dummy_mmm(n_regions=n_regions, seed=args.seed)
    wcfg = WeeklyConfig(sum_cols=(*synth.spend_cols, "sales"), mean_cols=("seasonal",))
    frame = build_model_frame(
        impute(to_weekly(synth.raw, wcfg), wcfg),
        outcome="sales", media=synth.spend_cols, controls=["seasonal"], config=wcfg,
    )
    cfg = MMMConfig(
        outcome="sales", media=synth.spend_cols, controls=["seasonal"],
        adstock_kind="geometric", saturation_kind="logistic", adstock_max_lag=4,
        coef_shrinkage=recommend_shrinkage(vif(frame, synth.spend_cols)),
        pooling="partial",
    )
    total = float(frame.groupby("region")[synth.spend_cols].sum().sum(axis=1).mean())

    print(f"running pipeline: {n_regions} regions, draws={draws} tune={tune} -> {args.outdir}")
    result = run_pipeline(
        frame, cfg, draws=draws, tune=tune, chains=chains, target_accept=0.95,
        random_seed=args.seed, budget_total=total, budget_region="region_0",
    )
    paths = save_artifacts(result, args.outdir)

    conv = result.report["convergence"]
    print(f"convergence: max R-hat={conv['max_rhat']:.3f} "
          f"divergences={conv['divergences']}/{conv['n_samples']} "
          f"converged={conv['converged']}")
    for name, path in paths.items():
        print(f"  wrote {name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Generate hierarchical synthetic MMM data plus ground-truth artifacts.

Example:
    python scripts/generate_synthetic_data.py --outdir data/processed/synth_eval
"""

from __future__ import annotations

import argparse
import sys

sys.path.insert(0, "src")

from mmm.synthetic import (  # noqa: E402
    HierarchyLevelConfig,
    SyntheticMMMConfig,
    generate_hierarchical_mmm_data,
    save_synthetic_artifacts,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", default="data/processed/synthetic_eval")
    parser.add_argument("--weeks", type=int, default=104)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--channels", type=int, default=6)
    parser.add_argument("--markets", type=int, default=4)
    parser.add_argument("--regions-per-market", type=int, default=6)
    parser.add_argument("--noise-sigma", type=float, default=0.25)
    parser.add_argument("--adstock", choices=("geometric", "weibull"), default="geometric")
    parser.add_argument("--saturation", choices=("logistic", "hill"), default="logistic")
    args = parser.parse_args()

    cfg = SyntheticMMMConfig(
        weeks=args.weeks,
        seed=args.seed,
        n_channels=args.channels,
        noise_sigma=args.noise_sigma,
        adstock_kind=args.adstock,
        saturation_kind=args.saturation,
        hierarchy=(
            HierarchyLevelConfig("market", args.markets, beta_scale=0.06, adstock_scale=0.03),
            HierarchyLevelConfig(
                "region", args.regions_per_market, beta_scale=0.12, adstock_scale=0.05
            ),
        ),
    )
    synth = generate_hierarchical_mmm_data(cfg)
    paths = save_synthetic_artifacts(synth, args.outdir)

    print(
        "generated synthetic MMM data: "
        f"weeks={cfg.weeks} regions={synth.n_regions} channels={synth.n_channels} "
        f"adstock={cfg.adstock_kind} saturation={cfg.saturation_kind}"
    )
    print("true channel share:")
    for col, share in zip(synth.spend_cols, synth.true_channel_share, strict=True):
        print(f"  {col}: {share:.1%}")
    for name, path in paths.items():
        print(f"  wrote {name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

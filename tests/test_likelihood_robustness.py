"""PLAN §1 acceptance: StudentT likelihood is robust to weekly-MMM outliers.

On synthetic data with a handful of large positive shocks injected into the
outcome, the heavy-tailed StudentT observation model should:

  1. *not* inflate the estimated noise scale ``sigma`` to absorb the outliers
     (a Normal likelihood is forced to widen ``sigma`` for the whole panel,
     distorting every residual; StudentT keeps ``sigma`` near the bulk noise),
     and
  2. not regress convergence (divergence rate stays low).

This σ-inflation contrast is the stable, faithful signature of outlier
robustness — interval coverage of the *contaminated* data is a near-tie because
the Normal model "covers" outliers precisely by inflating σ, which is the
pathology we want to avoid. Both fits are real (small) NUTS runs, so this test
is marked ``pymc``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mmm.model import MMMConfig, fit
from mmm.preprocess import WeeklyConfig, build_model_frame

pytestmark = pytest.mark.pymc


def _outlier_frame(seed: int = 0) -> pd.DataFrame:
    """2 regions x 40 weeks with a few large outliers injected into sales."""
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2023-01-02", periods=40, freq="W-MON")
    frames = []
    for region in ("east", "west"):
        tv = rng.gamma(2.0, 1.0, size=40)
        search = rng.gamma(2.0, 1.0, size=40)
        price = 100.0 + rng.normal(0.0, 1.0, size=40)
        signal = 2.0 * (1 - np.exp(-tv)) + 1.5 * (1 - np.exp(-search)) - 0.1 * (price - 100)
        sales = 5.0 + signal + rng.normal(0.0, 0.2, size=40)
        # Inject sparse, heavy positive shocks (data-entry spikes / promo errors).
        shock_idx = rng.choice(40, size=4, replace=False)
        sales[shock_idx] += 6.0 * sales.std()
        frames.append(
            pd.DataFrame(
                {
                    "date": weeks,
                    "region": region,
                    "tv": tv,
                    "search": search,
                    "price": price,
                    "sales": sales,
                }
            )
        )
    raw = pd.concat(frames, ignore_index=True)
    wcfg = WeeklyConfig(sum_cols=("tv", "search", "sales"), mean_cols=("price",))
    return build_model_frame(
        raw, outcome="sales", media=["tv", "search"], controls=["price"], config=wcfg
    )


def _fit(frame: pd.DataFrame, likelihood: str) -> tuple[float, float]:
    cfg = MMMConfig(
        outcome="sales",
        media=["tv", "search"],
        controls=["price"],
        saturation_kind="logistic",
        likelihood=likelihood,
    )
    idata = fit(
        frame,
        cfg,
        draws=300,
        tune=500,
        chains=2,
        cores=2,
        random_seed=0,
        progressbar=False,
        target_accept=0.95,
    )
    sigma_mean = float(idata.posterior["sigma"].mean())
    n = int(idata.sample_stats["diverging"].size)
    div_rate = float(idata.sample_stats["diverging"].to_numpy().sum()) / n
    return sigma_mean, div_rate


def test_student_t_resists_sigma_inflation_and_keeps_convergence():
    frame = _outlier_frame(seed=0)
    normal_sigma, _ = _fit(frame, "normal")
    t_sigma, t_div = _fit(frame, "student_t")

    # (1) StudentT does not inflate the noise scale to swallow the outliers.
    assert t_sigma < normal_sigma
    # (2) Switching to StudentT does not regress convergence.
    assert t_div < 0.15

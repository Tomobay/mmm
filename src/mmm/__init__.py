"""mmm — a hierarchical Bayesian Marketing Mix Modeling framework.

Pipeline:
    eda -> preprocess -> (adstock + saturation) -> model -> optimize

Quick start
-----------
The high-level :class:`~mmm.api.MMM` facade bundles the whole workflow::

    from mmm import MMM

    mmm = MMM(outcome="sales", media=["tv", "digital"], controls=["price"])
    mmm.fit(frame, draws=1000, tune=1000)
    mmm.posterior_predictive_check()
    plan = mmm.optimize_budget(total=100_000)

The transform layer (:mod:`mmm.adstock`, :mod:`mmm.saturation`) and the forward
predictor (:mod:`mmm.predict`) are pure numpy and fully unit tested. The Bayesian
model (:mod:`mmm.model`) is built on PyMC / pymc-marketing with regional partial
pooling; PyMC is imported lazily, so importing :mod:`mmm` stays lightweight.
"""

from __future__ import annotations

__version__ = "0.2.0"

from mmm import (
    adstock,
    eda,
    forward,
    model,
    optimize,
    pipeline,
    predict,
    preprocess,
    saturation,
    synthetic,
)
from mmm.api import MMM
from mmm.model import MMMConfig
from mmm.preprocess import WeeklyConfig
from mmm.synthetic import (
    HierarchyLevelConfig,
    SyntheticMMMConfig,
    generate_dummy_mmm,
    generate_hierarchical_mmm_data,
    save_synthetic_artifacts,
)
from mmm.transformers import (
    FIRAdstock,
    GeometricAdstock,
    HillSaturation,
    LogisticSaturation,
    LogSaturation,
    PowerSaturation,
    WeibullAdstock,
)

__all__ = [
    # high-level facade + configs
    "MMM",
    "MMMConfig",
    "WeeklyConfig",
    # sklearn-compatible transformers (Pipeline / clone / get_params)
    "GeometricAdstock",
    "WeibullAdstock",
    "FIRAdstock",
    "HillSaturation",
    "LogisticSaturation",
    "LogSaturation",
    "PowerSaturation",
    # functional modules
    "adstock",
    "saturation",
    "preprocess",
    "eda",
    "forward",
    "model",
    "optimize",
    "predict",
    "pipeline",
    "synthetic",
    "HierarchyLevelConfig",
    "SyntheticMMMConfig",
    "generate_hierarchical_mmm_data",
    "generate_dummy_mmm",
    "save_synthetic_artifacts",
    "__version__",
]

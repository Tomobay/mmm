"""mmm — a hierarchical Bayesian Marketing Mix Modeling framework.

Pipeline:
    eda -> preprocess -> (adstock + saturation) -> model -> optimize

The transform layer (:mod:`mmm.adstock`, :mod:`mmm.saturation`) is pure numpy
and fully unit tested. The Bayesian model (:mod:`mmm.model`) is built on
PyMC / pymc-marketing with regional partial pooling.
"""

from __future__ import annotations

__version__ = "0.1.0"

from mmm import adstock, saturation

__all__ = ["adstock", "saturation", "__version__"]

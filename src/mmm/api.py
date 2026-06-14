"""High-level, object-oriented facade for the MMM workflow.

:class:`MMM` bundles configuration, fitting, diagnostics, prediction, and budget
optimization behind one object, so a typical analysis reads top to bottom::

    from mmm import MMM

    mmm = MMM(outcome="sales", media=["tv", "digital"], controls=["price"])
    mmm.fit(frame, draws=1000, tune=1000)
    mmm.posterior_predictive_check()
    plan = mmm.optimize_budget(total=100_000)

It is a thin wrapper over the functional core (:mod:`mmm.model`,
:mod:`mmm.optimize`, :mod:`mmm.predict`, :mod:`mmm.pipeline`) — every method
delegates to a tested function and the underlying ``InferenceData`` stays
accessible as :attr:`MMM.idata_`. The heavy PyMC stack is imported lazily inside
the methods that sample, so constructing an :class:`MMM` (and predicting /
optimizing from an existing posterior) never pulls in PyMC.

Learned state follows the trailing-underscore convention (``idata_``).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.base import BaseEstimator, RegressorMixin

from . import optimize as _optimize
from . import predict as _predict
from .model import MMMConfig
from .optimize import BudgetConstraint

if TYPE_CHECKING:  # avoid importing the heavy stack at module load
    import arviz as az

    from .pipeline import PipelineResult

__all__ = ["MMM"]


class MMM(BaseEstimator, RegressorMixin):
    """A configured, optionally fitted hierarchical Bayesian marketing-mix model.

    Implements the scikit-learn estimator contract — every constructor argument
    is stored verbatim, so ``get_params`` / ``set_params`` / :func:`sklearn.base.clone`
    work — while ``fit`` consumes a tidy model frame (not an ``(X, y)`` matrix)
    because the panel carries the date / region structure the hierarchy needs.
    """

    def __init__(
        self,
        outcome: str = "y",
        media: Sequence[str] = (),
        controls: Sequence[str] = (),
        *,
        region_col: str = "region",
        date_col: str = "date",
        adstock_kind: str = "geometric",
        adstock_max_lag: int = 4,
        saturation_kind: str = "logistic",
        coef_shrinkage: float = 1.0,
        pooling: str = "partial",
        beta_sigma_scale: float = 0.25,
        media_contribution_prior: dict[str, float] | None = None,
    ) -> None:
        # sklearn convention: no logic in __init__, just store each argument as an
        # attribute of the same name (validation happens when the config is built).
        self.outcome = outcome
        self.media = media
        self.controls = controls
        self.region_col = region_col
        self.date_col = date_col
        self.adstock_kind = adstock_kind
        self.adstock_max_lag = adstock_max_lag
        self.saturation_kind = saturation_kind
        self.coef_shrinkage = coef_shrinkage
        self.pooling = pooling
        self.beta_sigma_scale = beta_sigma_scale
        self.media_contribution_prior = media_contribution_prior
        self.idata_: az.InferenceData | None = None
        self._train_frame: pd.DataFrame | None = None

    # -- introspection -----------------------------------------------------

    @property
    def config(self) -> MMMConfig:
        """The immutable :class:`~mmm.model.MMMConfig` built from the constructor args."""
        if isinstance(self.media, str):
            raise ValueError("media must be a list of channel names, not a single string")
        if isinstance(self.controls, str):
            raise ValueError("controls must be a list of control names, not a single string")
        return MMMConfig(
            outcome=self.outcome,
            media=list(self.media),
            controls=list(self.controls),
            region_col=self.region_col,
            date_col=self.date_col,
            adstock_kind=self.adstock_kind,
            adstock_max_lag=self.adstock_max_lag,
            saturation_kind=self.saturation_kind,
            coef_shrinkage=self.coef_shrinkage,
            pooling=self.pooling,
            beta_sigma_scale=self.beta_sigma_scale,
            media_contribution_prior=self.media_contribution_prior,
        )

    @property
    def is_fitted(self) -> bool:
        """Whether a posterior is available (``fit`` or ``run`` has been called)."""
        return self.idata_ is not None

    def _require_fit(self) -> az.InferenceData:
        if self.idata_ is None:
            raise RuntimeError("model is not fitted; call fit() or run() first")
        return self.idata_

    def summary(self) -> dict[str, Any]:
        """A small, JSON-friendly snapshot of the model's configuration and state."""
        return {
            "fitted": self.is_fitted,
            "outcome": self.config.outcome,
            "n_channels": len(self.config.media),
            "n_controls": len(self.config.controls),
            "adstock_kind": self.config.adstock_kind,
            "saturation_kind": self.config.saturation_kind,
            "pooling": self.config.pooling,
        }

    def contribution_prior(self, frame: pd.DataFrame | None = None) -> dict[str, float]:
        """The informative ``beta_mu`` locations implied by ``media_contribution_prior``.

        Returns ``{channel: beta_mu_location}`` (0.0 for channels without a stated
        share). PyMC-free — use it to audit what a set of expected contribution
        shares implies before fitting. ``frame`` defaults to the training frame.
        """
        from . import model as _model

        target = frame if frame is not None else self._train_frame
        if target is None:
            raise ValueError("provide a frame to inspect (or fit first)")
        return _model.contribution_prior_beta_mu(target, self.config)

    # -- fitting -----------------------------------------------------------

    def fit(
        self,
        frame: pd.DataFrame,
        *,
        draws: int = 1000,
        tune: int = 1000,
        chains: int = 4,
        target_accept: float = 0.9,
        random_seed: int | None = None,
        progressbar: bool = True,
        **sample_kwargs: Any,
    ) -> MMM:
        """Sample the posterior with NUTS and store it on the instance.

        ``frame`` must already be a balanced, NaN-free model frame (run
        :func:`mmm.preprocess.build_model_frame` first). Returns ``self`` so calls
        can be chained.
        """
        from . import model as _model

        self.idata_ = _model.fit(
            frame,
            self.config,
            draws=draws,
            tune=tune,
            chains=chains,
            target_accept=target_accept,
            random_seed=random_seed,
            progressbar=progressbar,
            **sample_kwargs,
        )
        self._train_frame = frame
        return self

    def run(self, frame: pd.DataFrame, **kwargs: Any) -> PipelineResult:
        """Run the full train -> check -> optimize pipeline (see :func:`mmm.pipeline.run_pipeline`).

        Stores the resulting posterior on the instance and returns the
        :class:`~mmm.pipeline.PipelineResult` (persist it with
        :func:`mmm.pipeline.save_artifacts`).
        """
        from . import pipeline as _pipeline

        result = _pipeline.run_pipeline(frame, self.config, **kwargs)
        self.idata_ = result.idata
        self._train_frame = frame
        return result

    # -- diagnostics -------------------------------------------------------

    def prior_predictive_check(
        self, frame: pd.DataFrame | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        """Check the prior predictive covers the observed outcome (a pre-fit guard)."""
        from . import model as _model

        target = frame if frame is not None else self._train_frame
        if target is None:
            raise ValueError("provide a frame to check (or fit first)")
        return _model.prior_predictive_check(target, self.config, **kwargs)

    def sample_posterior_predictive(
        self, *, random_seed: int | None = None, progressbar: bool = False
    ) -> MMM:
        """Draw the posterior predictive and attach it to :attr:`idata_` (idempotent)."""
        idata = self._require_fit()
        if "posterior_predictive" in idata.groups():
            return self
        if self._train_frame is None:
            raise RuntimeError("training frame unavailable; refit before sampling predictive")

        import pymc as pm

        from . import model as _model

        with _model.build_model(self._train_frame, self.config):
            pm.sample_posterior_predictive(
                idata,
                random_seed=random_seed,
                progressbar=progressbar,
                extend_inferencedata=True,
            )
        return self

    def posterior_predictive_check(
        self, *, random_seed: int | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        """Summarize posterior-predictive fit (rmse / r2 / coverage), sampling PP if needed."""
        from . import model as _model

        self._require_fit()
        self.sample_posterior_predictive(random_seed=random_seed)
        return _model.posterior_predictive_check(self.idata_, **kwargs)

    # -- prediction & optimization ----------------------------------------

    def predict(self, frame: pd.DataFrame | None = None) -> NDArray[np.float64]:
        """Point prediction (posterior-mean parameters) for each row of ``frame``.

        With ``frame=None`` predicts on the training frame. See
        :func:`mmm.predict.predict_outcome` for the forward model and supported
        transforms.
        """
        idata = self._require_fit()
        target = frame if frame is not None else self._train_frame
        if target is None:
            raise ValueError("provide a frame to predict on")
        return _predict.predict_outcome(idata, target, self.config)

    def score(self, X: pd.DataFrame, y: Any = None) -> float:
        """R² of the point prediction against the outcome (sklearn ``score`` contract).

        ``y`` is optional: when omitted the outcome is read from ``X``'s
        ``config.outcome`` column, so ``mmm.score(frame)`` works directly.
        """
        from sklearn.metrics import r2_score

        if y is None:
            y_true = X[self.config.outcome].to_numpy(dtype=float)
        else:
            y_true = np.asarray(y, dtype=float)
        return float(r2_score(y_true, self.predict(X)))

    def response_curve(
        self,
        channel: str,
        grid: Any,
        *,
        region: str | None = None,
        hdi_prob: float = 0.94,
    ) -> pd.DataFrame:
        """Posterior expected outcome vs. spend for one channel, with a credible interval."""
        idata = self._require_fit()
        return _optimize.response_curve(
            idata, channel, grid, region=region, hdi_prob=hdi_prob
        )

    def marginal_roi(
        self,
        channel: str,
        at_spend: float,
        *,
        region: str | None = None,
        hdi_prob: float = 0.94,
        eps: float | None = None,
    ) -> dict[str, Any]:
        """Marginal ROI (d outcome / d spend) at a spend level, with a credible interval."""
        idata = self._require_fit()
        return _optimize.marginal_roi(
            idata, channel, at_spend, region=region, eps=eps, hdi_prob=hdi_prob
        )

    def optimize_budget(
        self,
        total: float,
        *,
        lower: dict[str, float] | None = None,
        upper: dict[str, float] | None = None,
        channels: list[str] | None = None,
        region: str | None = None,
    ) -> pd.DataFrame:
        """Allocate ``total`` across channels to maximize expected outcome (SLSQP)."""
        idata = self._require_fit()
        return _optimize.optimize_budget(
            idata,
            BudgetConstraint(total=total, lower=lower, upper=upper),
            channels=channels,
            region=region,
        )

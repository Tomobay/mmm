"""Hierarchical Bayesian MMM built on PyMC / pymc-marketing.

Design (per the implementation plan):
    - regional partial pooling: channel coefficients are drawn from a shared
      hyper-prior, so sparse regions borrow strength from the pool
    - per-channel carryover up to ~4 weeks via geometric/Weibull adstock
    - saturation via Hill / logistic
    - hierarchical L2 (ridge-equivalent) shrinkage encoded as the prior scale on
      the channel coefficients — strong collinearity is controlled by tightening
      this hyper-prior rather than dropping variables blindly

Model selection (LOO-CV / WAIC / posterior predictive checks) lives in the
companion functions so lag length and transform family can be compared.

This module intentionally imports PyMC lazily inside functions so that the
lightweight transform layer and its tests do not require the full PyMC stack.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

# Pure-numpy transform layer (no PyMC); used to translate a target contribution
# share into an informative beta_mu location at reference hyper-parameters.
from .adstock import geometric_adstock, weibull_adstock
from .forward import fourier_basis, fourier_feature_names, trend_basis
from .saturation import hill_saturation, logistic_saturation

if TYPE_CHECKING:  # avoid importing the heavy stack at module load
    import arviz as az
    import pymc as pm

__all__ = [
    "MMMConfig",
    "build_model",
    "fit",
    "loo_compare",
    "prior_predictive_check",
    "posterior_predictive_check",
    "contribution_prior_beta_mu",
]

_ADSTOCK_KINDS = ("geometric", "weibull")
_SATURATION_KINDS = ("hill", "logistic")
_POOLING_KINDS = ("partial", "complete")
_LIKELIHOODS = ("normal", "student_t")

# E[HalfNormal(sigma)] = sigma * sqrt(2/pi). Reference (prior-mean) transform
# hyper-parameters used to translate a target sales-contribution share into a
# beta_mu location; they mirror the model's own priors:
#   geometric alpha ~ Beta(2, 2)        -> mean 0.5
#   logistic sat_lam ~ HalfNormal(2)    -> mean 2*sqrt(2/pi)
#   hill slope ~ HalfNormal(2), kappa ~ HalfNormal(1)
#   weibull lam, k ~ HalfNormal(2)      (approximate; weibull is the non-default path)
_HALFNORMAL_MEAN = float(np.sqrt(2.0 / np.pi))
_REF_GEO_ALPHA = 0.5
_REF_SAT_LAM = 2.0 * _HALFNORMAL_MEAN
_REF_HILL_SLOPE = 2.0 * _HALFNORMAL_MEAN
_REF_HILL_KAPPA = 1.0 * _HALFNORMAL_MEAN
_REF_WEIBULL_LAM = 2.0 * _HALFNORMAL_MEAN
_REF_WEIBULL_K = 2.0 * _HALFNORMAL_MEAN


@dataclass(frozen=True)
class MMMConfig:
    """Specification for one MMM fit."""

    outcome: str
    media: list[str]
    controls: list[str] = field(default_factory=list)
    region_col: str = "region"
    date_col: str = "date"
    adstock_max_lag: int = 4
    adstock_kind: str = "geometric"  # "geometric" | "weibull"
    # PLAN §8: logistic is the robust default — its single shape parameter avoids
    # the Hill beta x slope x kappa ridge that drives NUTS divergences at scale.
    # Hill remains available but needs informative kappa/slope priors to be stable.
    saturation_kind: str = "logistic"  # "logistic" | "hill"
    # Hyper-prior scale for the hierarchical L2 shrinkage on channel betas.
    coef_shrinkage: float = 1.0
    # PLAN §8 (funnel mitigation):
    #   pooling="partial"  -> per-region betas drawn from the channel pool
    #                         (non-centered); rich but funnel-prone at scale.
    #   pooling="complete" -> one beta per channel shared by all regions; drops
    #                         the per-region z entirely, so no hierarchy funnel.
    #                         The robust fallback when per-region data is weak.
    pooling: str = "partial"  # "partial" | "complete"
    # Hyper-prior scale on the per-channel beta_sigma (HalfNormal). Tightening it
    # shrinks funnel depth; the default is deliberately tighter than the original
    # 0.5 so the 47-region hierarchy is better conditioned.
    beta_sigma_scale: float = 0.25
    # PLAN §1 (likelihood / residual structure):
    #   likelihood="normal"    -> Normal observation model (default; back-compat).
    #   likelihood="student_t" -> heavy-tailed StudentT, robust to the outliers
    #                             typical of weekly MMM; nu has a weakly-informative
    #                             prior constrained to nu > 2 (finite variance).
    likelihood: str = "normal"  # "normal" | "student_t"
    # When True, the observation scale is estimated per region (independent
    # HalfNormal) so heteroskedastic regions do not distort the shared coefficients.
    sigma_by_region: bool = False
    # PLAN §3 (time-varying baseline): an in-model, all-region-shared seasonal +
    # trend baseline so trend/seasonality is not mistakenly attributed to media.
    #   seasonality_period -> cycle length in weeks (e.g. 52); None disables it.
    #   fourier_order      -> number of sin/cos harmonic pairs (only when seasonal).
    #   include_trend      -> add a centered linear trend term.
    # Both default off so existing fits are unchanged; enable to absorb baseline
    # structure. The deterministic basis (and its training-time anchors) are
    # persisted so `predict` reproduces the exact same baseline out-of-sample.
    seasonality_period: int | None = None
    fourier_order: int = 2
    include_trend: bool = False
    # Optional informative prior on each channel's *sales-contribution share*:
    # maps channel name -> expected fraction of the outcome contributed by that
    # channel (each in (0, 1); the specified shares must sum to < 1, since the
    # intercept and controls explain the remainder). It is translated into the
    # location of the log-normal ``beta_mu`` hyper-prior so the channel's prior
    # *median* contribution matches the stated belief; ``coef_shrinkage`` controls
    # how tightly the posterior is held to it (smaller = stronger). Channels left
    # unspecified keep the non-informative ``beta_mu`` mean of 0. Inspect the
    # implied locations with :func:`contribution_prior_beta_mu`.
    media_contribution_prior: dict[str, float] | None = None


@dataclass(frozen=True)
class _Panels:
    """Balanced (week x region) arrays consumed by the PyMC model."""

    y: np.ndarray  # (W, R)
    media: np.ndarray  # (W, R, C) max-scaled per channel
    controls: np.ndarray  # (W, R, K) standardized per control (K may be 0)
    media_scale: np.ndarray  # (C,) per-channel max used to scale spend -> pressure
    control_mean: np.ndarray  # (K,) per-control training mean used to standardize
    control_std: np.ndarray  # (K,) per-control training std used to standardize
    regions: list[str]
    weeks: list[str]
    week_index: np.ndarray  # (W,) weeks elapsed since the first training week (float)
    time_origin: float  # days since the unix epoch of the first training week


def _prepare_panels(df: pd.DataFrame, config: MMMConfig) -> _Panels:
    """Pivot the tidy frame into balanced (week, region) arrays and scale them.

    Media channels are max-scaled to [0, 1] (well-conditioned saturation input);
    controls are standardized. Validates a balanced panel with no NaN.
    """
    modeled = [config.outcome, *config.media, *config.controls]
    missing = [c for c in [config.date_col, config.region_col, *modeled] if c not in df.columns]
    if missing:
        raise ValueError(f"missing required column(s): {missing}")
    if df[modeled].isna().any().any():
        raise ValueError("modeled columns contain NaN; run preprocess.impute first")
    if config.adstock_kind not in _ADSTOCK_KINDS:
        raise ValueError(f"adstock_kind must be one of {_ADSTOCK_KINDS}")
    if config.saturation_kind not in _SATURATION_KINDS:
        raise ValueError(f"saturation_kind must be one of {_SATURATION_KINDS}")
    if config.pooling not in _POOLING_KINDS:
        raise ValueError(f"pooling must be one of {_POOLING_KINDS}")
    if config.likelihood not in _LIKELIHOODS:
        raise ValueError(f"likelihood must be one of {_LIKELIHOODS}")
    if config.beta_sigma_scale <= 0.0:
        raise ValueError("beta_sigma_scale must be > 0")
    if config.seasonality_period is not None and config.seasonality_period <= 0:
        raise ValueError("seasonality_period must be > 0 (or None to disable)")
    if config.seasonality_period is not None and config.fourier_order < 1:
        raise ValueError("fourier_order must be >= 1 when seasonality is enabled")

    work = df.copy()
    work[config.date_col] = pd.to_datetime(work[config.date_col])
    regions = sorted(work[config.region_col].unique())
    weeks = sorted(work[config.date_col].unique())

    # Numeric week index (float weeks since the first week) for the deterministic
    # seasonal/trend basis. Anchored to an absolute origin (days since epoch) so
    # out-of-sample dates map onto the same axis at predict time.
    week_days = (pd.to_datetime(list(weeks)) - pd.Timestamp(0)).days.to_numpy(dtype=float)
    time_origin = float(week_days[0])
    week_index = (week_days - time_origin) / 7.0

    def panel(col: str) -> np.ndarray:
        wide = work.pivot(index=config.date_col, columns=config.region_col, values=col)
        wide = wide.reindex(index=weeks, columns=regions)
        if wide.isna().any().any():
            raise ValueError("unbalanced panel: every region must share the same weeks")
        return wide.to_numpy(dtype=float)

    y = panel(config.outcome)
    media = np.stack([panel(c) for c in config.media], axis=-1)
    media_max = media.max(axis=(0, 1), keepdims=True)
    media_scale = np.where(media_max == 0.0, 1.0, media_max)
    media = media / media_scale

    if config.controls:
        controls = np.stack([panel(c) for c in config.controls], axis=-1)
        mean = controls.mean(axis=(0, 1), keepdims=True)
        std = controls.std(axis=(0, 1), keepdims=True)
        controls = (controls - mean) / np.where(std == 0.0, 1.0, std)
        control_mean = mean.reshape(-1)
        control_std = std.reshape(-1)
    else:
        controls = np.empty((y.shape[0], y.shape[1], 0))
        control_mean = np.empty(0)
        control_std = np.empty(0)

    return _Panels(
        y=y,
        media=media,
        controls=controls,
        media_scale=media_scale.reshape(-1),
        control_mean=control_mean,
        control_std=control_std,
        regions=[str(r) for r in regions],
        weeks=[str(w) for w in weeks],
        week_index=week_index,
        time_origin=time_origin,
    )


def _reference_response_means(p: _Panels, config: MMMConfig) -> NDArray[np.float64]:
    """Mean saturated response per channel at the *reference* (prior-mean) transform.

    The media panel is already max-scaled to [0, 1]. Each region's series is
    pushed through adstock then saturation using the reference hyper-parameters
    (the prior means of the model's transform priors), and the result is averaged
    over all (week, region) cells. This deterministic, PyMC-free quantity is the
    bridge from a target contribution share to a ``beta`` magnitude.
    """
    n_weeks, n_regions, n_channels = p.media.shape
    l_max = config.adstock_max_lag
    means = np.empty(n_channels, dtype=np.float64)
    for c in range(n_channels):
        responses = []
        for r in range(n_regions):
            x = p.media[:, r, c]
            if config.adstock_kind == "geometric":
                carry = geometric_adstock(x, alpha=_REF_GEO_ALPHA, l_max=l_max, normalize=True)
            else:
                carry = weibull_adstock(
                    x, shape=_REF_WEIBULL_K, scale=_REF_WEIBULL_LAM, l_max=l_max, normalize=True
                )
            if config.saturation_kind == "logistic":
                responses.append(logistic_saturation(carry, lam=_REF_SAT_LAM))
            else:
                responses.append(
                    hill_saturation(carry, half_saturation=_REF_HILL_KAPPA, slope=_REF_HILL_SLOPE)
                )
        means[c] = float(np.mean(responses))
    return means


def _validate_contribution_prior(prior: dict[str, float], media: list[str]) -> None:
    """Fail fast on a malformed contribution-share prior (boundary validation)."""
    unknown = [ch for ch in prior if ch not in media]
    if unknown:
        raise ValueError(
            f"media_contribution_prior has unknown channel(s) {unknown}; "
            f"keys must be a subset of media {media}"
        )
    for ch, share in prior.items():
        if not 0.0 < float(share) < 1.0:
            raise ValueError(f"media_contribution_prior[{ch!r}] must be in (0, 1), got {share}")
    total = float(sum(prior.values()))
    if total >= 1.0:
        raise ValueError(
            f"media_contribution_prior shares must sum to < 1 (intercept + controls "
            f"explain the remainder), got {total}"
        )


def _beta_mu_locations(p: _Panels, config: MMMConfig) -> NDArray[np.float64]:
    """Per-channel ``beta_mu`` prior location implied by the contribution prior.

    Returns an all-zero vector (the non-informative default) when no contribution
    prior is configured. For each specified channel the location is
    ``log(share * mean(y) / reference_response)`` so the log-normal ``beta``'s
    prior *median* reproduces the target contribution at the reference transform.
    """
    media = list(config.media)
    loc = np.zeros(len(media), dtype=np.float64)
    prior = config.media_contribution_prior
    if not prior:
        return loc

    _validate_contribution_prior(prior, media)
    resp_means = _reference_response_means(p, config)
    y_mean = float(p.y.mean())
    for ch, share in prior.items():
        c = media.index(ch)
        resp = resp_means[c]
        if resp <= 0.0:
            raise ValueError(
                f"cannot calibrate a contribution prior for channel {ch!r}: it has no "
                f"spend variation (reference response is 0)"
            )
        loc[c] = float(np.log(float(share) * y_mean / resp))
    return loc


def contribution_prior_beta_mu(df: pd.DataFrame, config: MMMConfig) -> dict[str, float]:
    """Inspect the informative ``beta_mu`` locations implied by the contribution prior.

    A PyMC-free helper: given the model frame and a config carrying
    :attr:`MMMConfig.media_contribution_prior`, return ``{channel: beta_mu_location}``.
    Channels without a specified share map to ``0.0`` (the non-informative mean).
    Useful for auditing what a stated set of contribution shares implies before
    committing to a fit.
    """
    p = _prepare_panels(df, config)
    loc = _beta_mu_locations(p, config)
    return {ch: float(loc[i]) for i, ch in enumerate(config.media)}


def build_model(df: pd.DataFrame, config: MMMConfig) -> pm.Model:
    """Construct (but do not sample) the PyMC model.

    Regional partial pooling uses a *non-centered* hierarchy: channel
    coefficients are log-normal (``beta = exp(beta_mu + beta_sigma * z)``) so
    they stay positive and sparse regions borrow strength from the pool. The
    ``coef_shrinkage`` hyper-prior scale provides the hierarchical L2 shrinkage.
    """
    import pymc as pm
    import pytensor.tensor as pt
    from pymc_marketing.mmm.transformers import (
        geometric_adstock,
        hill_function,
        logistic_saturation,
        weibull_adstock,
    )

    p = _prepare_panels(df, config)
    # Translate any informative contribution-share prior into per-channel beta_mu
    # locations (all-zero when none is configured; validates the prior on the way).
    beta_mu_loc = _beta_mu_locations(p, config)
    l_max = config.adstock_max_lag
    coords = {
        "region": p.regions,
        "week": p.weeks,
        "channel": list(config.media),
        "control": list(config.controls),
    }
    # Deterministic seasonal/trend design (PLAN §3): shared across regions and
    # built from the numeric week axis. ``time_center`` centers the trend on the
    # training mean to decorrelate it from the intercept.
    time_center = float(p.week_index.mean())
    season_design = (
        fourier_basis(p.week_index, period=config.seasonality_period, order=config.fourier_order)
        if config.seasonality_period is not None
        else None
    )
    if season_design is not None:
        coords["fourier"] = fourier_feature_names(config.fourier_order)

    with pm.Model(coords=coords) as model:
        # Persist the spend->pressure scaling so the posterior is self-describing
        # for budget optimization (mmm.optimize reads idata.constant_data) and for
        # deterministic out-of-sample prediction (mmm.predict). Control standardization
        # stats are persisted too so new data is scaled with the *training* moments.
        pm.Data("media_scale", p.media_scale, dims="channel")
        if config.controls:
            pm.Data("control_mean", p.control_mean, dims="control")
            pm.Data("control_std", p.control_std, dims="control")
        # Persist the seasonal/trend anchors so predict rebuilds the identical
        # basis on the same numeric week axis (PLAN §3 parity requirement).
        if season_design is not None or config.include_trend:
            pm.Data("time_origin", p.time_origin)
            pm.Data("time_center", time_center)

        # --- region intercept (non-centered) ---
        a_mu = pm.Normal("intercept_mu", mu=float(p.y.mean()), sigma=float(p.y.std()) + 1e-6)
        a_sigma = pm.HalfNormal("intercept_sigma", sigma=1.0)
        a_z = pm.Normal("intercept_z", 0.0, 1.0, dims="region")
        intercept = pm.Deterministic("intercept", a_mu + a_sigma * a_z, dims="region")

        # --- hierarchical log-normal media coefficients (positive) ---
        # PLAN §8: "complete" pooling drops the per-region z (and its sigma),
        # removing the multiplicative funnel; "partial" keeps the non-centered
        # per-region hierarchy with a configurable (tighter) sigma scale.
        b_mu = pm.Normal("beta_mu", mu=beta_mu_loc, sigma=config.coef_shrinkage, dims="channel")
        n_regions = len(p.regions)
        if config.pooling == "complete":
            beta_log = b_mu[None, :] + pt.zeros((n_regions, len(config.media)))
        else:
            b_sigma = pm.HalfNormal("beta_sigma", sigma=config.beta_sigma_scale, dims="channel")
            b_z = pm.Normal("beta_z", 0.0, 1.0, dims=("region", "channel"))
            beta_log = b_mu[None, :] + b_sigma[None, :] * b_z
        beta = pm.Deterministic("beta", pt.exp(beta_log), dims=("region", "channel"))

        # --- adstock + saturation hyper-parameters (per channel) ---
        if config.adstock_kind == "geometric":
            alpha = pm.Beta("adstock_alpha", 2.0, 2.0, dims="channel")
        else:
            ad_lam = pm.HalfNormal("adstock_lam", 2.0, dims="channel")
            ad_k = pm.HalfNormal("adstock_k", 2.0, dims="channel")
        if config.saturation_kind == "logistic":
            sat_lam = pm.HalfNormal("sat_lam", 2.0, dims="channel")
        else:
            hill_slope = pm.HalfNormal("hill_slope", 2.0, dims="channel")
            hill_kappa = pm.HalfNormal("hill_kappa", 1.0, dims="channel")

        # --- per-channel carryover -> saturation -> regional response ---
        contributions = []
        for c in range(len(config.media)):
            x_c = p.media[:, :, c]  # (W, R)
            if config.adstock_kind == "geometric":
                carry = geometric_adstock(x_c, alpha=alpha[c], l_max=l_max, normalize=True, axis=0)
            else:
                carry = weibull_adstock(
                    x_c, lam=ad_lam[c], k=ad_k[c], l_max=l_max, axis=0, normalize=True
                )
            if config.saturation_kind == "logistic":
                response = logistic_saturation(carry, lam=sat_lam[c])
            else:
                response = hill_function(carry, slope=hill_slope[c], kappa=hill_kappa[c])
            contributions.append(beta[:, c][None, :] * response)
        media_effect = pt.sum(pt.stack(contributions, axis=0), axis=0)  # (W, R)

        mu = intercept[None, :] + media_effect
        if config.controls:
            gamma = pm.Normal("gamma", 0.0, 1.0, dims="control")
            mu = mu + pt.sum(p.controls * gamma[None, None, :], axis=-1)

        # --- shared time-varying baseline (PLAN §3) ---
        # Weakly-informative, outcome-scaled priors; the basis is a deterministic
        # constant so these add an all-region-shared seasonal/trend signal to mu.
        y_sd = float(p.y.std()) + 1e-6
        if season_design is not None:
            # Harmonic-decay scale (1/k on the k-th sin/cos pair): the fundamental
            # keeps the outcome-SD scale while higher harmonics are shrunk, which
            # curbs over-flexible seasonality competing with the media terms. Kept
            # as a *fixed* per-coefficient scale (not a hierarchy) to avoid adding
            # a funnel.
            harmonic_scale = 1.0 / np.repeat(np.arange(1, config.fourier_order + 1, dtype=float), 2)
            season_beta = pm.Normal("season_beta", 0.0, y_sd * harmonic_scale, dims="fourier")
            mu = mu + pt.dot(pt.constant(season_design), season_beta)[:, None]
        if config.include_trend:
            centered = trend_basis(p.week_index, time_center=time_center)
            span = float(np.max(np.abs(centered))) or 1.0
            trend_beta = pm.Normal("trend_beta", 0.0, y_sd / span)
            mu = mu + (trend_beta * pt.constant(centered))[:, None]

        mu = pm.Deterministic("mu", mu, dims=("week", "region"))

        # --- observation model (PLAN §1) ---
        # Optional per-region scale absorbs heteroskedasticity; a StudentT
        # likelihood adds outlier robustness. ``sigma`` shaped (region,) broadcasts
        # cleanly against the (week, region) mu/observed arrays.
        sigma_scale = float(p.y.std()) + 1e-6
        if config.sigma_by_region:
            sigma = pm.HalfNormal("sigma", sigma=sigma_scale, dims="region")
        else:
            sigma = pm.HalfNormal("sigma", sigma=sigma_scale)

        if config.likelihood == "student_t":
            # nu > 2 guarantees finite variance; Exponential(mean 10) + 2 is a
            # standard weakly-informative prior that allows heavy tails without
            # collapsing onto the Cauchy (nu->1) regime.
            nu = pm.Deterministic("nu", 2.0 + pm.Exponential("nu_minus_two", lam=1.0 / 10.0))
            pm.StudentT("y", nu=nu, mu=mu, sigma=sigma, observed=p.y, dims=("week", "region"))
        else:
            pm.Normal("y", mu=mu, sigma=sigma, observed=p.y, dims=("week", "region"))

    return model


def fit(
    df: pd.DataFrame,
    config: MMMConfig,
    *,
    draws: int = 1000,
    tune: int = 1000,
    chains: int = 4,
    target_accept: float = 0.9,
    random_seed: int | None = None,
    progressbar: bool = True,
    **sample_kwargs: object,
) -> az.InferenceData:
    """Build and sample the model with NUTS; returns an ``arviz.InferenceData``."""
    import pymc as pm

    model = build_model(df, config)
    with model:
        idata = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            target_accept=target_accept,
            random_seed=random_seed,
            progressbar=progressbar,
            **sample_kwargs,
        )
    return idata


_IC_KINDS = ("loo", "waic")


def loo_compare(idatas: dict[str, az.InferenceData], *, ic: str = "loo") -> pd.DataFrame:
    """Compare candidate fits by LOO-CV / WAIC for lag / transform selection.

    Thin wrapper over ``arviz.compare``; each fit must carry a
    ``log_likelihood`` group (PyMC stores it when ``idata_kwargs`` requests it,
    or via ``pm.compute_log_likelihood``). The returned frame is ranked best
    first (``rank == 0``), with ``elpd_loo``/``elpd_waic`` and standard errors.
    """
    import arviz as az

    if len(idatas) < 2:
        raise ValueError("loo_compare needs at least two models to compare")
    if ic not in _IC_KINDS:
        raise ValueError(f"ic must be one of {_IC_KINDS}")

    return az.compare(idatas, ic=cast(Literal["loo", "waic"], ic))


def prior_predictive_check(
    df: pd.DataFrame,
    config: MMMConfig,
    *,
    draws: int = 500,
    hdi_prob: float = 0.94,
    random_seed: int | None = None,
) -> dict:
    """Sample the prior predictive and check it covers the observed outcome.

    A mandatory pre-fit guard (PLAN §8/§9): if the priors cannot represent the
    data's scale/curvature, the posterior geometry degenerates. Returns the
    fraction of observed points inside the central ``hdi_prob`` prior-predictive
    interval; ``covers_data`` flags whether that fraction clears 0.8 (the priors
    do not exclude the data). The intercept/σ priors are scale-adaptive, so this
    primarily catches priors that are *too narrow* to reach the data.
    """
    import pymc as pm

    if not 0.0 < hdi_prob < 1.0:
        raise ValueError("hdi_prob must be in (0, 1)")

    panels = _prepare_panels(df, config)
    observed = panels.y.ravel()

    model = build_model(df, config)
    with model:
        idata = pm.sample_prior_predictive(samples=draws, random_seed=random_seed)

    samples = idata.prior_predictive["y"].to_numpy()  # (1, draws, week, region)
    flat = samples.reshape(-1, observed.size)  # (S, N)

    tail = (1.0 - hdi_prob) / 2.0
    lower = np.quantile(flat, tail, axis=0)
    upper = np.quantile(flat, 1.0 - tail, axis=0)
    coverage = float(np.mean((observed >= lower) & (observed <= upper)))

    return {
        "n_obs": int(observed.size),
        "coverage": coverage,
        "hdi_prob": float(hdi_prob),
        "covers_data": bool(coverage >= 0.8),
    }


def posterior_predictive_check(
    idata,
    *,
    var_name: str | None = None,
    hdi_prob: float = 0.94,
) -> dict:
    """Summarize posterior predictive fit against the observed outcome.

    Requires ``posterior_predictive`` and ``observed_data`` groups. Returns
    point-prediction error (``rmse``, ``mean_residual``), an R² computed on the
    posterior-predictive mean, and the empirical ``coverage`` of the central
    ``hdi_prob`` credible interval (well-calibrated ≈ ``hdi_prob``).
    """
    if not 0.0 < hdi_prob < 1.0:
        raise ValueError("hdi_prob must be in (0, 1)")
    if "posterior_predictive" not in idata.groups():
        raise ValueError("idata has no posterior_predictive group")
    if "observed_data" not in idata.groups():
        raise ValueError("idata has no observed_data group")

    pp_group = idata.posterior_predictive
    obs_group = idata.observed_data
    if var_name is None:
        var_name = list(pp_group.data_vars)[0]
    if var_name not in pp_group.data_vars or var_name not in obs_group.data_vars:
        raise ValueError(f"variable {var_name!r} not in posterior_predictive/observed_data")

    observed = np.asarray(obs_group[var_name].to_numpy(), dtype=float).ravel()
    samples = pp_group[var_name].to_numpy()  # (chain, draw, *obs_dims)
    n_chain, n_draw = samples.shape[0], samples.shape[1]
    flat = samples.reshape(n_chain * n_draw, -1)  # (S, N)

    pred_mean = flat.mean(axis=0)
    residual = observed - pred_mean
    rmse = float(np.sqrt(np.mean(residual**2)))

    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((observed - observed.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    tail = (1.0 - hdi_prob) / 2.0
    lower = np.quantile(flat, tail, axis=0)
    upper = np.quantile(flat, 1.0 - tail, axis=0)
    coverage = float(np.mean((observed >= lower) & (observed <= upper)))

    return {
        "n_obs": int(observed.size),
        "rmse": rmse,
        "mean_residual": float(residual.mean()),
        "coverage": coverage,
        "hdi_prob": float(hdi_prob),
        "r2": r2,
    }

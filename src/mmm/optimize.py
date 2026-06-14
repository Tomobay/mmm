"""Budget optimization from the MMM posterior.

Once the model is fit, we simulate the response to alternative budget
allocations *propagating posterior uncertainty* (not just point estimates), and
report ROI and marginal ROI per channel.

Steady-state assumption
------------------------
The model's adstock is normalized (carryover weights sum to 1), so a *sustained*
weekly spend reaches a steady state whose adstocked level equals the spend level
itself. Budget allocation therefore reduces to the per-period saturation
response: the carryover dynamics drop out for a flat go-forward plan. Each
channel's expected contribution is

    contribution(spend) = beta_total * saturation(spend / media_scale; theta)

where ``beta_total`` aggregates the regional (partial-pooled) coefficients and
``media_scale`` converts real spend into the model's max-scaled media pressure.
Saturation parameters and ``beta`` are read per posterior draw, so every output
carries a credible interval.

Entry points:
    - ``response_curve``: expected outcome vs. spend for one channel (with HDI)
    - ``marginal_roi``: d(outcome)/d(spend) at a spend level (with HDI)
    - ``optimize_budget``: allocate a fixed total across channels (scipy SLSQP)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

__all__ = ["BudgetConstraint", "response_curve", "marginal_roi", "optimize_budget"]


@dataclass(frozen=True)
class BudgetConstraint:
    """Constraints for the allocation problem."""

    total: float
    lower: dict[str, float] | None = None  # per-channel min spend
    upper: dict[str, float] | None = None  # per-channel max spend


@dataclass(frozen=True)
class _ChannelResponse:
    """Vectorized steady-state response for one channel across posterior draws."""

    channel: str
    beta: NDArray[np.float64]  # (S,) region-aggregated coefficient per draw
    kind: str  # "logistic" | "hill"
    params: dict[str, NDArray[np.float64]]  # each (S,)
    scale: float  # spend -> max-scaled media pressure

    def contribution(self, spend: NDArray[np.float64]) -> NDArray[np.float64]:
        """Per-draw contribution(s); ``spend`` shape ``(G,)`` -> ``(G, S)``."""
        x = spend[:, None] / self.scale
        return self.beta * _saturate(x, self.kind, self.params)


def _saturate(
    x: NDArray[np.float64], kind: str, params: dict[str, NDArray[np.float64]]
) -> NDArray[np.float64]:
    """Vectorized saturation over posterior draws.

    Mirrors :mod:`mmm.saturation` / ``pymc_marketing`` (logistic, Hill) but
    broadcasts ``x`` of shape ``(..., 1)`` against per-draw params of shape
    ``(S,)`` to yield ``(..., S)``.
    """
    if kind == "logistic":
        z = np.exp(-params["lam"] * x)
        return (1.0 - z) / (1.0 + z)
    if kind == "hill":
        slope = params["slope"]
        xs = np.power(x, slope)
        return xs / (xs + np.power(params["kappa"], slope))
    raise ValueError(f"unknown saturation kind: {kind!r}")  # pragma: no cover


def _flat_channel(da, channel_idx: int) -> NDArray[np.float64]:
    """Flatten an xarray posterior var to ``(S,)`` for one channel index."""
    stacked = da.isel(channel=channel_idx).stack(sample=("chain", "draw"))
    return np.asarray(stacked.to_numpy(), dtype=float)


def _resolve_scale(idata, channel: str, media_scale: dict[str, float] | None) -> float:
    """Spend->pressure scale: explicit arg > idata.constant_data > 1.0."""
    if media_scale is not None:
        if channel not in media_scale:
            raise ValueError(f"media_scale missing channel {channel!r}")
        scale = float(media_scale[channel])
    elif "constant_data" in idata.groups() and "media_scale" in idata.constant_data:
        cd = idata.constant_data["media_scale"]
        channels = [str(c) for c in cd.coords["channel"].to_numpy()]
        scale = float(cd.to_numpy()[channels.index(channel)])
    else:
        scale = 1.0
    if scale <= 0.0:
        raise ValueError(f"media_scale for {channel!r} must be > 0, got {scale}")
    return scale


def _channel_response(
    idata,
    channel: str,
    *,
    region: str | None = None,
    media_scale: dict[str, float] | None = None,
) -> _ChannelResponse:
    """Assemble the per-draw steady-state response for one channel."""
    if "posterior" not in idata.groups():
        raise ValueError("idata has no posterior group")
    post = idata.posterior
    if "beta" not in post:
        raise ValueError("posterior has no 'beta' (media coefficients)")

    channels = [str(c) for c in post.coords["channel"].to_numpy()]
    if channel not in channels:
        raise ValueError(f"unknown channel {channel!r}; available: {channels}")
    ci = channels.index(channel)

    beta = post["beta"]  # (chain, draw, region, channel)
    if region is None:
        beta = beta.sum("region")  # total national response
    else:
        regions = [str(r) for r in post.coords["region"].to_numpy()]
        if region not in regions:
            raise ValueError(f"unknown region {region!r}; available: {regions}")
        beta = beta.isel(region=regions.index(region))
    beta_flat = _flat_channel(beta, ci)

    if "sat_lam" in post:
        kind = "logistic"
        params = {"lam": _flat_channel(post["sat_lam"], ci)}
    elif "hill_slope" in post and "hill_kappa" in post:
        kind = "hill"
        params = {
            "slope": _flat_channel(post["hill_slope"], ci),
            "kappa": _flat_channel(post["hill_kappa"], ci),
        }
    else:
        raise ValueError(
            "posterior has no recognized saturation parameters "
            "('sat_lam' for logistic, or 'hill_slope'+'hill_kappa' for hill)"
        )

    scale = _resolve_scale(idata, channel, media_scale)
    return _ChannelResponse(channel=channel, beta=beta_flat, kind=kind, params=params, scale=scale)


def _summarize(samples: NDArray[np.float64], hdi_prob: float) -> tuple[float, float, float]:
    """Mean and equal-tailed credible interval of a 1-D draw vector."""
    tail = (1.0 - hdi_prob) / 2.0
    lo, hi = np.quantile(samples, [tail, 1.0 - tail])
    return float(samples.mean()), float(lo), float(hi)


def response_curve(
    idata,
    channel: str,
    grid,
    *,
    region: str | None = None,
    media_scale: dict[str, float] | None = None,
    hdi_prob: float = 0.94,
) -> pd.DataFrame:
    """Posterior expected outcome across a grid of spend levels for a channel.

    Returns ``[spend, mean, hdi_low, hdi_high]`` so uncertainty is visible. The
    interval is the equal-tailed central credible interval at ``hdi_prob``.
    """
    if not 0.0 < hdi_prob < 1.0:
        raise ValueError("hdi_prob must be in (0, 1)")
    grid_arr = np.asarray(grid, dtype=float)
    if grid_arr.ndim != 1:
        raise ValueError(f"grid must be 1-D, got shape {grid_arr.shape}")
    if np.any(grid_arr < 0):
        raise ValueError("spend grid must be non-negative")

    resp = _channel_response(idata, channel, region=region, media_scale=media_scale)
    contrib = resp.contribution(grid_arr)  # (G, S)
    tail = (1.0 - hdi_prob) / 2.0
    lo = np.quantile(contrib, tail, axis=1)
    hi = np.quantile(contrib, 1.0 - tail, axis=1)
    return pd.DataFrame(
        {
            "spend": grid_arr,
            "mean": contrib.mean(axis=1),
            "hdi_low": lo,
            "hdi_high": hi,
        }
    )


def marginal_roi(
    idata,
    channel: str,
    at_spend: float,
    *,
    region: str | None = None,
    media_scale: dict[str, float] | None = None,
    eps: float | None = None,
    hdi_prob: float = 0.94,
) -> dict:
    """Marginal ROI (d outcome / d spend) at a given spend level, with HDI.

    Central finite difference on the posterior response curve, evaluated per
    draw so the returned ``mean``/``hdi_low``/``hdi_high`` reflect parameter
    uncertainty.
    """
    if at_spend < 0:
        raise ValueError("at_spend must be non-negative")
    if not 0.0 < hdi_prob < 1.0:
        raise ValueError("hdi_prob must be in (0, 1)")

    resp = _channel_response(idata, channel, region=region, media_scale=media_scale)
    h = eps if eps is not None else max(at_spend * 1e-3, resp.scale * 1e-4)
    lo_spend = max(at_spend - h, 0.0)
    span = at_spend + h - lo_spend
    points = resp.contribution(np.array([at_spend + h, lo_spend], dtype=float))  # (2, S)
    droi = (points[0] - points[1]) / span  # (S,)

    mean, lo, hi = _summarize(droi, hdi_prob)
    return {
        "channel": channel,
        "at_spend": float(at_spend),
        "mean": mean,
        "hdi_low": lo,
        "hdi_high": hi,
        "hdi_prob": float(hdi_prob),
    }


def _bounds(
    channels: list[str], constraint: BudgetConstraint
) -> list[tuple[float, float]]:
    lower = constraint.lower or {}
    upper = constraint.upper or {}
    bounds: list[tuple[float, float]] = []
    for c in channels:
        lo = float(lower.get(c, 0.0))
        hi = float(upper.get(c, constraint.total))
        if lo < 0:
            raise ValueError(f"lower bound for {c!r} must be >= 0")
        if hi < lo:
            raise ValueError(f"upper bound for {c!r} ({hi}) below lower ({lo})")
        bounds.append((lo, hi))
    return bounds


def optimize_budget(
    idata,
    constraint: BudgetConstraint,
    *,
    channels: list[str] | None = None,
    region: str | None = None,
    media_scale: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Allocate ``constraint.total`` across channels to maximize expected outcome.

    Maximizes the sum of posterior-mean response curves under the budget and
    per-channel bound constraints using SLSQP; returns
    ``[channel, spend, expected_contribution, marginal_roi]``. At an interior
    optimum the per-channel marginal ROI is equalized.
    """
    from scipy.optimize import minimize

    if constraint.total <= 0:
        raise ValueError("constraint.total must be > 0")

    if channels is None:
        post = idata.posterior
        channels = [str(c) for c in post.coords["channel"].to_numpy()]
    responses = [
        _channel_response(idata, c, region=region, media_scale=media_scale) for c in channels
    ]

    bounds = _bounds(channels, constraint)
    lo_sum = sum(b[0] for b in bounds)
    hi_sum = sum(b[1] for b in bounds)
    if lo_sum > constraint.total + 1e-12:
        raise ValueError(
            f"infeasible: sum of lower bounds ({lo_sum}) exceeds total ({constraint.total})"
        )
    if hi_sum < constraint.total - 1e-12:
        raise ValueError(
            f"infeasible: sum of upper bounds ({hi_sum}) below total ({constraint.total})"
        )

    def expected_contrib(resp: _ChannelResponse, spend: float) -> float:
        return float(resp.contribution(np.array([spend], dtype=float)).mean())

    def neg_objective(s: NDArray[np.float64]) -> float:
        return -sum(
            expected_contrib(r, float(si)) for r, si in zip(responses, s, strict=True)
        )

    # Feasible warm start: distribute the slack above the lower bounds.
    lowers = np.array([b[0] for b in bounds], dtype=float)
    slack = constraint.total - lowers.sum()
    room = np.array([b[1] - b[0] for b in bounds], dtype=float)
    share = room / room.sum() if room.sum() > 0 else np.full(len(channels), 1.0 / len(channels))
    x0 = lowers + slack * share

    result = minimize(
        neg_objective,
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=[{"type": "eq", "fun": lambda s: float(np.sum(s) - constraint.total)}],
        options={"maxiter": 200, "ftol": 1e-9},
    )
    # Never return a failed/infeasible solve as if it were a valid allocation.
    if not result.success:
        raise RuntimeError(f"SLSQP failed to converge: {result.message}")
    if abs(float(np.sum(result.x)) - constraint.total) > 1e-6 * max(constraint.total, 1.0):
        raise RuntimeError("SLSQP returned an allocation that violates the budget constraint")
    spend = np.clip(result.x, [b[0] for b in bounds], [b[1] for b in bounds])

    rows = []
    for resp, s in zip(responses, spend, strict=True):
        mroi = marginal_roi(
            idata, resp.channel, float(s), region=region, media_scale=media_scale
        )
        rows.append(
            {
                "channel": resp.channel,
                "spend": float(s),
                "expected_contribution": expected_contrib(resp, float(s)),
                "marginal_roi": mroi["mean"],
            }
        )
    return pd.DataFrame(rows, columns=["channel", "spend", "expected_contribution", "marginal_roi"])

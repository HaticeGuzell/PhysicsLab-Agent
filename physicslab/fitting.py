"""Shared numerical tools: one-parameter fit, uncertainty and residual diagnostics.

Every method (LLM agent and all baselines) uses exactly this fitting routine,
so differences between methods come only from WHICH measurement times they
choose and WHEN they stop.

Procedure (weighted least squares with known Gaussian noise sigma):
1. Global grid search of chi^2(theta) over the prior range (log-spaced grid),
   so that multi-modal likelihoods (e.g. the oscillator with few points) do not
   trap a local optimiser.
2. Bounded refinement with scipy.optimize.minimize_scalar around the best grid
   point.
3. Standard error from the Fisher information at the estimate,
   se = 1 / sqrt(sum_i (d model / d theta)^2 / sigma^2)
   (identical to curve_fit's covariance with absolute_sigma=True).
4. Diagnostics: normalised residuals, reduced chi^2 and a check for a second,
   almost equally good solution ("ambiguous" fit).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.optimize import minimize_scalar

from .systems import PhysicalSystem

Z95 = 1.959964
GRID_POINTS = 4001
AMBIGUITY_DCHI2 = 4.0      # second minimum within 4 chi^2 units -> ambiguous


@dataclass
class FitResult:
    ok: bool
    message: str
    n: int
    theta_hat: float | None = None
    std_err: float | None = None
    ci95: list[float] | None = None
    rel_ci_halfwidth: float | None = None   # 1.96 * se / theta_hat
    chi2: float | None = None
    chi2_red: float | None = None
    z_residuals: list[float] = field(default_factory=list)
    max_abs_z: float | None = None
    at_bound: bool = False
    ambiguous: bool = False
    alternative_theta: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _chi2_grid(system, t, y, sigma, grid):
    preds = np.stack([system.predict(t, th) for th in grid])        # (G, n)
    return np.sum(((y[None, :] - preds) / sigma) ** 2, axis=1)


def fit_parameter(system: PhysicalSystem, t, y, sigma: float) -> FitResult:
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    n = int(t.size)
    if n == 0:
        return FitResult(ok=False, message="No measurements yet.", n=0)

    lo, hi = system.param_bounds
    grid = np.geomspace(lo, hi, GRID_POINTS)
    chi2 = _chi2_grid(system, t, y, sigma, grid)
    i = int(np.argmin(chi2))

    # Bounded local refinement between the neighbouring grid points.
    a = grid[max(i - 1, 0)]
    b = grid[min(i + 1, GRID_POINTS - 1)]

    def objective(th):
        r = (y - system.predict(t, th)) / sigma
        return float(np.dot(r, r))

    if b > a:
        res = minimize_scalar(objective, bounds=(a, b), method="bounded",
                              options={"xatol": 1e-10 * max(abs(a), 1.0)})
        theta_hat = float(res.x) if res.fun <= chi2[i] else float(grid[i])
    else:
        theta_hat = float(grid[i])
    chi2_min = objective(theta_hat)

    # Uncertainty from Fisher information at the estimate.
    info = float(np.sum(system.fisher_information(t, theta_hat, sigma)))
    if info <= 1e-300 or not math.isfinite(info):
        se = float("inf")
    else:
        se = 1.0 / math.sqrt(info)
    ci = [theta_hat - Z95 * se, theta_hat + Z95 * se]
    rel = Z95 * se / theta_hat if math.isfinite(se) else float("inf")

    z = (y - system.predict(t, theta_hat)) / sigma
    at_bound = theta_hat <= lo * 1.005 or theta_hat >= hi * 0.995

    # Second local minimum of chi^2 that is almost as good -> ambiguous fit.
    ambiguous, alt = False, None
    is_min = np.r_[chi2[0] < chi2[1],
                   (chi2[1:-1] < chi2[:-2]) & (chi2[1:-1] < chi2[2:]),
                   chi2[-1] < chi2[-2]]
    for j in np.argsort(chi2):
        if not is_min[j]:
            continue
        if abs(math.log(grid[j] / theta_hat)) < 0.10:
            continue                      # same basin as the best fit
        if chi2[j] - chi2_min < AMBIGUITY_DCHI2:
            ambiguous, alt = True, float(grid[j])
        break

    if not math.isfinite(se):
        msg = "Fit is not identifiable: the measurements carry no information about the parameter."
    elif ambiguous:
        msg = "Fit is ambiguous: another parameter value explains the data almost equally well."
    elif at_bound:
        msg = "Estimate is at the edge of the prior range."
    else:
        msg = "ok"

    return FitResult(
        ok=math.isfinite(se),
        message=msg,
        n=n,
        theta_hat=theta_hat,
        std_err=se,
        ci95=ci,
        rel_ci_halfwidth=rel,
        chi2=chi2_min,
        chi2_red=chi2_min / (n - 1) if n > 1 else None,
        z_residuals=[float(v) for v in z],
        max_abs_z=float(np.max(np.abs(z))),
        at_bound=bool(at_bound),
        ambiguous=ambiguous,
        alternative_theta=alt,
    )


MIN_MEASUREMENTS = 2       # at least two points so that residuals can be checked


def target_met(fit: FitResult, tolerance: float) -> bool:
    """Shared stopping rule: 95% CI half-width <= tolerance * estimate,
    with an unambiguous, identifiable fit from at least two measurements."""
    return bool(
        fit.ok
        and fit.n >= MIN_MEASUREMENTS
        and not fit.ambiguous
        and fit.rel_ci_halfwidth is not None
        and fit.rel_ci_halfwidth <= tolerance
    )

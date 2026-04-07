"""
risk_engine.py
--------------
Core risk-parity mathematics:
  - Marginal / total risk contribution calculation
  - Scipy-based iterative optimiser (no Riskfolio dependency for the
    numerical core so the maths are transparent and reproducible)
  - Convenience wrappers for Ledoit-Wolf and EWMA covariance estimation

Key references
--------------
- Maillard, Roncalli & Teiletche (2010): "The Properties of Equally
  Weighted Risk Contribution Portfolios." Journal of Portfolio Management.
- Roncalli, T. (2013): "Introduction to Risk Parity and Budgeting."

PEP 8 compliant | fully documented | error-checked
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Marginal / total risk contribution
# ---------------------------------------------------------------------------


def portfolio_volatility(weights: np.ndarray, cov: np.ndarray) -> float:
    """Annualised portfolio volatility (sigma_p).

    Parameters
    ----------
    weights : (N,) ndarray
    cov : (N, N) ndarray  — daily covariance matrix

    Returns
    -------
    float  — annualised volatility
    """
    var = weights @ cov @ weights
    return float(np.sqrt(var * 252))


def marginal_risk_contribution(
    weights: np.ndarray, cov: np.ndarray
) -> np.ndarray:
    """d(sigma_p) / d(w_i) — marginal risk contribution vector.

    Parameters
    ----------
    weights : (N,) ndarray
    cov : (N, N) ndarray  — daily covariance matrix

    Returns
    -------
    (N,) ndarray  — marginal contributions (annualised scale)
    """
    sigma = portfolio_volatility(weights, cov)
    if sigma < 1e-12:
        return np.zeros_like(weights)
    mrc = (cov @ weights) * 252 / sigma
    return mrc


def total_risk_contribution(
    weights: np.ndarray, cov: np.ndarray
) -> np.ndarray:
    """w_i * d(sigma_p)/d(w_i) — total risk contribution per asset.

    Each element represents how much of the portfolio's total volatility
    is attributable to asset i. They sum to sigma_p (annualised).

    Parameters
    ----------
    weights : (N,) ndarray
    cov : (N, N) ndarray  — daily covariance matrix

    Returns
    -------
    (N,) ndarray  — total risk contributions
    """
    mrc = marginal_risk_contribution(weights, cov)
    return weights * mrc


def risk_contribution_pct(
    weights: np.ndarray, cov: np.ndarray
) -> np.ndarray:
    """Percentage risk contribution per asset (sums to 1.0).

    Parameters
    ----------
    weights : (N,) ndarray
    cov : (N, N) ndarray  — daily covariance matrix

    Returns
    -------
    (N,) ndarray
    """
    trc = total_risk_contribution(weights, cov)
    total = trc.sum()
    if total < 1e-12:
        return np.ones(len(weights)) / len(weights)
    return trc / total


# ---------------------------------------------------------------------------
# Optimisers
# ---------------------------------------------------------------------------


def _risk_parity_objective(
    weights: np.ndarray,
    cov: np.ndarray,
    target_rc: Optional[np.ndarray] = None,
) -> float:
    """Sum of squared deviations from target risk budgets.

    Minimising this objective yields equal (or budgeted) risk contributions.

    Parameters
    ----------
    weights : (N,) ndarray — decision variable
    cov : (N, N) ndarray
    target_rc : (N,) ndarray, optional
        Target risk budget fractions (sum to 1).
        If None, defaults to equal budgets (1/N each).

    Returns
    -------
    float — scalar loss
    """
    n = len(weights)
    if target_rc is None:
        target_rc = np.ones(n) / n

    rc_pct = risk_contribution_pct(weights, cov)
    diff = rc_pct - target_rc
    return float(np.sum(diff ** 2))


def optimize_risk_parity(
    cov: np.ndarray,
    risk_budget: Optional[np.ndarray] = None,
    long_only: bool = True,
    max_weight: float = 0.40,
    tol: float = 1e-10,
    max_iter: int = 2000,
) -> np.ndarray:
    """Optimise portfolio weights to achieve target risk budgets.

    Uses sequential quadratic programming (SLSQP) via scipy with multiple
    restarts. Falls back to the analytical inverse-volatility solution
    when the solver cannot converge.

    Parameters
    ----------
    cov : (N, N) ndarray — daily covariance matrix
    risk_budget : (N,) ndarray, optional
        Target fractional risk budgets (must sum to 1).
        Defaults to equal budgets.
    long_only : bool
        If True, enforce w_i >= 0.
    max_weight : float
        Maximum weight per asset (default 0.40 = 40 %).
    tol, max_iter : float, int
        Solver tolerances.

    Returns
    -------
    (N,) ndarray — optimised weights (sum to 1.0)
    """
    n = cov.shape[0]
    if risk_budget is None:
        risk_budget = np.ones(n) / n

    # ---- Analytic inverse-vol (exact RP for uncorrelated assets) ----------
    vols = np.sqrt(np.diag(cov))
    inv_vol = 1.0 / np.maximum(vols, 1e-10)
    analytic_w = inv_vol / inv_vol.sum()

    # ---- Constraints & bounds --------------------------------------------
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    lb = 0.0 if long_only else -0.5
    bounds = [(lb, max_weight)] * n

    # ---- Multiple restarts for robustness --------------------------------
    best_result = None
    best_loss = np.inf

    init_strategies = [
        analytic_w,
        np.ones(n) / n,
        np.array(risk_budget),
    ]

    for w_init in init_strategies:
        w_init = np.clip(w_init, max(lb + 1e-8, 1e-8), max_weight - 1e-8)
        w_init /= w_init.sum()

        result = minimize(
            fun=_risk_parity_objective,
            x0=w_init,
            args=(cov, risk_budget),
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": max_iter, "ftol": tol},
        )

        if result.fun < best_loss:
            best_loss = result.fun
            best_result = result

    if not best_result.success:
        logger.warning(
            "Risk-parity optimiser did not fully converge: %s",
            best_result.message,
        )

    # If numerical loss is suspiciously large, fall back to analytic solution
    if best_loss > 0.01:
        logger.warning(
            "Solver loss %.4f is large — using analytic inv-vol fallback.",
            best_loss,
        )
        weights = analytic_w.copy()
        weights = np.maximum(weights, 0.0)
        weights /= weights.sum()
        return weights

    weights = best_result.x
    weights = np.maximum(weights, 0.0)
    weights /= weights.sum()

    logger.info(
        "Optimised weights: %s  |  loss=%.2e",
        np.round(weights, 4),
        best_loss,
    )
    return weights


def build_benchmark_weights(
    n_assets: int,
    n_equities: int = 3,
    mode: str = "60_40",
) -> np.ndarray:
    """Construct benchmark weight vectors.

    Asset ordering assumed: [equities (n_equities), bonds+commodities].

    Parameters
    ----------
    n_assets : int
        Total number of assets.
    n_equities : int
        How many equity tickers appear first in the universe.
    mode : {'60_40', 'equal_weight'}

    Returns
    -------
    (N,) ndarray — weights summing to 1.0
    """
    w = np.zeros(n_assets)
    n_other = n_assets - n_equities

    if mode == "60_40":
        if n_other == 0:
            raise ValueError("60/40 requires at least one non-equity asset.")
        w[:n_equities] = 0.60 / n_equities
        w[n_equities:] = 0.40 / n_other
    elif mode == "equal_weight":
        w[:] = 1.0 / n_assets
    else:
        raise ValueError(f"Unknown benchmark mode: '{mode}'")

    return w


# ---------------------------------------------------------------------------
# Covariance estimation helpers
# ---------------------------------------------------------------------------


def sample_covariance(returns: pd.DataFrame) -> np.ndarray:
    """Standard sample covariance matrix (daily frequency).

    Parameters
    ----------
    returns : pd.DataFrame  — daily return series

    Returns
    -------
    (N, N) ndarray
    """
    return returns.cov().values


def ledoit_wolf_covariance(returns: pd.DataFrame) -> np.ndarray:
    """Ledoit-Wolf shrinkage covariance estimate.

    Uses sklearn's analytical Ledoit-Wolf shrinkage, which typically
    produces better-conditioned matrices than the sample estimator.

    Parameters
    ----------
    returns : pd.DataFrame

    Returns
    -------
    (N, N) ndarray
    """
    from sklearn.covariance import LedoitWolf

    lw = LedoitWolf().fit(returns.values)
    return lw.covariance_


def ewma_covariance(returns: pd.DataFrame, span: int = 60) -> np.ndarray:
    """Exponentially weighted covariance matrix.

    More weight is placed on recent observations, making the estimate
    more responsive to changes in volatility regimes.

    Parameters
    ----------
    returns : pd.DataFrame
    span : int
        EWMA half-life in trading days (default 60 ~ 3 months).

    Returns
    -------
    (N, N) ndarray
    """
    decay = 2.0 / (span + 1)
    T, N = returns.shape
    weights = (1 - decay) ** np.arange(T - 1, -1, -1)
    weights /= weights.sum()
    demeaned = returns.values - returns.mean().values
    cov = (demeaned * weights[:, None]).T @ demeaned
    return cov

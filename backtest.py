"""
backtest.py
-----------
Walk-forward backtesting engine for risk-parity, 60/40, and equal-weight
portfolios.

Design
------
- Expanding or rolling estimation window
- Periodic rebalancing (monthly or quarterly)
- Transaction costs modelled as a simple proportional spread
- Full support for in-sample calibration + out-of-sample evaluation
- Returns a clean BacktestResult dataframe for downstream charting

PEP 8 compliant | fully documented | error-checked
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd

from risk_engine import (
    optimize_risk_parity,
    build_benchmark_weights,
    ledoit_wolf_covariance,
    risk_contribution_pct,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data class for backtest results
# ---------------------------------------------------------------------------


@dataclass
class BacktestResult:
    """Container for a single portfolio backtest.

    Attributes
    ----------
    name : str
        Human-readable strategy name.
    nav : pd.Series
        Daily net asset value (starts at 1.0).
    weights : pd.DataFrame
        Portfolio weights at each rebalance date.
    risk_contribs : pd.DataFrame
        Percentage risk contributions at each rebalance date.
    turnover : pd.Series
        One-way turnover at each rebalance date.
    metrics : dict
        Summary performance statistics.
    """

    name: str
    nav: pd.Series = field(default_factory=pd.Series)
    weights: pd.DataFrame = field(default_factory=pd.DataFrame)
    risk_contribs: pd.DataFrame = field(default_factory=pd.DataFrame)
    turnover: pd.Series = field(default_factory=pd.Series)
    metrics: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Performance metrics
# ---------------------------------------------------------------------------


def compute_metrics(
    nav: pd.Series,
    rf_daily: float = 0.05 / 252,
) -> dict:
    """Compute standard portfolio performance metrics.

    Parameters
    ----------
    nav : pd.Series
        Daily portfolio NAV (starting at 1.0).
    rf_daily : float
        Daily risk-free rate for Sharpe calculation.

    Returns
    -------
    dict with keys: Total Return, CAGR, Volatility (Ann.), Sharpe Ratio,
                    Max Drawdown, Calmar Ratio, Sortino Ratio,
                    VaR (95%, Daily), CVaR (95%, Daily)
    """
    rets = nav.pct_change().dropna()
    n_years = len(nav) / 252

    total_return = float(nav.iloc[-1] / nav.iloc[0] - 1)
    cagr = float((nav.iloc[-1] / nav.iloc[0]) ** (1 / max(n_years, 1e-6)) - 1)
    vol = float(rets.std() * np.sqrt(252))

    excess = rets - rf_daily
    sharpe = (
        float(excess.mean() / rets.std() * np.sqrt(252))
        if rets.std() > 0 else 0.0
    )

    drawdown = nav / nav.cummax() - 1
    max_dd = float(drawdown.min())
    calmar = cagr / abs(max_dd) if max_dd != 0 else np.nan

    downside = rets[rets < 0]
    sortino = (
        float(excess.mean() / downside.std() * np.sqrt(252))
        if len(downside) > 0 and downside.std() > 0
        else np.nan
    )

    var_95 = float(np.percentile(rets, 5))
    cvar_95 = float(rets[rets <= var_95].mean())

    return {
        "Total Return": f"{total_return:.2%}",
        "CAGR": f"{cagr:.2%}",
        "Volatility (Ann.)": f"{vol:.2%}",
        "Sharpe Ratio": f"{sharpe:.2f}",
        "Max Drawdown": f"{max_dd:.2%}",
        "Calmar Ratio": f"{calmar:.2f}",
        "Sortino Ratio": f"{sortino:.2f}",
        "VaR (95%, Daily)": f"{var_95:.2%}",
        "CVaR (95%, Daily)": f"{cvar_95:.2%}",
    }


# ---------------------------------------------------------------------------
# Covariance dispatcher
# ---------------------------------------------------------------------------


def _get_cov_func(name: str) -> Callable:
    """Return the covariance estimation callable by name.

    Parameters
    ----------
    name : str
        One of 'sample', 'ledoit_wolf', 'ewma'.

    Returns
    -------
    Callable accepting a pd.DataFrame and returning an (N, N) ndarray.
    """
    from risk_engine import sample_covariance, ewma_covariance

    mapping: dict[str, Callable] = {
        "sample": sample_covariance,
        "ledoit_wolf": ledoit_wolf_covariance,
        "ewma": ewma_covariance,
    }
    if name not in mapping:
        raise ValueError(
            f"Unknown cov_estimator '{name}'. "
            f"Choose from {list(mapping.keys())}."
        )
    return mapping[name]


# ---------------------------------------------------------------------------
# Main backtester
# ---------------------------------------------------------------------------


def run_backtest(
    returns: pd.DataFrame,
    strategy: str = "risk_parity",
    estimation_window: int = 252,
    rebalance_freq: str = "ME",
    transaction_cost_bps: float = 5.0,
    n_equities: int = 3,
    cov_estimator: str = "ledoit_wolf",
    rf_daily: float = 0.05 / 252,
    risk_budget: Optional[np.ndarray] = None,
) -> BacktestResult:
    """Walk-forward backtest for a given portfolio strategy.

    Parameters
    ----------
    returns : pd.DataFrame
        Daily log or simple returns (columns = asset tickers).
    strategy : {'risk_parity', '60_40', 'equal_weight'}
        Portfolio construction method.
    estimation_window : int
        Number of trading days in the rolling estimation window.
    rebalance_freq : str
        Pandas offset alias for rebalance frequency ('ME' = month-end).
    transaction_cost_bps : float
        Round-trip transaction cost in basis points applied to turnover.
    n_equities : int
        Number of equity assets (first N columns) — used for 60/40 split.
    cov_estimator : {'sample', 'ledoit_wolf', 'ewma'}
        Covariance estimation method.
    rf_daily : float
        Daily risk-free rate for performance metrics.
    risk_budget : (N,) ndarray, optional
        Custom risk budget for risk-parity; defaults to equal budgets.

    Returns
    -------
    BacktestResult
    """
    valid_strategies = {"risk_parity", "60_40", "equal_weight"}
    if strategy not in valid_strategies:
        raise ValueError(
            f"Unknown strategy: '{strategy}'. Choose from {valid_strategies}"
        )

    tickers = list(returns.columns)
    n = len(tickers)
    dates = returns.index

    tc_daily = transaction_cost_bps / 10_000
    cov_func = _get_cov_func(cov_estimator)

    # ---- Rebalance schedule ----------------------------------------------
    rebalance_dates = returns.resample(rebalance_freq).last().index
    rebalance_dates = rebalance_dates[
        rebalance_dates >= dates[estimation_window]
    ]

    # ---- Storage ---------------------------------------------------------
    nav_series: list[float] = [1.0]
    nav_dates: list = [dates[estimation_window]]
    weights_records: list[dict] = []
    rc_records: list[dict] = []
    turnover_records: list[dict] = []

    prev_weights = np.ones(n) / n  # equal-weight warm start
    nav = 1.0

    for i, date in enumerate(
        dates[estimation_window:], start=estimation_window
    ):
        current_date = dates[i]

        # ---- Rebalance? --------------------------------------------------
        if current_date in rebalance_dates:
            window_rets = returns.iloc[i - estimation_window: i]

            try:
                cov = cov_func(window_rets)

                if strategy == "risk_parity":
                    new_weights = optimize_risk_parity(
                        cov, risk_budget=risk_budget
                    )
                elif strategy == "60_40":
                    new_weights = build_benchmark_weights(
                        n, n_equities, mode="60_40"
                    )
                else:  # equal_weight
                    new_weights = build_benchmark_weights(
                        n, n_equities, mode="equal_weight"
                    )

                # Turnover
                to = float(np.abs(new_weights - prev_weights).sum() / 2)
                nav *= 1 - to * tc_daily

                # Risk contributions at rebalance date
                rc = risk_contribution_pct(new_weights, cov)

                weights_records.append(
                    {"date": current_date, **dict(zip(tickers, new_weights))}
                )
                rc_records.append(
                    {"date": current_date, **dict(zip(tickers, rc))}
                )
                turnover_records.append({"date": current_date, "turnover": to})

                prev_weights = new_weights.copy()

            except Exception as exc:
                logger.warning(
                    "Optimiser error on %s: %s — using prev weights",
                    current_date, exc,
                )

        # ---- Apply daily returns -----------------------------------------
        day_ret = returns.iloc[i].values
        portfolio_ret = float(prev_weights @ day_ret)
        nav *= 1 + portfolio_ret

        nav_series.append(nav)
        nav_dates.append(current_date)

    # ---- Assemble results ------------------------------------------------
    nav_out = pd.Series(nav_series, index=nav_dates, name=strategy)
    weights_df = (
        pd.DataFrame(weights_records).set_index("date")
        if weights_records else pd.DataFrame()
    )
    rc_df = (
        pd.DataFrame(rc_records).set_index("date")
        if rc_records else pd.DataFrame()
    )
    turnover_s = (
        pd.DataFrame(turnover_records).set_index("date")["turnover"]
        if turnover_records else pd.Series(dtype=float)
    )

    metrics = compute_metrics(nav_out, rf_daily=rf_daily)

    name_map = {
        "risk_parity": "Risk Parity",
        "60_40": "60/40 Benchmark",
        "equal_weight": "Equal Weight",
    }

    result = BacktestResult(
        name=name_map.get(strategy, strategy),
        nav=nav_out,
        weights=weights_df,
        risk_contribs=rc_df,
        turnover=turnover_s,
        metrics=metrics,
    )

    logger.info(
        "[%s] CAGR=%s | Sharpe=%s | MaxDD=%s",
        result.name,
        metrics["CAGR"],
        metrics["Sharpe Ratio"],
        metrics["Max Drawdown"],
    )
    return result

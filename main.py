"""
main.py
-------
Entry point for the Risk Parity Portfolio Construction project.

Workflow
--------
1. Download multi-asset price data (yfinance)
2. Compute log returns & split train / test
3. Fit risk-parity weights on training data
4. Walk-forward backtest (risk parity, 60/40, equal-weight)
5. Compute OOS performance metrics
6. Generate self-contained HTML tearsheet

Usage
-----
    python main.py [--start 2010-01-01] [--end 2024-12-31]
                   [--oos-start 2020-01-01] [--cov {sample,ledoit_wolf,ewma}]
                   [--output outputs/tearsheet.html]

PEP 8 compliant | fully documented | error-checked
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# ---- add src/ to path so imports resolve whether run from root or src/
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np  # noqa: E402

from data_loader import download_prices, compute_returns, train_test_split_dates  # noqa: E402
from risk_engine import (  # noqa: E402
    optimize_risk_parity,
    ledoit_wolf_covariance,
    portfolio_volatility,
    risk_contribution_pct,
)
from backtest import run_backtest, compute_metrics  # noqa: E402
from visualizer import build_tearsheet  # noqa: E402

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

N_EQUITIES = 3   # SPY, EFA, EEM are the first 3 tickers


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Risk Parity Portfolio Construction")
    p.add_argument("--start",     default="2010-01-01", help="Data start date (ISO)")
    p.add_argument("--end",       default="2024-12-31", help="Data end date (ISO)")
    p.add_argument("--oos-start", default="2020-01-01", help="OOS start date (ISO)")
    p.add_argument("--cov",       default="ledoit_wolf",
                   choices=["sample", "ledoit_wolf", "ewma"],
                   help="Covariance estimator")
    p.add_argument("--window",    type=int, default=252,
                   help="Estimation window in trading days")
    p.add_argument("--tc-bps",    type=float, default=5.0,
                   help="Transaction cost (basis points, one-way)")
    p.add_argument("--output",    default="outputs/risk_parity_tearsheet.html",
                   help="Path for the HTML tearsheet")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Helper: print risk decomposition table
# ---------------------------------------------------------------------------

def _print_risk_decomp(weights: np.ndarray, cov: np.ndarray, tickers: list[str]) -> None:
    rc_pct = risk_contribution_pct(weights, cov)
    vol_ann = portfolio_volatility(weights, cov)
    logger.info("=" * 60)
    logger.info("Risk Parity Decomposition  |  Port Vol = %.2f%%", vol_ann * 100)
    logger.info("-" * 60)
    logger.info("%-6s  %-28s  %8s  %8s", "Ticker", "Asset", "Weight", "RC %")
    logger.info("-" * 60)
    for t, w, rc in zip(tickers, weights, rc_pct):
        logger.info("%-6s  %-28s  %7.2f%%  %7.2f%%", t, t, w * 100, rc * 100)
    logger.info("=" * 60)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    logger.info("=" * 60)
    logger.info("Risk Parity Portfolio Construction")
    logger.info("=" * 60)

    # ------------------------------------------------------------------
    # 1. Data
    # ------------------------------------------------------------------
    logger.info("Step 1/5 — Downloading price data ...")
    prices = download_prices(start=args.start, end=args.end)
    tickers = list(prices.columns)
    logger.info("Tickers in universe: %s", tickers)

    returns = compute_returns(prices, method="simple", frequency="daily")

    train_returns, test_returns = train_test_split_dates(
        returns, test_start=args.oos_start
    )

    # ------------------------------------------------------------------
    # 2. Fit risk-parity weights on TRAINING data
    # ------------------------------------------------------------------
    logger.info("Step 2/5 — Fitting risk-parity weights on training data ...")

    cov_train = ledoit_wolf_covariance(train_returns)
    rp_weights = optimize_risk_parity(cov_train)

    _print_risk_decomp(rp_weights, cov_train, tickers)

    # ------------------------------------------------------------------
    # 3. Walk-forward backtest  (uses full returns for NAV continuity)
    # ------------------------------------------------------------------
    logger.info("Step 3/5 — Running walk-forward backtests ...")

    n_eq = min(N_EQUITIES, len(tickers))
    common_kwargs = dict(
        estimation_window=args.window,
        rebalance_freq="ME",
        transaction_cost_bps=args.tc_bps,
        n_equities=n_eq,
        cov_estimator=args.cov,
    )

    rp_result = run_backtest(returns, strategy="risk_parity", **common_kwargs)
    bench_result = run_backtest(returns, strategy="60_40", **common_kwargs)
    ew_result = run_backtest(returns, strategy="equal_weight", **common_kwargs)

    results = [rp_result, bench_result, ew_result]

    # ------------------------------------------------------------------
    # 4. OOS metrics summary
    # ------------------------------------------------------------------
    logger.info("Step 4/5 — Computing OOS performance metrics ...")

    logger.info("")
    logger.info("OUT-OF-SAMPLE RESULTS (%s → end)", args.oos_start)
    logger.info("=" * 60)

    header = f"{'Metric':<26} {'Risk Parity':>14} {'60/40':>14} {'Eq. Weight':>14}"
    logger.info(header)
    logger.info("-" * 70)

    oos_metrics = {}
    for r in results:
        oos_nav = r.nav[r.nav.index >= args.oos_start]
        if len(oos_nav) > 10:
            oos_metrics[r.name] = compute_metrics(oos_nav)
        else:
            oos_metrics[r.name] = r.metrics

    all_keys = list(list(oos_metrics.values())[0].keys())
    for k in all_keys:
        row = f"{k:<26}"
        for r in results:
            row += f"  {oos_metrics[r.name].get(k, '—'):>14}"
        logger.info(row)

    logger.info("=" * 60)

    # ------------------------------------------------------------------
    # 5. Tearsheet
    # ------------------------------------------------------------------
    logger.info("Step 5/5 — Building HTML tearsheet ...")
    tearsheet_path = build_tearsheet(
        results=results,
        returns_full=returns,
        output_path=args.output,
        oos_start=args.oos_start,
    )

    logger.info("")
    logger.info("✅  Done!  Tearsheet → %s", tearsheet_path)


if __name__ == "__main__":
    main()

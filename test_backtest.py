"""
tests/test_backtest.py
-----------------------
Unit tests for the backtest module.

Run with:  pytest tests/ -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from backtest import compute_metrics, run_backtest  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

RNG = np.random.default_rng(99)
N_ASSETS = 6
T = 800  # enough for estimation window + rebalances


def _make_returns(seed: int = 99) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-01", periods=T)
    data = rng.normal(0.0003, 0.01, size=(T, N_ASSETS))
    cols = ["SPY", "EFA", "EEM", "TLT", "GLD", "TIP"]
    return pd.DataFrame(data, index=dates, columns=cols)


@pytest.fixture
def sample_returns() -> pd.DataFrame:
    return _make_returns()


@pytest.fixture
def constant_nav() -> pd.Series:
    dates = pd.bdate_range("2020-01-01", periods=252)
    vals = np.cumprod(1 + np.full(252, 0.0004))
    return pd.Series(vals, index=dates)


# ---------------------------------------------------------------------------
# compute_metrics
# ---------------------------------------------------------------------------

class TestComputeMetrics:
    def test_keys_present(self, constant_nav):
        m = compute_metrics(constant_nav)
        expected_keys = [
            "Total Return", "CAGR", "Volatility (Ann.)", "Sharpe Ratio",
            "Max Drawdown", "Calmar Ratio", "Sortino Ratio",
            "VaR (95%, Daily)", "CVaR (95%, Daily)",
        ]
        for k in expected_keys:
            assert k in m, f"Missing metric: {k}"

    def test_positive_cagr_for_growing_nav(self, constant_nav):
        m = compute_metrics(constant_nav)
        cagr = float(m["CAGR"].strip("%")) / 100
        assert cagr > 0

    def test_max_drawdown_non_positive(self, constant_nav):
        m = compute_metrics(constant_nav)
        dd = float(m["Max Drawdown"].strip("%")) / 100
        assert dd <= 0

    def test_flat_nav_zero_vol(self):
        dates = pd.bdate_range("2020-01-01", periods=100)
        nav = pd.Series(np.ones(100), index=dates)
        m = compute_metrics(nav)
        vol = float(m["Volatility (Ann.)"].strip("%")) / 100
        assert vol < 1e-6

    def test_returns_formatted_as_strings(self, constant_nav):
        m = compute_metrics(constant_nav)
        for v in m.values():
            assert isinstance(v, str)


# ---------------------------------------------------------------------------
# run_backtest
# ---------------------------------------------------------------------------

class TestRunBacktest:
    def test_risk_parity_nav_starts_near_one(self, sample_returns):
        result = run_backtest(sample_returns, strategy="risk_parity",
                              estimation_window=252, n_equities=3)
        assert abs(result.nav.iloc[0] - 1.0) < 0.01

    def test_60_40_nav_length(self, sample_returns):
        result = run_backtest(sample_returns, strategy="60_40",
                              estimation_window=252, n_equities=3)
        assert len(result.nav) > 0

    def test_equal_weight_weights_uniform(self, sample_returns):
        result = run_backtest(sample_returns, strategy="equal_weight",
                              estimation_window=252, n_equities=3)
        if not result.weights.empty:
            row = result.weights.iloc[0].values
            np.testing.assert_allclose(row, np.ones(N_ASSETS) / N_ASSETS, atol=0.01)

    def test_risk_parity_weights_sum_to_one(self, sample_returns):
        result = run_backtest(sample_returns, strategy="risk_parity",
                              estimation_window=252, n_equities=3)
        if not result.weights.empty:
            sums = result.weights.sum(axis=1)
            np.testing.assert_allclose(sums.values, np.ones(len(sums)), atol=1e-4)

    def test_result_has_metrics(self, sample_returns):
        result = run_backtest(sample_returns, strategy="risk_parity",
                              estimation_window=252, n_equities=3)
        assert isinstance(result.metrics, dict)
        assert "CAGR" in result.metrics

    def test_invalid_strategy_raises(self, sample_returns):
        with pytest.raises((ValueError, Exception)):
            run_backtest(sample_returns, strategy="bad_strategy",
                         estimation_window=252, n_equities=3)

    def test_risk_contrib_sums_to_one(self, sample_returns):
        result = run_backtest(sample_returns, strategy="risk_parity",
                              estimation_window=252, n_equities=3)
        if not result.risk_contribs.empty:
            sums = result.risk_contribs.sum(axis=1)
            np.testing.assert_allclose(sums.values, np.ones(len(sums)), atol=0.02)

    def test_backtest_result_name(self, sample_returns):
        result = run_backtest(sample_returns, strategy="60_40",
                              estimation_window=252, n_equities=3)
        assert result.name == "60/40 Benchmark"

    def test_nav_all_positive(self, sample_returns):
        result = run_backtest(sample_returns, strategy="risk_parity",
                              estimation_window=252, n_equities=3)
        assert (result.nav > 0).all()

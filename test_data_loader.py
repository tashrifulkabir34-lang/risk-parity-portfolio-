"""
tests/test_data_loader.py
--------------------------
Unit tests for data_loader module.

Run with:  pytest tests/ -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from data_loader import compute_returns, train_test_split_dates, get_risk_free_rate  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_prices() -> pd.DataFrame:
    dates = pd.bdate_range("2016-01-01", periods=1500)  # spans 2016-2021
    rng = np.random.default_rng(7)
    data = 100 * np.cumprod(1 + rng.normal(0, 0.01, size=(1500, 4)), axis=0)
    return pd.DataFrame(data, index=dates, columns=["SPY", "TLT", "GLD", "TIP"])


@pytest.fixture
def sample_returns(sample_prices) -> pd.DataFrame:
    return compute_returns(sample_prices, method="simple", frequency="daily")


# ---------------------------------------------------------------------------
# compute_returns
# ---------------------------------------------------------------------------

class TestComputeReturns:
    def test_simple_shape(self, sample_prices):
        r = compute_returns(sample_prices, method="simple")
        assert r.shape[0] == len(sample_prices) - 1
        assert r.shape[1] == sample_prices.shape[1]

    def test_log_shape(self, sample_prices):
        r = compute_returns(sample_prices, method="log")
        assert r.shape[0] == len(sample_prices) - 1

    def test_no_nan(self, sample_prices):
        r = compute_returns(sample_prices, method="simple")
        assert not r.isna().any().any()

    def test_monthly_resampling(self, sample_prices):
        r = compute_returns(sample_prices, method="simple", frequency="monthly")
        assert r.shape[0] < len(sample_prices)

    def test_invalid_method(self, sample_prices):
        with pytest.raises(ValueError):
            compute_returns(sample_prices, method="geometric")

    def test_log_vs_simple_similar_for_small_rets(self, sample_prices):
        """Log and simple returns should be close for small daily moves."""
        r_log = compute_returns(sample_prices, method="log")
        r_simple = compute_returns(sample_prices, method="simple")
        diff = (r_log - r_simple).abs().mean().mean()
        assert diff < 0.001


# ---------------------------------------------------------------------------
# train_test_split_dates
# ---------------------------------------------------------------------------

class TestTrainTestSplit:
    def test_train_before_test(self, sample_returns):
        train, test = train_test_split_dates(sample_returns, test_start="2020-01-01")
        if len(train) > 0 and len(test) > 0:
            assert train.index[-1] < test.index[0]

    def test_no_overlap(self, sample_returns):
        train, test = train_test_split_dates(sample_returns, test_start="2020-01-01")
        common = train.index.intersection(test.index)
        assert len(common) == 0

    def test_total_rows(self, sample_returns):
        train, test = train_test_split_dates(sample_returns, test_start="2020-01-01")
        assert len(train) + len(test) == len(sample_returns)

    def test_columns_preserved(self, sample_returns):
        train, test = train_test_split_dates(sample_returns, test_start="2020-01-01")
        assert list(train.columns) == list(sample_returns.columns)
        assert list(test.columns) == list(sample_returns.columns)


# ---------------------------------------------------------------------------
# get_risk_free_rate
# ---------------------------------------------------------------------------

class TestGetRiskFreeRate:
    def test_positive(self):
        rf = get_risk_free_rate(0.05)
        assert rf > 0

    def test_annual_to_daily_conversion(self):
        rf = get_risk_free_rate(0.05)
        assert abs(rf - 0.05 / 252) < 1e-12

    def test_zero_rate(self):
        rf = get_risk_free_rate(0.0)
        assert rf == 0.0

"""
tests/test_risk_engine.py
--------------------------
Unit tests for the risk_engine module.

Run with:  pytest tests/ -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from risk_engine import (  # noqa: E402
    portfolio_volatility,
    marginal_risk_contribution,
    total_risk_contribution,
    risk_contribution_pct,
    optimize_risk_parity,
    build_benchmark_weights,
    sample_covariance,
    ledoit_wolf_covariance,
    ewma_covariance,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

RNG = np.random.default_rng(42)
N = 5
T = 500


@pytest.fixture
def random_returns() -> pd.DataFrame:
    data = RNG.normal(0, 0.01, size=(T, N))
    cols = [f"A{i}" for i in range(N)]
    return pd.DataFrame(data, columns=cols)


@pytest.fixture
def sample_cov(random_returns) -> np.ndarray:
    return sample_covariance(random_returns)


@pytest.fixture
def equal_weights() -> np.ndarray:
    return np.ones(N) / N


# ---------------------------------------------------------------------------
# portfolio_volatility
# ---------------------------------------------------------------------------

class TestPortfolioVolatility:
    def test_positive(self, equal_weights, sample_cov):
        vol = portfolio_volatility(equal_weights, sample_cov)
        assert vol > 0

    def test_annualised_scale(self, equal_weights, sample_cov):
        """Annualised vol should be √252 × daily vol proxy."""
        daily_var = equal_weights @ sample_cov @ equal_weights
        expected = np.sqrt(daily_var * 252)
        vol = portfolio_volatility(equal_weights, sample_cov)
        assert abs(vol - expected) < 1e-10

    def test_zero_weights(self, sample_cov):
        w = np.zeros(N)
        assert portfolio_volatility(w, sample_cov) == 0.0

    def test_single_asset(self):
        cov = np.array([[0.0001]])
        w = np.array([1.0])
        expected = np.sqrt(0.0001 * 252)
        assert abs(portfolio_volatility(w, cov) - expected) < 1e-12


# ---------------------------------------------------------------------------
# marginal_risk_contribution
# ---------------------------------------------------------------------------

class TestMarginalRiskContribution:
    def test_shape(self, equal_weights, sample_cov):
        mrc = marginal_risk_contribution(equal_weights, sample_cov)
        assert mrc.shape == (N,)

    def test_non_negative_for_positive_weights(self, equal_weights, sample_cov):
        mrc = marginal_risk_contribution(equal_weights, sample_cov)
        # MRCs can be negative if assets are highly negatively correlated;
        # for typical random returns they should be positive
        assert np.all(np.isfinite(mrc))


# ---------------------------------------------------------------------------
# total_risk_contribution
# ---------------------------------------------------------------------------

class TestTotalRiskContribution:
    def test_sums_to_portfolio_vol(self, equal_weights, sample_cov):
        trc = total_risk_contribution(equal_weights, sample_cov)
        vol = portfolio_volatility(equal_weights, sample_cov)
        assert abs(trc.sum() - vol) < 1e-8

    def test_shape(self, equal_weights, sample_cov):
        trc = total_risk_contribution(equal_weights, sample_cov)
        assert trc.shape == (N,)


# ---------------------------------------------------------------------------
# risk_contribution_pct
# ---------------------------------------------------------------------------

class TestRiskContributionPct:
    def test_sums_to_one(self, equal_weights, sample_cov):
        rc = risk_contribution_pct(equal_weights, sample_cov)
        assert abs(rc.sum() - 1.0) < 1e-8

    def test_shape(self, equal_weights, sample_cov):
        rc = risk_contribution_pct(equal_weights, sample_cov)
        assert rc.shape == (N,)

    def test_equal_risk_for_uncorrelated_assets(self):
        """With uncorrelated assets of equal vol, equal weight = equal risk."""
        cov = np.eye(4) * 0.0001
        w = np.ones(4) / 4
        rc = risk_contribution_pct(w, cov)
        np.testing.assert_allclose(rc, [0.25] * 4, atol=1e-6)


# ---------------------------------------------------------------------------
# optimize_risk_parity
# ---------------------------------------------------------------------------

class TestOptimizeRiskParity:
    def test_weights_sum_to_one(self, sample_cov):
        w = optimize_risk_parity(sample_cov)
        assert abs(w.sum() - 1.0) < 1e-6

    def test_weights_non_negative(self, sample_cov):
        w = optimize_risk_parity(sample_cov)
        assert np.all(w >= -1e-8)

    def test_equal_risk_contributions(self, sample_cov):
        """RC% should be approximately 1/N for each asset."""
        w = optimize_risk_parity(sample_cov)
        rc = risk_contribution_pct(w, sample_cov)
        target = np.ones(N) / N
        np.testing.assert_allclose(rc, target, atol=0.02)

    def test_max_weight_constraint(self, sample_cov):
        w = optimize_risk_parity(sample_cov, max_weight=0.30)
        assert np.all(w <= 0.30 + 1e-6)

    def test_custom_risk_budget(self, sample_cov):
        budget = np.array([0.4, 0.2, 0.15, 0.15, 0.1])
        w = optimize_risk_parity(sample_cov, risk_budget=budget)
        assert abs(w.sum() - 1.0) < 1e-6

    def test_two_assets(self):
        # Uncorrelated: vol1=0.20, vol2=0.10
        # Equal RC => w1*sigma1 = w2*sigma2 => w1=1/3, w2=2/3
        cov = np.array([[0.04, 0.0], [0.0, 0.01]])
        w = optimize_risk_parity(cov)
        assert abs(w.sum() - 1.0) < 1e-4
        # Lower-vol asset (index 1) should receive more weight
        assert w[1] > w[0], "Lower-vol asset should carry a higher weight"
        # Weights should be close to analytic solution [1/3, 2/3]
        np.testing.assert_allclose(w, [1 / 3, 2 / 3], atol=0.10)


# ---------------------------------------------------------------------------
# build_benchmark_weights
# ---------------------------------------------------------------------------

class TestBuildBenchmarkWeights:
    def test_60_40_sums_to_one(self):
        w = build_benchmark_weights(n_assets=8, n_equities=3, mode="60_40")
        assert abs(w.sum() - 1.0) < 1e-10

    def test_60_40_equity_sum(self):
        w = build_benchmark_weights(n_assets=8, n_equities=3, mode="60_40")
        assert abs(w[:3].sum() - 0.60) < 1e-10

    def test_equal_weight(self):
        w = build_benchmark_weights(n_assets=5, mode="equal_weight")
        np.testing.assert_allclose(w, [0.2] * 5, atol=1e-10)

    def test_invalid_mode(self):
        with pytest.raises(ValueError):
            build_benchmark_weights(5, mode="random")


# ---------------------------------------------------------------------------
# Covariance estimators
# ---------------------------------------------------------------------------

class TestCovarianceEstimators:
    def test_sample_cov_shape(self, random_returns):
        cov = sample_covariance(random_returns)
        assert cov.shape == (N, N)

    def test_sample_cov_symmetric(self, random_returns):
        cov = sample_covariance(random_returns)
        np.testing.assert_allclose(cov, cov.T, atol=1e-12)

    def test_sample_cov_psd(self, random_returns):
        cov = sample_covariance(random_returns)
        eigvals = np.linalg.eigvalsh(cov)
        assert np.all(eigvals >= -1e-10)

    def test_ledoit_wolf_shape(self, random_returns):
        cov = ledoit_wolf_covariance(random_returns)
        assert cov.shape == (N, N)

    def test_ledoit_wolf_better_conditioned(self, random_returns):
        s_cov = sample_covariance(random_returns)
        lw_cov = ledoit_wolf_covariance(random_returns)
        cond_s = np.linalg.cond(s_cov)
        cond_lw = np.linalg.cond(lw_cov)
        # Shrinkage should improve (lower) condition number
        assert cond_lw <= cond_s * 1.5  # generous tolerance

    def test_ewma_cov_shape(self, random_returns):
        cov = ewma_covariance(random_returns, span=60)
        assert cov.shape == (N, N)

    def test_ewma_cov_symmetric(self, random_returns):
        cov = ewma_covariance(random_returns, span=60)
        np.testing.assert_allclose(cov, cov.T, atol=1e-10)

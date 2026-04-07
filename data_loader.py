"""
data_loader.py
--------------
Downloads and pre-processes historical price data for a multi-asset
risk parity universe using yfinance.  Falls back to realistic synthetic
data (see synthetic_data.py) when live feeds are unavailable.

Assets
------
Equities  : SPY  (US large-cap), EFA  (developed ex-US), EEM (EM)
Fixed Income: TLT  (US 20+ yr Treasuries), IEF (US 7-10 yr Treasuries)
Commodities: GLD  (Gold), GSG  (broad commodity)
TIPS      : TIP   (inflation-linked bonds)

PEP 8 compliant | fully documented | error-checked
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Universe definition
# ---------------------------------------------------------------------------

ASSETS: dict[str, str] = {
    "SPY": "US Equities (S&P 500)",
    "EFA": "Developed Intl Equities",
    "EEM": "Emerging Market Equities",
    "TLT": "US Long-Term Bonds (20yr+)",
    "IEF": "US Intermediate Bonds (7-10yr)",
    "GLD": "Gold",
    "GSG": "Broad Commodities",
    "TIP": "US TIPS (Inflation-Linked)",
}

DEFAULT_START = "2010-01-01"
DEFAULT_END = "2024-12-31"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def download_prices(
    tickers: Optional[list[str]] = None,
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
    dropna_threshold: float = 0.10,
) -> pd.DataFrame:
    """Download adjusted close prices via yfinance, with synthetic fallback.

    When yfinance is unavailable (network restrictions, CI environments),
    the function automatically falls back to the synthetic_data module
    which generates realistic correlated price paths calibrated to
    historical asset-class behaviour.

    Parameters
    ----------
    tickers : list[str], optional
        Ticker symbols. Defaults to the full ASSETS universe.
    start, end : str
        ISO date strings for the download window.
    dropna_threshold : float
        Columns with missing fraction > threshold are dropped.

    Returns
    -------
    pd.DataFrame
        Daily adjusted close prices, forward-filled then back-filled.
    """
    if tickers is None:
        tickers = list(ASSETS.keys())

    logger.info("Downloading %d tickers from %s to %s ...", len(tickers), start, end)

    try:
        raw: pd.DataFrame = yf.download(
            tickers,
            start=start,
            end=end,
            auto_adjust=True,
            progress=False,
            threads=True,
        )

        if isinstance(raw.columns, pd.MultiIndex):
            prices = raw["Close"].copy()
        else:
            prices = raw[["Close"]].copy()
            prices.columns = tickers[:1]

        missing_frac = prices.isna().mean()
        bad = missing_frac[missing_frac > dropna_threshold].index.tolist()
        if bad:
            logger.warning(
                "Dropping tickers with >%.0f%% missing: %s",
                dropna_threshold * 100, bad,
            )
            prices.drop(columns=bad, inplace=True)

        if prices.shape[1] < 2 or len(prices) < 100:
            raise ValueError(
                f"Insufficient data: {prices.shape[1]} tickers, {len(prices)} rows."
            )

        prices = prices.ffill().bfill()
        logger.info(
            "Downloaded live prices: %s tickers, %d rows",
            list(prices.columns), len(prices),
        )
        return prices

    except Exception as exc:
        logger.warning(
            "yfinance download failed (%s). Using synthetic data.", exc
        )
        from synthetic_data import generate_prices
        prices = generate_prices(start=start, end=end)
        logger.info(
            "Synthetic prices: %s tickers, %d rows",
            list(prices.columns), len(prices),
        )
        return prices


def compute_returns(
    prices: pd.DataFrame,
    method: str = "simple",
    frequency: str = "daily",
) -> pd.DataFrame:
    """Compute returns from price series.

    Parameters
    ----------
    prices : pd.DataFrame
        Adjusted close prices.
    method : {'log', 'simple'}
        Return calculation method.
    frequency : {'daily', 'weekly', 'monthly'}
        Resampling frequency (applied before return calc).

    Returns
    -------
    pd.DataFrame
        Return series, first row dropped.
    """
    freq_map = {"daily": None, "weekly": "W", "monthly": "ME"}
    resample_freq = freq_map.get(frequency)

    if resample_freq:
        prices = prices.resample(resample_freq).last()

    if method == "log":
        returns = np.log(prices / prices.shift(1)).dropna()
    elif method == "simple":
        returns = prices.pct_change().dropna()
    else:
        raise ValueError(f"method must be 'log' or 'simple', got '{method}'")

    logger.info(
        "Computed %s %s returns: shape %s", frequency, method, returns.shape
    )
    return returns


def train_test_split_dates(
    returns: pd.DataFrame,
    test_start: str = "2020-01-01",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split return series into in-sample and out-of-sample periods.

    Parameters
    ----------
    returns : pd.DataFrame
    test_start : str
        First date of the out-of-sample (test) window.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (train_returns, test_returns)
    """
    train = returns[returns.index < test_start]
    test = returns[returns.index >= test_start]

    if len(train) > 0 and len(test) > 0:
        logger.info(
            "Train: %s → %s  |  Test (OOS): %s → %s",
            train.index[0].date(),
            train.index[-1].date(),
            test.index[0].date(),
            test.index[-1].date(),
        )
    else:
        logger.warning(
            "Train rows=%d  Test rows=%d — check test_start vs data range.",
            len(train), len(test),
        )
    return train, test


def get_risk_free_rate(annual_rate: float = 0.05) -> float:
    """Return a daily risk-free rate proxy.

    Parameters
    ----------
    annual_rate : float
        Annualised risk-free rate (e.g. 0.05 for 5 %).

    Returns
    -------
    float
        Daily risk-free rate.
    """
    return annual_rate / 252

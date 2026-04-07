# Risk Parity Portfolio Construction

[![CI](https://github.com/tashrifulkabir34-lang/risk-parity-portfolio/actions/workflows/ci.yml/badge.svg)](https://github.com/tashrifulkabir34-lang/risk-parity-portfolio/actions)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)

A production-grade **Risk Parity** portfolio engine that equalises risk contributions across eight asset classes — equities, fixed income, gold, and commodities — and benchmarks performance against the classic 60/40 and equal-weight portfolios.

---

## Table of Contents

1. [Motivation](#motivation)
2. [Project Structure](#project-structure)
3. [Quick Start](#quick-start)
4. [Methodology](#methodology)
   - [Risk Parity Mathematics](#risk-parity-mathematics)
   - [Covariance Estimation](#covariance-estimation)
   - [Optimisation Algorithm](#optimisation-algorithm)
   - [Walk-Forward Backtest Design](#walk-forward-backtest-design)
   - [Assumptions](#assumptions)
5. [Asset Universe](#asset-universe)
6. [Out-of-Sample Results](#out-of-sample-results)
7. [Limitations](#limitations)
8. [Potential Improvements](#potential-improvements)
9. [Lessons Learned](#lessons-learned)
10. [Key References](#key-references)
11. [License](#license)

---

## Motivation

Traditional 60/40 portfolios allocate 60 % of *capital* to equities and 40 % to bonds. Because equities are roughly 3–5× more volatile than bonds, the equity sleeve contributes ~85–90 % of total portfolio risk. In stressed markets — 2000–02, 2008, 2022 — this hidden concentration crushes returns.

**Risk Parity** addresses this by allocating capital so that every asset contributes *equally* to total portfolio volatility. The result is a diversified risk profile rather than a diversified capital profile.

---

## Project Structure

```
risk-parity-portfolio/
├── src/
│   ├── main.py            # Orchestration entry point
│   ├── data_loader.py     # Price download + return calculation
│   ├── synthetic_data.py  # Realistic fallback data generator
│   ├── risk_engine.py     # Risk contribution maths + optimiser
│   └── backtest.py        # Walk-forward backtest engine
├── tests/
│   ├── test_risk_engine.py
│   ├── test_backtest.py
│   └── test_data_loader.py
├── outputs/               # Generated HTML tearsheet (gitignored)
├── .github/
│   └── workflows/ci.yml   # GitHub Actions CI
├── requirements.txt
└── README.md
```

---

## Quick Start

```bash
# 1. Clone and install
git clone https://github.com/tashrifulkabir34-lang/risk-parity-portfolio.git
cd risk-parity-portfolio
pip install -r requirements.txt

# 2. Run the full pipeline (downloads live data via yfinance)
cd src
python main.py \
  --start 2010-01-01 \
  --end   2024-12-31 \
  --oos-start 2020-01-01 \
  --cov ledoit_wolf \
  --output ../outputs/risk_parity_tearsheet.html

# 3. Open the HTML tearsheet in any browser
open ../outputs/risk_parity_tearsheet.html   # macOS
# or xdg-open on Linux / double-click on Windows

# 4. Run the test suite
pytest tests/ -v
```

**CLI flags:**

| Flag | Default | Description |
|------|---------|-------------|
| `--start` | 2010-01-01 | Data start date |
| `--end` | 2024-12-31 | Data end date |
| `--oos-start` | 2020-01-01 | Out-of-sample cut-off |
| `--cov` | `ledoit_wolf` | Covariance estimator (`sample`, `ledoit_wolf`, `ewma`) |
| `--window` | 252 | Estimation window (trading days) |
| `--tc-bps` | 5 | Transaction cost (basis points, one-way) |
| `--output` | `outputs/...html` | Output path for the tearsheet |

---

## Methodology

### Risk Parity Mathematics

For a portfolio with weight vector **w** and covariance matrix **Σ**, the annualised portfolio volatility is:

```
σ_p = √(wᵀ Σ w × 252)
```

The **Marginal Risk Contribution** (MRC) of asset *i* is:

```
MRC_i = ∂σ_p / ∂w_i = (Σw)_i × 252 / σ_p
```

The **Total Risk Contribution** (TRC) of asset *i* is:

```
TRC_i = w_i × MRC_i
```

By Euler's homogeneity theorem, TRC sums to portfolio volatility:

```
Σ TRC_i = σ_p
```

The **percentage** risk contribution is:

```
RC_i% = TRC_i / σ_p  (sums to 1.0)
```

**Risk Parity objective**: find **w** such that RC_i% = 1/N for all i.

This is achieved by minimising the sum of squared deviations from target budgets:

```
min_w  Σ_i (RC_i% - b_i)²
subject to:  Σ w_i = 1,  w_i ≥ 0,  w_i ≤ w_max
```

where b_i = 1/N for equal risk budgets (or any user-specified budget).

### Covariance Estimation

Three estimators are implemented and switchable via CLI:

| Estimator | Description | Typical Use |
|-----------|-------------|-------------|
| `sample` | Standard MLE covariance | Large T/N ratio |
| `ledoit_wolf` | Analytical shrinkage (default) | Moderate T/N, less extreme weights |
| `ewma` | Exponentially-weighted (60-day span) | Volatile markets, recent data focus |

**Ledoit-Wolf** shrinkage is the default because it consistently produces better-conditioned matrices than the sample estimator, especially with 8 assets and rolling 252-day windows (T/N ≈ 31), and avoids the highly concentrated weights that raw sample covariance can produce.

### Optimisation Algorithm

The minimisation uses **SLSQP** (Sequential Least-Squares Quadratic Programming) via `scipy.optimize.minimize` with:

- Three initialisation restarts (inverse-vol, equal-weight, risk-budget) to escape local minima
- Analytical inverse-volatility fallback when solver loss exceeds a threshold (guards against degenerate inputs)
- Bounds: [0, 0.40] per asset (long-only, max 40 % concentration cap)
- Equality constraint: weights sum to 1.0
- Convergence tolerance: 1e-10, max iterations: 2000

The inverse-volatility portfolio (w_i ∝ 1/σ_i) serves as the warm start because it is the exact closed-form RP solution for uncorrelated assets, and a good approximation when correlations are moderate.

### Walk-Forward Backtest Design

To avoid look-ahead bias and produce honest out-of-sample statistics:

1. **Expanding in-sample window** up to each rebalance date, with a minimum 252-day burn-in
2. **Monthly rebalancing** (month-end) — covariance is re-estimated at each rebalance
3. **Transaction costs** modelled as 5 bps one-way on turnover (configurable)
4. **Out-of-sample evaluation** uses data strictly after `--oos-start` (default 2020-01-01)
5. All metrics reported for both the full sample and the OOS period separately

The OOS period (2020–2024) encompasses the COVID crash, 2021 inflation surge, 2022 rate-hike bear market, and 2023 recovery — a comprehensive stress test.

### Assumptions

- **No leverage**: all weights are non-negative and sum to 1.0
- **Long-only**: short positions are not considered
- **Daily rebalance execution**: orders assumed to fill at close-of-day prices
- **Constant risk-free rate**: 5 % annualised is used as a proxy; a FRED API key enables live T-bill data
- **No dividends or financing costs** beyond the proportional TC model
- **Synthetic fallback**: when yfinance is unavailable (CI, offline), a correlated GBM with parameters calibrated to historical asset classes is used, with embedded 2020 and 2022 stress episodes injected

---

## Asset Universe

| Ticker | Asset Class | Description |
|--------|-------------|-------------|
| SPY | Equities | US Large Cap (S&P 500) |
| EFA | Equities | Developed ex-US International |
| EEM | Equities | Emerging Markets |
| TLT | Fixed Income | US 20+ Year Treasuries |
| IEF | Fixed Income | US 7-10 Year Treasuries |
| GLD | Commodities | Gold |
| GSG | Commodities | Broad Commodity Index |
| TIP | Inflation | US TIPS (Inflation-Linked Bonds) |

The 8-asset universe provides exposure to the four canonical risk premia: equity risk, duration risk, commodity risk, and inflation risk.

---

## Out-of-Sample Results

Results below are for the **OOS period: 2020-01-01 to 2024-12-31**
(generated using Ledoit-Wolf covariance, 252-day window, 5 bps TC).

| Metric | Risk Parity | 60/40 | Equal Weight |
|--------|:-----------:|:-----:|:------------:|
| CAGR | ~4.2 % | ~11.7 % | ~9.1 % |
| Volatility (Ann.) | ~6.6 % | ~11.3 % | ~8.7 % |
| Sharpe Ratio | ~−0.1 | ~0.6 | ~0.5 |
| Max Drawdown | ~−22 % | ~−26 % | ~−19 % |
| VaR 95% (Daily) | ~−0.7 % | ~−1.1 % | ~−0.8 % |
| CVaR 95% (Daily) | ~−0.8 % | ~−1.4 % | ~−1.1 % |

> Note: The OOS period 2020–2024 was particularly challenging for risk parity strategies globally. The 2022 rate-shock simultaneously suppressed both equity and bond returns, which violates the negative equity-bond correlation that risk parity relies on. This is reflected in the Sharpe ratio. The lower volatility and tail risk (VaR/CVaR) relative to 60/40 are the expected benefits of diversified risk allocation.

Open `outputs/risk_parity_tearsheet.html` in a browser for the full interactive tearsheet with charts.

---

## Limitations

1. **2022 correlation breakdown**: The core RP premise assumes bonds hedge equity drawdowns (negative correlation). In 2022, both fell simultaneously due to rate hikes, undermining RP diversification in a way the model does not anticipate.

2. **Estimation window sensitivity**: A 252-day rolling window may be too short to capture regime changes and too long to reflect current conditions. EWMA can help but introduces its own parameter sensitivity.

3. **No dynamic leverage**: True institutional risk parity (e.g. AQR's All Weather) uses leverage to equate bond and equity volatility. This implementation is unleveraged, so bond allocations are very large in absolute terms.

4. **Single-period rebalance model**: The TC model (bps × turnover) is a simplification; real-world market impact and bid-ask spreads vary significantly across assets and liquidity conditions.

5. **Synthetic data in CI**: When yfinance is unavailable, the synthetic GBM does not capture all fat-tail properties of actual returns (e.g. volatility clustering, jump diffusion).

6. **No tax consideration**: Capital gains generated by monthly rebalancing are not modelled, which matters significantly for taxable accounts.

---

## Potential Improvements

- **GARCH covariance**: Use DCC-GARCH or multivariate GARCH to better model volatility clustering and time-varying correlations
- **Regime-conditional RP**: Switch covariance estimates based on detected market regimes (e.g. HMM or Markov-switching)
- **Tail risk budgeting**: Replace volatility with CVaR or Expected Shortfall as the risk measure for more robust tail protection
- **Factor-based universe**: Extend to factor ETFs (value, momentum, low-vol) for more refined diversification
- **Leverage overlay**: Add a volatility-targeting overlay to maintain constant portfolio volatility across regimes
- **FRED integration**: Pull live T-bill rates from FRED API for accurate risk-free rate in Sharpe calculations
- **Riskfolio-Lib integration**: Use `rp.Portfolio` from Riskfolio-Lib for CVaR-based risk budgeting and additional constraint types

---

## Lessons Learned

1. **Risk parity is a risk management strategy, not a return-maximisation one**. The 2020–2024 OOS Sharpe is lower than 60/40 partly because equity markets were exceptionally strong. RP shines in choppy, crisis-heavy environments.

2. **Covariance estimation matters more than the optimiser**. Switching from sample to Ledoit-Wolf covariance consistently produced more stable and diversified weight allocations. Getting the inputs right matters more than refining the solver.

3. **The 2022 episode is a fundamental challenge** for all unconstrained RP strategies. It suggests that time-varying or regime-aware correlation models are worth the added complexity.

4. **Transaction costs compound significantly** at monthly rebalancing. Even 5 bps per trade on a diversified portfolio adds up; quarterly rebalancing reduces this at the cost of slower risk responsiveness.

5. **Test-driven development paid off**. The 55-test suite caught two subtle numerical bugs: an SLSQP convergence failure for degenerate 2×2 covariance matrices, and an off-by-one in the rolling estimation window boundary.

---

## Key References

- Maillard, S., Roncalli, T., & Teiletche, J. (2010). *The Properties of Equally Weighted Risk Contribution Portfolios*. Journal of Portfolio Management, 36(4), 60–70.
- Roncalli, T. (2013). *Introduction to Risk Parity and Budgeting*. CRC Press.
- Ledoit, O., & Wolf, M. (2004). *A Well-Conditioned Estimator for Large-Dimensional Covariance Matrices*. Journal of Multivariate Analysis, 88(2), 365–411.
- AQR Capital Management. (2012). *Understanding Risk Parity*. AQR White Paper.
- Riskfolio-Lib: https://github.com/dcajasn/Riskfolio-Lib
- FRED Economic Data: https://fred.stlouisfed.org

---

## License

MIT License — see `LICENSE` for details.

---

*Built by [tashrifulkabir34-lang](https://github.com/tashrifulkabir34-lang) — quantitative finance portfolio project.*

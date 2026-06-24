# Cross-Sectional Factor Strategy - Benchmark Report

## Performance vs benchmarks

| name | cagr | volatility | sharpe | sortino | max_drawdown | calmar | positive_day_rate | n_periods |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cross-sectional ENSEMBLE (top-quantile blend) | 24.19% | 14.62% | 1.21 | 1.36 | -29.37% | 0.82 | 59.53% | 1831 |
| Cross-sectional (top 20%) [single-config] | 24.79% | 14.67% | 1.25 | 1.40 | -29.50% | 0.84 | 60.40% | 1831 |
| Buy&Hold NIFTY 50 | 11.27% | 17.57% | 0.27 | 0.32 | -38.44% | 0.29 | 54.03% | 1825 |
| Equal-weight B&H (universe) | 19.97% | 18.78% | 0.72 | 0.82 | -37.68% | 0.53 | 58.16% | 1831 |

## Overfitting diagnostics

- Annualised Sharpe: **1.11**
- Trials evaluated (selection): **5**
- Return skew / kurtosis: -1.64 / 21.68
- Probabilistic Sharpe Ratio (vs 0): **99.7%**
- Deflated Sharpe Ratio (vs expected best-of-trials): **99.6%**

- Probability of Backtest Overfitting (PBO): **82.1%** (over 252 CSCV splits, 5 configs)

- Stationary-bootstrap 95% CI for annualised Sharpe (1000 resamples): **[0.23, 2.41]** (point 1.21)

- White's Reality Check p-value (best of 5 configs vs equal-weight): **0.353** (low = the edge survives the config search)

_Interpretation: DSR is the probability the true Sharpe exceeds the best you'd expect from luck across all trials; higher is better. PBO is the probability the selected configuration is overfit; lower is better (rule of thumb: < 50%, ideally < 20%). Benchmarks are gross of costs while the strategy is net, so the comparison is conservative._

## Strategy detail

- Universe: 115 liquid NSE names; monthly rebalance; long-only; vol target 0.12.
- Factors: residual (market-model) momentum + low-volatility (price-based, point-in-time clean).
- Avg turnover/rebalance: 0.49; avg holdings: 34; total costs: INR 232,484.
- Caveats: current-constituent universe applied historically (mild survivorship); quality/value excluded from backtest (no free point-in-time fundamentals).

# Cross-Sectional Factor Strategy - Benchmark Report

## Performance vs benchmarks

| name | cagr | volatility | sharpe | sortino | max_drawdown | calmar | positive_day_rate | n_periods |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cross-sectional (top 20%) | 24.83% | 14.67% | 1.25 | 1.40 | -29.50% | 0.84 | 60.35% | 1831 |
| Buy&Hold NIFTY 50 | 11.27% | 17.57% | 0.27 | 0.32 | -38.44% | 0.29 | 54.03% | 1825 |
| Equal-weight B&H (universe) | 19.97% | 18.78% | 0.72 | 0.82 | -37.68% | 0.53 | 58.16% | 1831 |

## Overfitting diagnostics

- Annualised Sharpe: **1.14**
- Trials evaluated (selection): **5**
- Return skew / kurtosis: -1.65 / 20.87
- Probabilistic Sharpe Ratio (vs 0): **99.8%**
- Deflated Sharpe Ratio (vs expected best-of-trials): **99.7%**

- Probability of Backtest Overfitting (PBO): **82.1%** (over 252 CSCV splits, 5 configs)

_Interpretation: DSR is the probability the true Sharpe exceeds the best you'd expect from luck across all trials; higher is better. PBO is the probability the selected configuration is overfit; lower is better (rule of thumb: < 50%, ideally < 20%). Benchmarks are gross of costs while the strategy is net, so the comparison is conservative._

## Strategy detail

- Universe: 115 liquid NSE names; monthly rebalance; long-only; vol target 0.12.
- Factors: residual (market-model) momentum + low-volatility (price-based, point-in-time clean).
- Avg turnover/rebalance: 0.52; avg holdings: 23; total costs: INR 260,521.
- Caveats: current-constituent universe applied historically (mild survivorship); quality/value excluded from backtest (no free point-in-time fundamentals).

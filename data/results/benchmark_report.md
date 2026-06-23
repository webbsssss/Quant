# Quant Strategy Benchmark Report

## Performance vs benchmarks

| name | cagr | volatility | sharpe | sortino | max_drawdown | calmar | positive_day_rate | n_periods |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Strategy (thr=0.01) | -3.35% | 2.58% | -3.81 | -4.50 | -8.59% | -0.39 | 29.04% | 575 |
| Buy&Hold NIFTY 50 | 4.44% | 13.88% | -0.15 | -0.20 | -15.77% | 0.28 | 52.36% | 573 |
| Equal-weight B&H (universe) | -1.44% | 14.56% | -0.54 | -0.81 | -21.87% | -0.07 | 49.39% | 575 |
| Momentum baseline | -0.77% | 2.43% | -2.99 | -3.01 | -3.72% | -0.21 | 25.04% | 575 |

## Overfitting diagnostics

- Annualised Sharpe: **-3.82**
- Trials evaluated (selection): **5**
- Return skew / kurtosis: 0.80 / 18.78
- Probabilistic Sharpe Ratio (vs 0): **0.0%**
- Deflated Sharpe Ratio (vs expected best-of-trials): **0.0%**

- Probability of Backtest Overfitting (PBO): **54.4%** (over 252 CSCV splits, 5 configs)

_Interpretation: DSR is the probability the true Sharpe exceeds the best you'd expect from luck across all trials; higher is better. PBO is the probability the selected configuration is overfit; lower is better (rule of thumb: < 50%, ideally < 20%). Benchmarks are gross of costs while the strategy is net, so the comparison is conservative._
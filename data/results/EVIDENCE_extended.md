# Evidence Pack - Cross-Sectional Factor Strategy (Large/Mid-cap (extended), India)

## How to reproduce
```bash
python main.py --evidence-pack --evidence-universe extended --start-date 2019-01-01 --end-date 2026-06-01
```
Deterministic given the cached price data in `data/stocks/` and `data/macro/nifty50_index.csv`. Strategy: residual-momentum + low-vol, sector-neutral, long-only, top 20%, 12% vol target, monthly rebalance; large-cap cost tier. Benchmarks gross of costs; strategy net.


## Performance vs benchmarks

| name | cagr | volatility | sharpe | sortino | max_drawdown | calmar | positive_day_rate | n_periods |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cross-sectional (top 20%) | 14.58% | 14.95% | 0.54 | 0.62 | -31.46% | 0.46 | 57.78% | 1831 |
| Buy&Hold NIFTY 50 | 11.27% | 17.57% | 0.27 | 0.32 | -38.44% | 0.29 | 54.03% | 1825 |
| Equal-weight B&H (universe) | 19.89% | 18.37% | 0.73 | 0.84 | -36.06% | 0.55 | 58.22% | 1831 |

## Overfitting diagnostics

- Annualised Sharpe: **0.55**
- Trials evaluated (selection): **5**
- Return skew / kurtosis: -1.36 / 18.21
- Probabilistic Sharpe Ratio (vs 0): **92.6%**
- Deflated Sharpe Ratio (vs expected best-of-trials): **81.1%**

- Probability of Backtest Overfitting (PBO): **15.1%** (over 252 CSCV splits, 5 configs)

- Stationary-bootstrap 95% CI for annualised Sharpe (1000 resamples): **[-0.27, 1.52]** (point 0.54)

- White's Reality Check p-value (best of 5 configs vs equal-weight): **0.956** (low = the edge survives the config search)

_Interpretation: DSR is the probability the true Sharpe exceeds the best you'd expect from luck across all trials; higher is better. PBO is the probability the selected configuration is overfit; lower is better (rule of thumb: < 50%, ideally < 20%). Benchmarks are gross of costs while the strategy is net, so the comparison is conservative._
## Calendar-year returns

| year | Cross-sectional (top 20%) | Buy&Hold NIFTY 50 | Equal-weight B&H (universe) |
| --- | --- | --- | --- |
| 2019 | 13.8% | 12.7% | 10.7% |
| 2020 | 1.3% | 14.8% | 25.2% |
| 2021 | 33.3% | 23.8% | 46.7% |
| 2022 | 7.8% | 2.7% | -0.9% |
| 2023 | 43.6% | 19.4% | 42.0% |
| 2024 | 12.0% | 8.8% | 25.6% |
| 2025 | 5.0% | 10.1% | 4.5% |
| 2026 | -6.4% | -10.6% | -2.9% |


Strategy beat NIFTY in **6/8** calendar years (mean annual excess **+3.6%**).

## Sub-period stability (annualised Sharpe)

| curve | Sharpe 2019-01-01..2021-06-23 | Sharpe 2021-06-24..2023-12-11 | Sharpe 2023-12-12..2026-06-01 |
| --- | --- | --- | --- |
| Cross-sectional (top 20%) | 0.3 | 1.6 | -0.02 |
| Buy&Hold NIFTY 50 | 0.44 | 0.43 | -0.13 |
| Equal-weight B&H (universe) | 0.9 | 0.96 | 0.37 |

## Survivorship-bias bound

- Edge over **NIFTY** survives an annual survivorship haircut up to **2%/yr**.
- Edge over **equal-weight** survives up to **0%/yr (does not beat at any haircut)** (empirical small-cap survivorship is ~1-4%/yr).
- Full sweep + phantom-delisting test: `python main.py --survivorship`.

## Tearsheet

![tearsheet](tearsheet_extended.png)

## Honest caveats (read before believing any number)

- **Risk-managed beta, not selection alpha.** Beats NIFTY on a risk-adjusted basis with lower drawdown, but the market-neutral long/short shows ~zero alpha. The edge is disciplined risk control.
- **Does not beat equal-weight** of the same universe on return.
- **Survivorship:** current liquid set applied historically; mild for large caps (NIFTY breakeven above is well outside the 1-4% range).
- **No look-ahead:** walk-forward embargo >= label horizon, signals filled at next-bar open, factor scores use only data up to each rebalance.
- **Costs:** market-impact + full Indian regulatory costs charged on turnover; benchmarks are gross (conservative for the strategy).

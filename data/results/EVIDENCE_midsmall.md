# Evidence Pack — Cross-Sectional Factor Strategy (Mid/Small-cap, India)

## How to reproduce
```bash
python main.py --evidence-pack --evidence-universe midsmall --start-date 2019-01-01 --end-date 2026-06-01
```
Deterministic given the cached price data in `data/stocks/` and `data/macro/nifty50_index.csv`. Strategy: residual-momentum + low-vol, long-only, top 20%, 12% vol target, monthly rebalance; mid-cap cost tier. Benchmarks gross of costs; strategy net.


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
## Calendar-year returns

| year | Cross-sectional (top 20%) | Buy&Hold NIFTY 50 | Equal-weight B&H (universe) |
| --- | --- | --- | --- |
| 2019 | 20.6% | 12.7% | 7.0% |
| 2020 | 30.9% | 14.8% | 47.8% |
| 2021 | 46.8% | 23.8% | 73.3% |
| 2022 | 13.2% | 2.7% | -13.9% |
| 2023 | 48.5% | 19.4% | 42.1% |
| 2024 | 19.6% | 8.8% | 13.7% |
| 2025 | -0.6% | 10.1% | -5.6% |
| 2026 | 2.3% | -10.6% | -0.6% |


Strategy beat NIFTY in **7/8** calendar years (mean annual excess **+12.4%**).

## Sub-period stability (annualised Sharpe)

| curve | Sharpe 2019-01-01..2021-06-23 | Sharpe 2021-06-24..2023-12-11 | Sharpe 2023-12-12..2026-06-01 |
| --- | --- | --- | --- |
| Cross-sectional (top 20%) | 1.58 | 2.0 | 0.32 |
| Buy&Hold NIFTY 50 | 0.44 | 0.43 | -0.13 |
| Equal-weight B&H (universe) | 1.52 | 0.75 | -0.04 |

## Survivorship-bias bound

- Edge over **NIFTY** survives an annual survivorship haircut up to **6%/yr**.
- Edge over **equal-weight** survives up to **3%/yr** (empirical small-cap survivorship is ~1-4%/yr).
- Full sweep + phantom-delisting test: `python main.py --survivorship`.

## Tearsheet

![tearsheet](tearsheet_midsmall.png)

## Honest caveats (read before believing any number)

- **The edge is mostly sector/size allocation + risk control, not within-sector stock selection.** Sector-neutralizing the scores drops the long-only Sharpe from 1.25 to ~0.74 — essentially the equal-weight benchmark (0.72) — so the outperformance comes from tilting into trending, lower-volatility sectors plus the universe's size tilt. A within-sector selection alpha survives (sector-neutral market-neutral long/short Sharpe ~0.30) but it is marginal and regime-dependent (negative in one of three sub-periods). Full attribution: `data/results/SECTOR_ATTRIBUTION.md`.
- **Survivorship is the main caveat and is worse for midcaps:** the universe is current survivors, so absolute returns are inflated. The haircut bound above brackets it; the relative edge is robust (phantom-delisting test), but absolute magnitude needs paid point-in-time data to confirm.
- **Capacity-constrained:** midcap liquidity limits deployable AUM.
- **No look-ahead:** walk-forward embargo ≥ label horizon, signals filled at next-bar open, factor scores use only data up to each rebalance.
- **Costs:** market-impact + full Indian regulatory costs charged on turnover; benchmarks are gross (conservative for the strategy).

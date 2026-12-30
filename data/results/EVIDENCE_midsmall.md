# Evidence Pack - Cross-Sectional Factor Strategy (Mid/Small-cap, India)

## How to reproduce
```bash
python main.py --evidence-pack --evidence-universe midsmall --start-date 2019-01-01 --end-date 2026-06-01 --evidence-target-vol 0.12
```
_Generated in June 2026 with the 12% volatility overlay. Since December 2026 the mid/small-cap
default runs without it, so the flag above is needed to reproduce this file. Out-of-sample
results (2009-2018 and July-December 2026): `docs/VALIDATION_2026_12.md`._

Deterministic given the cached price data in `data/stocks/` and `data/macro/nifty50_index.csv`. Strategy: residual-momentum + low-vol, long-only, top-quantile ENSEMBLE (blend of 10-30%), 12% vol target, monthly rebalance; mid-cap cost tier. Benchmarks gross of costs; strategy net.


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
## Why the ensemble is the headline

The headline strategy is the **top-quantile ensemble** - an equal blend of the 10/15/20/25/30% cut-offs - not a single hand-picked quantile. On this universe the *single-config* quantile choice carries a **Probability of Backtest Overfitting of ~82%**: the cut-off that looks best in-sample very likely disappoints out-of-sample. The ensemble removes that selection entirely - it captures ~97% of the best single config's Sharpe (1.21 vs 1.25) at slightly lower turnover, with no fragile hyperparameter to pick. The single-config curve is retained below for comparison; see the sub-period stability table for the robustness payoff.

## Calendar-year returns

| year | Cross-sectional ENSEMBLE (top-quantile blend) | Cross-sectional (top 20%) [single-config] | Buy&Hold NIFTY 50 | Equal-weight B&H (universe) |
| --- | --- | --- | --- | --- |
| 2019 | 21.3% | 20.6% | 12.7% | 7.0% |
| 2020 | 31.7% | 30.9% | 14.8% | 47.8% |
| 2021 | 44.0% | 46.8% | 23.8% | 73.3% |
| 2022 | 10.8% | 13.2% | 2.7% | -13.9% |
| 2023 | 45.2% | 48.5% | 19.4% | 42.1% |
| 2024 | 22.1% | 19.6% | 8.8% | 13.7% |
| 2025 | 0.7% | -0.6% | 10.1% | -5.6% |
| 2026 | 0.6% | 2.0% | -10.6% | -0.6% |


Strategy beat NIFTY in **7/8** calendar years (mean annual excess **+11.9%**).

## Sub-period stability (annualised Sharpe)

| curve | Sharpe 2019-01-01..2021-06-23 | Sharpe 2021-06-24..2023-12-11 | Sharpe 2023-12-12..2026-06-01 |
| --- | --- | --- | --- |
| Cross-sectional ENSEMBLE (top-quantile blend) | 1.55 | 1.83 | 0.38 |
| Cross-sectional (top 20%) [single-config] | 1.58 | 2.0 | 0.31 |
| Buy&Hold NIFTY 50 | 0.44 | 0.43 | -0.13 |
| Equal-weight B&H (universe) | 1.52 | 0.75 | -0.04 |

## Survivorship-bias bound

- Edge over **NIFTY** survives an annual survivorship haircut up to **6%/yr**.
- Edge over **equal-weight** survives up to **3%/yr** (empirical small-cap survivorship is ~1-4%/yr).
- Full sweep + phantom-delisting test: `python main.py --survivorship`.

## Tearsheet

![tearsheet](tearsheet_midsmall.png)

## Honest caveats (read before believing any number)

- **The edge is mostly sector/size allocation + risk control, not within-sector stock selection.** Sector-neutralizing the scores drops the long-only Sharpe from 1.25 to ~0.74 - essentially the equal-weight benchmark (0.72) - so the outperformance comes from tilting into trending, lower-volatility sectors plus the universe's size tilt. A within-sector selection alpha survives (sector-neutral market-neutral long/short Sharpe ~0.30) but it is marginal and regime-dependent (negative in one of three sub-periods). Full attribution: `data/results/SECTOR_ATTRIBUTION.md`.
- **Survivorship is the main caveat and is worse for midcaps:** the universe is current survivors, so absolute returns are inflated. The haircut bound above brackets it; the relative edge is robust (phantom-delisting test), but absolute magnitude needs paid point-in-time data to confirm.
- **Capacity-constrained:** midcap liquidity limits deployable AUM.
- **No look-ahead:** walk-forward embargo >= label horizon, signals filled at next-bar open, factor scores use only data up to each rebalance.
- **Costs:** market-impact + full Indian regulatory costs charged on turnover; benchmarks are gross (conservative for the strategy).

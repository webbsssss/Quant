# Pre-registered test plan: mid/small-cap factor strategy, new-data tests

Written 29 Dec 2026, before any backtest was run on data before 2019-01-01 or after 2026-06-01.

## Frozen strategy (no changes allowed)
The evidence-pack headline exactly as coded in webbsssss/Quant at commit da9697b:
residual momentum + low volatility, long-only, top-quantile ensemble (10/15/20/25/30%), equal weights,
12% volatility overlay as implemented in `backtest_weights`, monthly rebalance, mid-cap cost tier,
Rs 10 lakh starting capital, risk-free rate 6.5%.

Universe: `STOCK_UNIVERSE_MIDSMALL`, with four renamed tickers mapped to their current Yahoo symbols
(GMRINFRA -> GMRAIRPORT, KALPATPOWR -> KPIL, AEGISCHEM -> AEGISLOG, BIRLASOFT -> BSOFT). Names with no
Yahoo history are dropped. Prices: Yahoo daily, adjusted for splits and dividends.

## Periods
- Holdout: 2009-01-01 to 2018-12-31. Price files are truncated at 2018-12-31, so no later data exists for
  the backtest (including the cost model's liquidity estimate).
- Forward: 2026-06-02 to 2026-12-28 (after the evidence pack's end date of 2026-06-01).

## Comparison portfolios (built with the repo's own machinery)
- EW_overlay: equal weights over every eligible name (top_quantile = 1.0), same overlay, same costs.
- EW_plain: the same without the overlay.

## Co-primary hypotheses (holdout), Holm-corrected at 5%
- H1 (stock selection): Sharpe(strategy) > Sharpe(EW_overlay).
- H2 (strategy vs holding the universe, risk-adjusted): Sharpe(strategy) > Sharpe(EW_plain).

Test: one-sided Ledoit-Wolf difference-of-Sharpe test with Newey-West standard errors (20 lags) on daily
returns in excess of the risk-free rate. No search penalty in the holdout, because nothing was selected
on holdout data.

## Secondary (reported, not used for the main conclusion)
- The same tests on monthly returns; alpha regressions (HAC); raw mean excess returns.
- The repo's buy-and-hold equal-weight benchmark and the NIFTY 50 price index, for reference.
- White's Reality Check over the five single configurations, for comparison with the in-sample result.
- Variant "fixed overlay": the same strategy with the volatility estimate taken from the unscaled target
  portfolio (what a 12% target is meant to do). Compared with EW under the same fixed overlay.
- Diagnostics: momentum-only and low-volatility-only ensembles; gross-of-cost ensemble.
- Robustness: drop every name with a one-day move larger than 30% in the test window or its lookback.

## Forward period
Too short for a significance test. Report returns, Sharpe and excess with confidence intervals only.

## Reporting rule
Every result above is reported, whatever its sign.

## Addendum (29 Dec 2026, after the in-sample decomposition, before any holdout or forward run)
In-sample, the volatility overlay lowered the Sharpe ratio of both the strategy and equal weight. One
hypothesis is therefore added. It is post hoc, and the holdout is its first test:
- H3 (strategy without the overlay): Sharpe(ENS_plain) > Sharpe(EW_plain). Same test as H1 and H2,
  reported separately from the co-primary pair.

## Addendum 2 (29 Dec 2026, after a data-quality screen, before any holdout backtest)
The holdout price files contain clear Yahoo errors. WHIRLPOOL and ABBOTINDIA show the same price every
day from late 2007 to January 2010 (about 530 days each), then jump +570% and +188% in one day. A flat
price has zero volatility, so the low-volatility factor would rank these two names first and then book
the fake jumps as gains. Smaller frozen stretches exist in 13 other names, and ZENSARTECH has a two-day
bad print (-49%, then +96%).

Handling, fixed before running:
- "clean" (primary for the holdout): in every name, a run of 5 or more identical closes is treated as
  missing data, except the first day of the run. Applied identically in every period.
- "raw" (the original plan): reported, but not used for conclusions, because the errors above
  mechanically favour the strategy.
- "clean + exclude": the pre-registered robustness rule on top of "clean".
- NIFTYBEES: days where its return differs from NIFTY's by more than 5% get NIFTY's return.

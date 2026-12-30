# Out-of-sample validation, December 2026 (mid/small-cap strategy)

The June 2026 evidence pack (`data/results/EVIDENCE_midsmall.md`) was built and judged on one
period, January 2019 to June 2026. This note tests the same strategy, unchanged, on data it was
not designed on: ten earlier years (2009-2018) and the six months after the code was frozen
(July-December 2026). The test plan was written down before those runs
([`tools/validation/PREREGISTRATION.md`](../tools/validation/PREREGISTRATION.md)), and every
result is reported.

## Summary

- **No stock-selection edge over equal weight out of sample.** In the 2009-2018 holdout the
  strategy's Sharpe ratio was 1.35 against 1.37 for an equal-weight holding of the same stocks,
  and it returned 6.9 points a year less. None of the three pre-registered tests is significant
  (smallest one-sided p = 0.23). The design-sample advantage (p 0.05 to 0.15) did not carry over.
- **The lower risk is real.** In both long periods the strategy was less volatile than equal
  weight (14.6% against 18.0% a year in 2019-2026, 13.0% against 17.1% in 2009-2018) and had
  smaller drawdowns (-29.8% against -40.4%, and -20.0% against -34.1%). It beat the NIFTY 50
  total return in both long periods.
- **The 12% volatility overlay lowered returns in all three periods** (by 2.0, 2.2 and 2.5 points
  a year), did not reduce drawdowns, and borrowed to lever the book in a third or more of
  months. It is now off by default for the mid/small-cap strategy.
- **The live top-8 book shows the same picture:** no edge over equal weight in the holdout
  (z = -0.58), a strong but short July-December 2026 (+8.0% against -2.1% for equal weight).
- **Several June 2026 numbers used flattering conventions** (Section 5). On standard measures the
  June headline of 24.2% a year at a Sharpe of 1.21 is 23.7% at 1.10.

## 1. What was tested

**Frozen strategy.** The June 2026 evidence-pack strategy exactly as coded (commit `da9697b`;
the code used here gives bit-identical results): residual 12-1 momentum plus low volatility,
long-only, an equal blend of the top 10/15/20/25/30% cut-offs, equal weights capped at 10%, the
12% volatility overlay, monthly rebalance, mid-cap cost model, 6.5% risk-free rate. The universe
is `STOCK_UNIVERSE_MIDSMALL` with four renamed tickers mapped to their current Yahoo symbols
(GMRINFRA to GMRAIRPORT, KALPATPOWR to KPIL, AEGISCHEM to AEGISLOG, BIRLASOFT to BSOFT).

**Periods and data.** All prices are Yahoo Finance daily data downloaded in December 2026.

| Period | Dates | Trading days | Names with data |
|---|---|---|---|
| Design sample (re-run) | 2 Jan 2019 - 1 Jun 2026 | 1,829 | 116 |
| Holdout | 5 Jan 2009 - 31 Dec 2018 | 2,462 | 114 (84 by end-2008) |
| Forward | 1 Jul - 28 Dec 2026 | 123 | 116 |

Holdout price files were cut at 31 December 2018, so nothing in a holdout backtest, including the
cost model's liquidity estimate, could see later data. The strategy code was last changed on
30 June 2026, so the forward window starts on 1 July. The plan named 2 June as the start; that
window is reported too. The forward period is a backtest on new data, not live trading.

**Comparison portfolios**, built with the repo's own backtester and costs:

- *Equal weight*: every eligible stock (same data rules as the strategy) at equal weight,
  rebalanced monthly, net of costs. This is the fair benchmark: it holds the same stocks without
  the ranking. The June report's equal-weight line was bought once and held, which earned 1.3 to
  1.7 points a year less in 2019-2026.
- *Equal weight with the overlay*: the same, with the strategy's 12% overlay, so the difference
  from the strategy isolates stock selection.
- *NIFTY 50 total return*: the NIFTYBEES ETF's adjusted close. The June report used the price
  index, which leaves out about 1.1 points a year of dividends.

**Tests.** One-sided Ledoit-Wolf test of the difference of Sharpe ratios on daily excess returns,
with Newey-West errors (20 lags). H1 and H2 were co-primary with a Holm correction at 5%; H3 was
added after the design-sample analysis and before any holdout run. Checks: 63 lags, monthly
returns, a paired stationary bootstrap, CAPM alpha regressions, and White's Reality Check. The
test's standard error matches the textbook formula on simulated data, and it rejects 5.7% of the
time at a nominal 5% when the null is true.

**Data cleaning** (fixed before the holdout run and applied identically in every period): a run
of five or more identical closes is treated as missing, except its first day. Results on the raw
data, and with every name that had a one-day move above 30% removed, are reported as checks.

## 2. Results

CAGR and Sharpe use actual calendar time; Sharpe is the mean daily excess return over its
standard deviation, annualised. The forward column is the return over the six months.

| | 2019-2026 CAGR | Sharpe | Max DD | 2009-2018 CAGR | Sharpe | Max DD | Jul-Dec 2026 | Max DD |
|---|---|---|---|---|---|---|---|---|
| Strategy as of June 2026 (12% overlay) | 22.4% | 1.02 | -29.8% | 25.8% | 1.35 | -20.0% | +2.9% | -10.3% |
| Strategy without the overlay (new default) | 24.7% | 1.09 | -29.3% | 28.5% | 1.46 | -19.4% | +4.1% | -10.1% |
| Live top-8 book, 12% overlay | 21.6% | 0.95 | -24.7% | 24.3% | 1.20 | -18.7% | +8.0% | -8.9% |
| Live top-8 book, no overlay (new default) | 24.3% | 0.96 | -30.2% | 27.2% | 1.26 | -19.0% | +11.0% | -9.9% |
| Equal weight, monthly, net of costs | 20.9% | 0.79 | -40.4% | 32.7% | 1.37 | -34.1% | -2.1% | -10.7% |
| Equal weight with the 12% overlay | 17.4% | 0.71 | -36.2% | 26.0% | 1.21 | -29.5% | -3.2% | -11.7% |
| NIFTY 50 total return (NIFTYBEES) | 12.1% | 0.40 | -36.3% | 14.1% | 0.48 | -27.3% | +6.3% | -9.6% |

Volatility: strategy 14.6% (2019-2026) and 13.0% (2009-2018); equal weight 18.0% and 17.1%.
From 2 June 2026 (the plan's forward start): strategy +6.5%, without overlay +9.2%, equal
weight +2.7%, NIFTY 50 total return +8.8%.

**Pre-registered holdout tests (2009-2018).** Sharpe differences, strategy minus benchmark:

| Hypothesis | Difference | z | One-sided p | Raw data z | Excluding 8 names z |
|---|---|---|---|---|---|
| H1: strategy beats equal weight with the same overlay (selection) | +0.13 | 0.73 | 0.23 | 0.45 | 0.44 |
| H2: strategy beats equal weight | -0.03 | -0.13 | 0.55 | -0.38 | -0.43 |
| H3: strategy without the overlay beats equal weight | +0.09 | 0.49 | 0.31 | 0.34 | 0.16 |

Neither H1 nor H2 is rejected (Holm needs p <= 0.025 for the smaller one), and H3 is not
significant. The bootstrap gives the same z-scores to within 0.03. In the 2019-2026 design
sample the same tests gave +0.31 (p 0.06), +0.23 (p 0.15) and +0.30 (p 0.05).

**Search-adjusted test.** White's Reality Check (best of the five single cut-offs against equal
weight, monthly) gives p = 0.53 in 2019-2026 and 0.95 in 2009-2018; scaling equal weight to the
strategy's volatility first, p = 0.26 and 0.67. Hansen's SPA test agrees.

**Alpha.** Regressing the strategy on equal weight gives a positive alpha in every period:
+4.9% a year (t = 1.65) in 2019-2026, +2.4% (t = 0.90) in 2009-2018 and +8.0% (t = 1.09) in July-
December 2026. It is never significant. Alpha can be positive while the raw return is lower
because the strategy carries only 0.64-0.81 of equal weight's market exposure (its beta), and in
a strongly rising market that costs return.

**Against NIFTY.** The strategy's Sharpe exceeded the NIFTY 50 total return's by 0.63
(p = 0.01) in 2019-2026 and 0.87 (p = 0.002) in 2009-2018. Much of this is the universe rather
than the ranking (Section 7): equal weight of the same stocks also beat NIFTY, by 0.39 and 0.89.

**Design-sample robustness.** Removing the 4 names with a one-day move above 30% in 2019-2026
(three of them unadjusted demergers, Section 6) gives z = 1.78, 1.23 and 1.72 for H1-H3.

## 3. The volatility overlay

The overlay scales the book each month by 12% divided by the strategy's realised volatility over
the previous 63 days, between 0.3 and 1.5 times. It measures the volatility of its own, already
scaled, equity curve.

| Strategy minus the same strategy without overlay | 2019-2026 | 2009-2018 | Jul-Dec 2026 |
|---|---|---|---|
| Mean return difference, points a year | -2.0 (t -1.2) | -2.2 (t -1.7) | -2.5 (t -1.7) |
| Sharpe difference | -0.07 | -0.11 | -0.20 |
| Max drawdown, with vs without | -29.8% vs -29.3% | -20.0% vs -19.4% | -10.3% vs -10.1% |
| Months levered above 1x | 34% | 40% | 2 of 6 |

On equal weight the overlay also lowered the Sharpe ratio in all three periods (by 0.08, 0.16 and
0.21). It reacts after the move: it was at 1.5x at the end of December 2019, still at 1.0x at the
end of February 2020, and cut to about 0.33x from the end of March to the end of May 2020. The
strategy lost 20.4% in February-March 2020 with the overlay and 20.2% without it, then gained 6.7%
in April-June with it against 18.0% without it. A version that measures the unscaled book's
volatility did worse (Sharpe -0.07 against the original in the holdout).

No single period is significant on its own, but the sign is the same in all three, and dropping
the overlay also removes borrowing (assumed at 6.5% here; broker margin funding costs about 10-18%
a year). **Change made:** the overlay is off in the mid/small-cap profile
(`PROFILE_TARGET_VOL` in `cli/common.py`), which the evidence pack, the live tracker and the
capacity analysis use. Paper orders were already sent without the overlay; the tracker now books
the same unscaled weights. The large/mid-cap setting was not re-tested and is unchanged, as are
research commands that set their own target (`--cross-sectional --cs-target-vol`,
`--survivorship`). To reproduce the June 2026 evidence:
`python main.py --evidence-pack --evidence-universe midsmall --start-date 2019-01-01 --end-date 2026-06-01 --evidence-target-vol 0.12`.

## 4. The live top-8 book (exploratory)

The paper book holds the 8 best-scored names of the top-20% config at 12.5% each. The June report
gave it 25.1% a year at a Sharpe of 1.23; re-running it on the original June 2026 data reproduces
that (25.1% at 252 days a year, maximum drawdown -24.7%), or 24.5% and 1.12 on standard measures.

| Top-8 Sharpe minus equal weight's | 2019-2026 | 2009-2018 | Jul-Dec 2026 |
|---|---|---|---|
| With the overlay | +0.16 (z 0.51) | -0.17 (z -0.58) | +1.52 (z 1.78) |
| Without the overlay | +0.17 (z 0.54) | -0.11 (z -0.42) | +1.82 (z 1.98) |

Against the full ensemble the top-8 book was slightly worse in the design sample and the holdout
(z -0.32 and -0.87) and better in July-December 2026 (z 1.51). Six months is far too short to
separate skill from luck, and this comparison was not in the plan, so the forward result is
encouraging but not evidence.

## 5. How the June 2026 numbers should be read

On the original June 2026 data, with the June code:

| Item | June 2026 report | Standard or fairer | Effect on the same data |
|---|---|---|---|
| CAGR | 252 trading days a year | actual time (about 247 trading days a year in this data) | ensemble 24.2% becomes 23.7% |
| Sharpe | (CAGR - 6.5%) / volatility | mean excess return / its standard deviation | 1.21 becomes 1.10 |
| NIFTY 50 benchmark | price index | total return (NIFTYBEES) | 11.0% becomes 12.1% a year |
| Equal-weight benchmark | bought once and held | rebalanced monthly, net of costs | 19.5% becomes 20.9% a year; Sharpe 0.71 becomes 0.79 |
| Reality Check p = 0.353 | one random seed | 20 seeds | 0.35 to 0.43; not significant either way |
| Cost-model liquidity | median traded value over the whole file | as of each date | early costs are understated; total cost drag is only about 1.1 points a year |

The NIFTY and equal-weight rows compare both versions on actual time (the report's 252-day
figures are 11.3% and 20.0%). The Deflated Sharpe Ratio of 99.6% tests whether the Sharpe ratio
is above zero after the search; it does not test the strategy against NIFTY or equal weight.

## 6. Data issues found

- **Stale prices.** WHIRLPOOL and ABBOTINDIA repeat the same price in long stretches from 2005 to
  6 January 2010 and jump +570% and +188% on 7 January 2010. A flat price has zero volatility, so
  the low-volatility factor would rank them first and then book the jumps as gains. The cleaning
  rule removed 622 such days from 15 names in 2009-2018 and 34 days from 3 names (SJVN, DALBHARAT,
  TRIDENT) in 2019-2020.
- **Unadjusted demergers** appear as one-day drops: RAYMOND (10 Jul 2024, -36.6%; 13 May 2025,
  -64.8%), SKFINDIA (14 Oct 2025, -54.8%), SANOFI (12 Jun 2024, -35.3%), BAJAJHLDNG (13 Mar 2008),
  MASTEK (11 Jun 2015), plus a two-day bad print in ZENSARTECH (Feb 2009). These are not corrected;
  the exclusion checks remove names with such moves (8 in the holdout, 4 in 2019-2026).
- **Missing names.** JBCHEPHARM, GUJGASLTD and GSPL had no Yahoo history in the December download
  (they were present in June); PEL now trades only as PIRAMALFIN, from 7 November 2025. METROPOLIS
  and POLYCAB listed in 2019, after the holdout.
- **NIFTYBEES.** Two prices on 19-20 December 2019 are recorded at a tenth of their value (fixed in
  the file used here), and four holdout days are similar; days where the ETF's return differs
  from the index's by more than 5% take the index's return. The ETF's daily volatility is also
  below the index's in every year except 2010, usually by 3-8% (daily correlation 0.95-0.97,
  weekly 0.99, no timing offset), for a reason not found. This makes NIFTY look slightly safer,
  so the strategy-versus-NIFTY comparison is, if anything, conservative.

## 7. Limits of this validation

- **Survivorship and hindsight.** The universe is today's liquid names. Held at equal weight they
  returned 32.7% a year in 2009-2018, against 13.5% for the NIFTY Midcap 50 (a price index, so
  about a point a year of dividends is missing) and 19.7% for the NIFTY Next 50 ETF; in 2019-2026,
  20.9% against 18.7% for the NIFTY Midcap 50. Absolute returns, and the margin over NIFTY, are
  therefore overstated, most of all in the holdout. The comparison with equal weight of the same
  names is less affected, but not immune.
- **Power.** The standard error of the Sharpe difference against equal weight is 0.18-0.22 over
  7-10 years. The holdout makes a large edge unlikely (the one-sided 95% upper bound on the
  advantage over equal weight is 0.31), but a true advantage of 0.2 would need roughly 20-30
  years of data to have even a 50% chance of showing up as significant, so "not significant"
  here is not proof of zero edge.
- **Not modelled.** Tax: monthly rebalancing makes most gains short-term (20% for listed equity
  held under 12 months, against 12.5% above Rs 1.25 lakh a year for longer holdings). Leverage
  cost: the overlay borrowed at the 6.5% risk-free rate. Point-in-time liquidity in the cost model.
- **Scope.** Only the mid/small-cap strategy was tested; the large/mid-cap result is unchanged and
  unvalidated out of sample. Holdout coverage is thinner early on (84 names by the end of 2008).

## 8. Reproduce

See [`tools/validation/README.md`](../tools/validation/README.md). Summary statistics from these
runs are in `data/results/validation_2026_12/`.

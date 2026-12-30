# Quantitative Trading System - Project Overview & Talking Points

A systematic equity strategy for the Indian market, built on free data, with an
emphasis on **leakage-free evaluation** and **honest reporting** rather than
headline returns.

---

## 1. Architecture (data -> decision -> execution)

```
                          ┌─────────────────────────────────────────────┐
   FREE DATA SOURCES      │                 PIPELINE                      │
   ─────────────────      │                                               │
   yfinance (OHLCV) ─────->│  data_collection.py   -> data/stocks/*.csv     │
   ^NSEI (index)    ─────->│                         data/macro/*.csv      │
   Google News RSS  ─────->│  news_sentiment.py    -> data/sentiment/*.csv  │ (point-in-time, append-only)
                          │                                               │
                          │  FEATURES & FACTORS                           │
                          │  feature_engineering.py, factors.py           │
                          │  cross_sectional.py  (momentum / low-vol /    │
                          │     residual momentum / sector-neutral)       │
                          │                                               │
                          │  EVALUATION (the core contribution)           │
                          │  walk_forward.py     (embargoed OOS)          │
                          │  backtesting.py      (next-open fills, costs) │
                          │  execution_costs.py  (impact + Indian taxes)  │
                          │  benchmark.py        (Deflated Sharpe, PBO)   │
                          │  survivorship.py     (bias bounding)          │
                          │  tearsheet.py        (charts + stability)     │
                          │                                               │
                          │  FORWARD VALIDATION & EXECUTION               │
                          │  live_tracker.py     (timestamped signal log) │
                          │  execution_engine.py (orders + safety gates)  │
                          │  broker_adapter.py   (paper / Zerodha / Dhan) │
                          │  treasury.py         (capital ledger / P&L)   │
                          └─────────────────────────────────────────────┘
                                 main.py = CLI orchestrator
```

**One-line data flow:** collect prices -> rank stocks cross-sectionally each
month -> build the portfolio (12% volatility target for large caps; off for mid/small caps
since the December 2026 validation) -> backtest with realistic costs and
no look-ahead -> validate with DSR/PBO -> log forward signals -> execute (paper)
-> account for profit.

---

## 2. Headline results (net of costs; 2019-01 -> 2026-06)

| Strategy | CAGR | Sharpe | Max DD | Deflated Sharpe | PBO |
|---|---|---|---|---|---|
| **Large/mid-cap** (residual mom + low-vol, sector-neutral) | 14.6% | 0.54 | -31% | 81% | 16% |
| **Mid/small-cap** (residual momentum) | 24.8% | 1.25 | -30% | 99% | (see note) |
| _Benchmark: Buy & Hold NIFTY 50_ | 11.3% | 0.27 | -38% | - | - |
| _Benchmark: Equal-weight universe_ | 20.0% | 0.72 | -37% | - | - |

> Note: the midcap **evidence pack now leads with the top-quantile _ensemble_**
> (Sharpe ~1.21) rather than the single best quantile (1.25), because the
> single-quantile choice carries ~82% PBO. The ensemble is steadier in the most
> recent sub-period; the single-config is retained in the evidence for
> comparison. See section 5b and `data/results/EVIDENCE_midsmall.md`.

> **Validation (December 2026).** The mid/small-cap strategy was re-tested, unchanged, on
> 2009-2018 and on July-December 2026 under a test plan written before the runs. It showed
> **no edge over an equal-weight holding of the same stocks** (holdout Sharpe 1.35 vs 1.37; no
> pre-registered test significant), confirmed the lower volatility and drawdown (holdout max
> drawdown -20% vs -34%), and the 12% volatility target lowered returns in all three periods,
> so the mid/small-cap default now runs without it. The table above uses the June 2026
> conventions (252-day annualisation, Sharpe = (CAGR - rf) / vol, NIFTY price index,
> buy-and-hold equal weight); on standard measures the midcap ensemble is 23.7% at a Sharpe of
> 1.10. Full write-up: [`VALIDATION_2026_12.md`](VALIDATION_2026_12.md).

**Honest interpretation:**
- Large caps: beats NIFTY *risk-adjusted* but **does not beat equal-weight** ->
  this is **risk-managed beta**, not stock-selection skill. A market-neutral
  long/short of the same factors shows ~zero alpha.
- Mid/small caps: beat equal-weight on a risk-adjusted basis in-sample, but **not in the
  2009-2018 holdout**, so the reliable benefit is lower risk, not outperformance. The
  sector-attribution test (section 5) agrees: the in-sample result is **mostly sector/size
  allocation plus risk control, not within-sector stock selection**: sector-neutralizing
  the scores drops the long-only Sharpe from 1.25 to ~0.74 - essentially the
  equal-weight benchmark (0.72). A within-sector selection alpha survives
  (sector-neutral long/short Sharpe ~0.30) but is **marginal and
  regime-dependent** (negative in one of three sub-periods). Returns are also
  inflated by survivorship (see section 5).

---

## 3. Cheat-sheet - definitions you must be able to explain

- **Cross-sectional strategy:** rank all stocks against each other each month;
  hold the top quantile. (Easier and more stable than predicting one stock's
  absolute return.)
- **Momentum (12-1):** trailing 12-month return, skipping the most recent month.
- **Residual (idiosyncratic) momentum:** momentum of the part of returns *not*
  explained by the market (regress returns on the index, keep the residual).
  Strips out market beta so the signal is closer to genuine selection.
- **Low-volatility factor:** prefer stocks with lower trailing volatility
  (a documented anomaly: low-vol stocks earn better risk-adjusted returns).
- **Sector-neutral:** subtract each sector's mean score before ranking, so the
  book doesn't just bet on whichever sector ran.
- **Vol targeting:** scale exposure so the portfolio's volatility ~ a target
  (12%), de-risking when markets get turbulent. Off by default for mid/small caps since the
  December 2026 validation: it reacted after volatility rose and lowered returns out of sample.
- **Walk-forward + embargo:** retrain/rank on the past, test on the future;
  leave a gap (embargo >= the label horizon) so labels don't leak across the seam.
- **Sharpe ratio:** (return - risk-free) / volatility. We use the 6.5% Indian
  10-yr yield as risk-free, so a strategy that merely matches it scores ~0.
- **Deflated Sharpe Ratio (DSR):** probability the *true* Sharpe is > 0 after
  adjusting for non-normal returns **and** the number of strategy variants tried
  (a high Sharpe found after many trials is worth less). Higher = better.
- **Probability of Backtest Overfitting (PBO):** via combinatorially symmetric
  cross-validation - how often the configuration that looks best in-sample lands
  below the median out-of-sample. Lower = better (<50%, ideally <20%).
- **Survivorship bias:** using today's surviving stocks over history excludes
  ones that crashed/delisted, inflating returns.

---

## 4. The three look-ahead bugs I found and fixed

1. **Walk-forward embargo mismatch:** labels span 20 *trading rows* forward, but
   the embargo was applied in *calendar days* (~14 trading days) - so the last
   training labels leaked into the test window. Fixed by measuring the embargo
   in trading rows and forcing `embargo >= horizon`.
2. **Same-bar fill:** signals are computed from a bar's *close*, but the backtest
   was also *trading* at that same close - impossible in reality. Fixed by
   filling at the **next bar's open**.
3. **Cost realism:** the default path used a flat 1 bp slippage; wired in a
   square-root market-impact model + full Indian regulatory costs (STT, stamp
   duty, exchange, SEBI, GST).

Each fix *lowered* the reported performance - which is the point: the earlier
numbers were partly fictional.

---

## 5. Limitations (state these before the professor does)

- **The midcap edge is mostly allocation, not selection.** A sector-attribution
  test (`data/results/SECTOR_ATTRIBUTION.md`) shows sector-neutralizing the
  scores collapses the long-only Sharpe from 1.25 to ~0.74 (~ equal-weight 0.72).
  The reliable edge is sector/size tilt + risk control (momentum/low-vol); pure
  within-sector stock-selection skill is weak (sector-neutral long/short Sharpe
  ~0.30, negative in one of three sub-periods). Sector-neutralization is *not*
  the default because the tilt is beneficial here, but the attribution is
  disclosed so the edge is not overstated as selection alpha.
- **Survivorship:** midcap absolute returns are inflated. Stress test shows the
  edge over NIFTY survives a 6%/yr haircut, but the edge over equal-weight only
  survives ~3%/yr (empirical small-cap bias is 1-4%/yr). The in-sample relative result
  survives the phantom-delisting test, but the edge over equal weight did not hold in the
  2009-2018 holdout, and today's names held at equal weight returned 32.7%/yr there against
  13.5% for the NIFTY Midcap 50. Absolute magnitude needs paid point-in-time data to confirm.
- **Live track record is short:** the forward paper log covers 19-23 June 2026 only. The
  December 2026 forward test (July-December 2026) is a backtest on new data, not live trading.
- **Capacity:** midcap liquidity limits deployable size.
- **Free data:** no point-in-time fundamentals, no historical news archive - so
  quality/value factors and news-sentiment alpha can't be *backtested* honestly
  (the sentiment pipeline runs live and accrues forward instead).

---

## Intraday research track (EXPERIMENTAL - not validated, not live)

A separate, opt-in research scaffold for intraday / day-trading ideas, kept
fully isolated from the validated positional strategy and from live trading:

- `src/intraday_data.py` - intraday OHLCV via yfinance with honest free-data
  limits (1m ~ 7 days; 5m/15m ~ 60 days; 60m ~ 730 days) and a local cache.
- `src/intraday_signals.py` - a baseline opening-range-breakout signal
  (leakage-free; intraday square-off).
- `src/intraday_backtest.py` - a leakage-free, trade-based backtester that fills
  at the next bar's open, exits at the close, and charges the full intraday cost
  (spread + Segment.INTRADAY regulatory + brokerage), reporting NET vs GROSS.
- `tools/intraday_research.py` - the research harness.

Honest first result (ORB, 15m bars, 10 liquid large caps, ~57 trading days): a
small GROSS edge (+8 bps/trade, 53.6% win rate, gross Sharpe 0.84) is **entirely
consumed by the ~22 bps round-trip cost** - NET Sharpe -4.08, about -14 bps per
trade. The naive intraday baseline loses money after costs. That is the expected
starting point: any intraday edge must clear a high cost hurdle, and nothing here
is close. Nothing on this track is wired to live trading, and nothing will be
until it survives a longer, paid-data, walk-forward study with DSR/PBO controls.

Two evidence-backed refinements were tested next (research, not live): a
relative-volume "stocks in play" filter (Zarattini, Barbon and Aziz, 2024) and
an intraday time-series momentum signal (Gao et al., 2018). The RVOL filter
behaved as the literature predicts - it lifted the per-trade GROSS edge
(+8 -> +12.8 bps), raised the net win rate (42% -> 51%) and cut trades sixfold -
but on free 15m data over ~57 days it still did not clear the ~22 bps round-trip
cost (net Sharpe -3.78). Intraday momentum showed no per-stock edge here. The
honest conclusion stands: the cost hurdle is the binding constraint, and no
intraday edge has been demonstrated net of costs.

Going further (research, not live): ATR-based stop/target exits, a lower-cost
index proxy (NIFTYBEES with futures-segment charges, ~13 bps vs ~22 bps
round-trip), and a walk-forward + DSR/PBO harness (`tools/intraday_walkforward.py`)
were added. None changed the verdict on free 15m data - the best in-sample
config had a near-zero Deflated Sharpe (~0%), and the walk-forward out-of-sample
net Sharpe was negative (about -5 to -7) for both the equity basket and the
index proxy. Lower futures costs narrowed the gap, but the gross edge
(0-5 bps/trade) never cleared even the reduced cost. The rigorous conclusion:
no intraday edge is demonstrable net of costs on the available free data, and a
genuine verdict needs a longer, paid-data, survivorship-clean intraday series.

The most-promoted retail setups were then tested directly: a VWAP mean-reversion
and a 9/20 EMA crossover, via a continuous-position backtester that handles
intraday flips and charges a cost on every position change. Both lose net of
costs on the free 15m sample - VWAP reversion has no edge even gross (net Sharpe
~-10), and the EMA crossover has a small GROSS trend bias (Sharpe ~0.5) that is
annihilated by ~1,000 position changes x ~22 bps (net Sharpe ~-5.3, CAGR ~-33%).
Together with ORB and intraday momentum, four of the most popular intraday
strategies have now been tested honestly, and all are net-negative. The pattern
is consistent: the more a signal trades, the more the cost wall dominates.

A final R&D probe tested the most defensible accessible candidate: market-neutral
intraday statistical arbitrage (pairs), in src/intraday_pairs.py. The most
correlated same-sector pairs (for example TCS/INFY) were traded on a spread
z-score mean-reversion rule with a two-leg cost. This was the only intraday
approach to show a strong GROSS edge (Sharpe about 2.1 at a 2-sigma entry), but
two findings sink it. First, the gross edge is threshold-fragile: moving the
entry from 2 to 3 sigma flips the gross Sharpe to about -3, the signature of
fitting a 57-day sample rather than a real effect. Second, the two-leg cost
(both legs trade on every spread change) drives the net Sharpe deeply negative
(about -15). The honest reading is that relative-value mean-reversion is where
intraday alpha actually lives, but capturing it needs near-zero institutional /
co-located costs and far more data than a free 15-minute feed provides - it is
not a retail edge.

---

## 5b. Portfolio construction & robustness (Track B)

A reproducible A/B harness (`tools/ab_experiment.py`) tested three config-driven,
leakage-free ideas against the equal-weight baseline on the same cached data
(midsmall / extended, 2019-01 -> 2026-06). Honest results:

- **Intra-book weighting (inverse-vol, score-proportional)** does *not* improve
  risk-adjusted return. Inverse-vol roughly matched the baseline (Sharpe 1.17 vs
  1.25 midsmall; 0.52 vs 0.54 extended); score-weighting hurt large caps badly
  (0.16). Reason: low-volatility is already a factor in the score *and* the book
  is vol-targeted, so equal-weight is already a strong, diversified default.
  **Equal-weight stays the default**; the schemes are exposed as
  `CrossSectionalConfig.weighting` for research/capacity use.
- **No-trade band** (`CrossSectionalConfig.no_trade_band`) is a turnover/capacity
  tool, not alpha. A 0.02 band cut costs ~17% and turnover 0.52->0.45 but moved
  Sharpe only marginally (slightly down on midsmall, slightly up on extended -
  within noise); a ~0.005 band is essentially free. **Default 0.0**; exposed for
  larger AUM where capacity bites.
- **Factor-config ensemble** (`--cs-ensemble`, `run_cross_sectional_ensemble`) is
  the real robustness win for **midcaps**. Blending the top-quantile grid
  (0.10..0.30) instead of picking one yields Sharpe **1.21** (vs 1.25 for the
  in-sample-best single quantile) with slightly lower turnover - while removing a
  quantile choice whose **PBO is 82%** (the in-sample-best quantile very likely
  disappoints out-of-sample). Ensemble DSR vs the expected best-of-grid is 99.6%.
  For large caps the quantile PBO is already low (~15%), so ensembling just
  dilutes (blends in a weak q=0.10) and is not recommended there.

Takeaway: the documented headline (single-config, equal-weight) is **unchanged**;
the net-new, defensible improvement is the **ensemble for the midcap book**,
which trades ~0.04 of peak Sharpe to eliminate an 82%-overfit hyperparameter
choice. Reproduce: `python tools/ab_experiment.py --universe midsmall` or
`python main.py --cross-sectional --cs-universe midsmall --cs-residual-momentum --cs-ensemble`.

---

## 5c. Validated LLM news overlay (optional, forward-only)

Borrowing the worth-keeping ideas from LLM-agent traders (without their
un-backtestable discretionary core), the news/sentiment overlay can optionally
use an LLM - but only behind a deterministic cross-check:

- **Multi-provider routing** (`src/ai_provider.py`): Google AI (Gemini) ->
  OpenRouter -> LM Studio over REST (no new dependencies), each key-gated, with
  retry and fallback. With no key set it reports unavailable and the pipeline
  uses the lexicon.
- **Claim validation** (`src/claim_validator.py`): the LLM's sentiment number is
  cross-checked against the deterministic lexicon score on the same headlines.
  If the LLM contradicts the lexicon's sign, trust drops and the score is pulled
  back toward the deterministic value - the model is never blindly trusted.
- **Forward-only by construction**: the score is written into the existing
  append-only point-in-time sentiment store, so it can only feed the *live*
  cross-sectional tilt (`--cs-use-sentiment`), never the historical backtest. A
  historical sentiment backtest still needs a paid news archive.

Enable on live capture (default stays `lexicon`, deterministic and offline):
```bash
python main.py --live-update --live-universe midsmall --live-capture-sentiment --sentiment-backend llm
```

---

## 5d. Validation & research toolkit (Tier 1-3)

In-house diagnostics (numpy/scipy/sklearn only - no new heavy dependencies),
each leakage-free and tested. Several return honest negative or uncertain
results, which is the point:

- **Statistical robustness** (`src/robustness.py`): stationary-bootstrap 95% CIs
  for Sharpe/CAGR + White's Reality Check over the searched config grid, printed
  in every benchmark/evidence report. Midsmall ensemble: Sharpe 1.21 with a wide
  CI [0.23, 2.42] and a Reality-Check p ~ 0.35 vs equal-weight - the edge over
  equal-weight is not significant once the config search is accounted for
  (consistent with section 2).
- **Capacity** (`src/capacity.py`, `--capacity`): AUM sweep through the
  square-root impact model. The midcap book keeps >= 80% of its base Sharpe
  (1.25 -> 1.08) up to about Rs 1B; full table in `CAPACITY_<universe>.md`.
- **Factor IC** (`src/factor_ic.py`, `--factor-ic`): leakage-free Spearman IC vs
  forward returns. Residual momentum is genuine (IC +0.044, t 2.15, +1.1%/mo
  top-minus-bottom); low-vol has ~zero forward-return IC (+0.002, t 0.11) -
  confirming its role is risk reduction, not return ranking.
- **HRP weighting** (`CrossSectionalConfig.weighting='hrp'`): Hierarchical Risk
  Parity on the longs' trailing covariance (causal). A/B verdict: Sharpe 1.06 <
  equal-weight 1.25 - like inverse-vol/score, construction tweaks do not beat
  equal-weight here.
- **Point-in-time universe** (`src/pit_universe.py`): resolves index members
  as-of each rebalance (leakage-free) so the book can be restricted to true
  historical constituents, reducing survivorship. Mechanism built and tested;
  the correction is only as good as the membership data, and free sources lack
  delisting-inclusive history (see section 5).
- **Meta-labeling** (`src/meta_labeling.py`): an optional walk-forward, embargoed
  secondary classifier that sizes/filters the primary longs by P(profitable),
  using either fixed-horizon or **triple-barrier** labels (`src/triple_barrier.py`:
  volatility-scaled profit-take / stop-loss / time barriers, path-dependent and
  leakage-free). A sizing overlay - it never changes which names the factor selects.

---

## 5e. Out-of-sample validation (December 2026)

The frozen June 2026 mid/small-cap strategy was run on 2009-2018 (price files cut at
2018-12-31) and on July-December 2026 (after the last code change), against equal weight of
the same eligible stocks rebalanced monthly net of costs, and the NIFTY 50 total return.

| | 2019-2026 Sharpe | 2009-2018 Sharpe | 2009-2018 max DD | Jul-Dec 2026 return |
|---|---|---|---|---|
| Strategy, 12% target (June 2026) | 1.02 | 1.35 | -20.0% | +2.9% |
| Strategy, no target (new default) | 1.09 | 1.46 | -19.4% | +4.1% |
| Equal weight, monthly | 0.79 | 1.37 | -34.1% | -2.1% |
| NIFTY 50 total return | 0.40 | 0.48 | -27.3% | +6.3% |

Pre-registered holdout tests (Ledoit-Wolf, one-sided): selection vs equal weight with the same
target z = 0.73; vs equal weight z = -0.13; without the target vs equal weight z = 0.49. None
significant; the same on raw data and with jump-affected names removed. Scripts:
`tools/validation/`; write-up: [`VALIDATION_2026_12.md`](VALIDATION_2026_12.md).

---

## 6. Reproduce everything (one command each)

```bash
# Honest evaluation + tearsheet + caveats (no volatility overlay for midsmall since Dec 2026)
python main.py --evidence-pack --evidence-universe midsmall --start-date 2019-01-01 --end-date 2026-06-01

# The June 2026 evidence exactly as committed (12% volatility overlay)
python main.py --evidence-pack --evidence-universe midsmall --start-date 2019-01-01 --end-date 2026-06-01 --evidence-target-vol 0.12

# Out-of-sample validation (December 2026): see tools/validation/README.md

# Survivorship-bias bound (haircut sweep + phantom delistings)
python main.py --survivorship --start-date 2019-01-01 --end-date 2026-06-01

# Forward out-of-sample signal logging (run daily)
python main.py --live-update --live-universe midsmall

# Paper trading workflow
python main.py --deposit 500000 --live-trade --trade-universe midsmall   # dry-run plan
python main.py --live-trade --trade-universe midsmall --execute          # paper fills
python main.py --profit-report --trade-universe midsmall

# Test suite
python -m pytest tests/ -q
```

Artifacts land in `data/results/` (EVIDENCE_*.md, tearsheet_*.png, SURVIVORSHIP.md)
and `data/live/<universe>/` (signals_log.csv, LIVE_TRACK_RECORD.md, ledger.json).

---

## 7. Likely questions -> short answers

- **Is it overfit?** Walk-forward + embargo, DSR (accounts for trials), PBO
  (combinatorial CV), sub-period stability, and a forward log. The large-cap PBO
  is 16%; for midcaps the quantile choice is unstable (PBO high). The long-only
  outperformance is real in-sample but, per the sector-attribution test, comes mostly from
  sector/size allocation rather than within-sector selection, and a pre-registered
  2009-2018 holdout found no edge over equal weight. The Sharpe being above zero is robust;
  the edge over equal weight is not.
- **How do you prevent look-ahead?** Three fixes in section 4, plus factor scores use
  only data up to each rebalance date.
- **Why does it beat the market?** Risk-managed beta (large caps) + a
  sector/size allocation tilt with strong risk control (midcaps). Out of sample, most of the
  midcap margin over NIFTY comes from the universe itself: equal weight of the same stocks
  beats NIFTY too. Within-sector stock-selection alpha is weak; the edge is disciplined
  factor allocation, bounded by survivorship.
- **Can it auto-transfer profit to a bank?** No - SEBI/AML rules give brokers no
  withdrawal API; the system computes withdrawable profit and prints the manual
  steps.
- **Is it deployable?** The execution engine is validated on paper with safety
  gates (dry-run default, kill-switch, order caps); real money is intentionally
  gated until the forward record validates the strategy. Since the holdout showed no edge
  over equal weight, the case for real money would rest on lower risk, not outperformance.

---

## 8. Future work
Point-in-time / delisting-inclusive data (removes survivorship), for example a point-in-time
universe built from NSE's historical index lists with `src/pit_universe.py`; extending the
**validated, forward-only LLM overlay** (section 5c - now built for news
sentiment) to filings/transcripts feature extraction; meta-labeling to size
signals; and restarting the live forward record.
```

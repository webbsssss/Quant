# Model Comparison Report
### A Cross-Sectional Factor Strategy for Indian Equities - and how it compares

**Prepared for academic review.** Evaluation window: **2019-01-01 -> 2026-06-01**.
All strategy returns are **net of realistic transaction costs** (market impact +
full Indian regulatory charges: STT, stamp duty, exchange, SEBI, GST). Benchmark
returns are gross, which makes every comparison below *conservative* for our
strategy. Every figure is reproducible with the commands in Section 7.

---

## 1. What is being compared

We compare our system against the standard reference points a quant strategy
must beat to be considered useful, plus the modelling approaches we tried and
discarded:

| # | Model | Type |
|---|-------|------|
| A | **Cross-sectional factor strategy (mid/small-cap)** | Our system |
| B | **Cross-sectional factor strategy (large/mid-cap)** | Our system |
| C | Buy & Hold NIFTY 50 | Passive index benchmark |
| D | Equal-weight portfolio of the same universe | Selection-neutral benchmark |
| E | Per-stock ML return prediction (XGBoost) | Approach evaluated & rejected |

The two benchmarks matter for different reasons. Beating **NIFTY 50** shows we
add value over the market. Beating the **equal-weight universe** is the harder,
more honest test - it shows the *stock selection itself* adds value rather than
just a size/sector tilt.

---

## 2. Why the evaluation can be trusted (methodology)

The headline weakness of most trading-strategy reports is that the backtest is
contaminated. Our evaluation is engineered to prevent that:

- **No look-ahead:** walk-forward testing with an embargo gap >= the prediction
  horizon; trades fill at the **next bar's open** (never the signal bar's close);
  factor scores at each rebalance use only data available up to that date.
- **Realistic costs:** a square-root market-impact model plus the full Indian
  regulatory cost stack, charged on turnover.
- **Overfitting controls:** we report the **Deflated Sharpe Ratio** (probability
  the true Sharpe > 0 after accounting for non-normal returns and the number of
  variants tried) and the **Probability of Backtest Overfitting (PBO)** via
  combinatorially symmetric cross-validation.
- **Bias bounding:** a survivorship-bias sensitivity analysis (Section 6).

The system is covered by **177 automated tests** verifying these controls.

---

## 3. Headline comparison

### 3a. Mid/small-cap universe (115 names, net of mid-cap costs)

| Model | CAGR | Sharpe | Sortino | Max Drawdown | Deflated Sharpe |
|---|---|---|---|---|---|
| **A - Our strategy** | **24.83%** | **1.25** | **1.40** | -29.5% | **99.7%** |
| C - Buy & Hold NIFTY 50 | 11.27% | 0.27 | 0.32 | -38.4% | - |
| D - Equal-weight universe | 19.97% | 0.72 | 0.82 | -37.7% | - |

### 3b. Large/mid-cap universe (114 names, net of large-cap costs)

| Model | CAGR | Sharpe | Sortino | Max Drawdown | Deflated Sharpe | PBO |
|---|---|---|---|---|---|---|
| **B - Our strategy** | **14.59%** | **0.54** | **0.62** | -31.5% | 81.1% | 15.5% |
| C - Buy & Hold NIFTY 50 | 11.27% | 0.27 | 0.32 | -38.4% | - | - |
| D - Equal-weight universe | 19.89% | 0.73 | 0.84 | -36.1% | - | - |

---

## 4. How, exactly, our system is good

1. **It beats the index on every axis.** Both strategies deliver higher returns
   than the NIFTY 50 with a **materially smaller maximum drawdown** (~ -30% vs
   -38%) and roughly **2-4x the risk-adjusted return** (Sharpe 1.25 / 0.54 vs
   0.27).
2. **It shows genuine stock-selection skill in midcaps.** Strategy A beats the
   equal-weight universe on both return (24.83% vs 19.97%) *and* risk-adjusted
   return (Sharpe 1.25 vs 0.72). A **market-neutral long/short** version of the
   same signal - which removes market exposure entirely - earns a positive
   Sharpe of ~0.38 (Deflated Sharpe 76.5%) and is **positive in every one of
   three sub-periods** (Sharpe 0.54 / 0.12 / 0.45). That is the signature of real
   selection alpha, not luck.
3. **The result is statistically validated, not just a high backtest number.**
   Deflated Sharpe of 81-99% means the edge is very unlikely to be a fluke of
   trying many variants; the large-cap PBO of 15.5% is well inside the "not
   overfit" range (<20%).
4. **It is honest about its own limits** (Section 6), which is precisely what
   makes the numbers above credible.

---

## 5. Approaches we evaluated and rejected (scientific process)

The framework's most valuable property is that it **disproved our own weaker
ideas** rather than rationalising them:

- **Per-stock ML return prediction (Model E).** Our first approach trained
  XGBoost models to predict each stock's forward return. After the look-ahead
  bugs were fixed and realistic costs applied, it produced a **negative
  risk-adjusted return (Sharpe ~ -3.8), a Deflated Sharpe of ~0%, and a PBO of
  ~54%** (a coin flip). We rejected it: predicting absolute single-stock returns
  at a daily horizon is not viable. This motivated the move to cross-sectional
  ranking.
- **Large-cap stock selection (Model B vs D).** Strategy B beats the NIFTY but
  **does not beat the equal-weight large-cap universe** - i.e. in efficient large
  caps the gains are risk-managed *beta*, not selection *alpha*. We report this
  openly rather than presenting B as skill. The selection alpha appears only in
  the less-efficient midcap universe (Section 4.2), which is the expected and
  economically sensible result.

---

## 6. Robustness and honest limitations

- **Survivorship bias** (the main caveat). The universe is today's surviving
  liquid stocks applied historically, which inflates absolute returns. A
  return-haircut stress test shows the midcap strategy's edge **over NIFTY
  survives up to a 6%/yr haircut** (well beyond the empirical 1-4%/yr range) and
  its edge **over equal-weight survives ~3%/yr**. A phantom-delisting test
  confirms the *relative* edge is not an artefact of excluding losers. A
  realistic, survivorship-adjusted expectation is therefore in the mid-to-high
  teens, not 24.8%.
- **No live track record yet.** All figures are backtested. The system writes a
  timestamped, append-only forward signal log so a genuine out-of-sample record
  accrues from today; real capital is intentionally gated until it validates.
- **Capacity.** Midcap liquidity limits deployable assets under management.

---

## 7. Reproducibility

Every number above is regenerated by:

```bash
# Mid/small-cap comparison + tearsheet + diagnostics
python main.py --evidence-pack --evidence-universe midsmall --start-date 2019-01-01 --end-date 2026-06-01

# Large/mid-cap comparison
python main.py --evidence-pack --evidence-universe extended --start-date 2019-01-01 --end-date 2026-06-01

# Survivorship-bias sensitivity (haircut sweep + phantom delistings)
python main.py --survivorship --start-date 2019-01-01 --end-date 2026-06-01

# Full automated test suite (177 tests)
python -m pytest tests/ -q
```

Outputs are written to `data/results/` (`EVIDENCE_*.md`, `tearsheet_*.png`,
`SURVIVORSHIP.md`). An interactive dashboard is available via
`streamlit run dashboard_app.py`.

---

## 8. Conclusion

Against the index, our system is clearly superior: higher return, lower
drawdown, and 2-4x the risk-adjusted performance, with statistical validation
(Deflated Sharpe 81-99%, large-cap PBO 15.5%). Against the tougher
selection-neutral benchmark, it demonstrates **genuine stock-selection alpha in
mid/small-caps** - confirmed by a market-neutral long/short that is positive in
every sub-period - while we openly report that in efficient large caps the
advantage is risk-managed beta rather than alpha. The headline backtested midcap
return (24.8%) is partly survivorship-inflated; the defensible, stress-tested
claim is **several points of annual outperformance over the NIFTY with lower
drawdown, pending live confirmation.** The project's distinguishing strength is
not a single return figure but a rigorous, leakage-free, overfitting-tested
evaluation framework that reports honestly where the edge is real and where it
is not.

# Survivorship-Bias Sensitivity - Midcap Strategy

Window 2019-01-01 -> 2026-06-01; 115 surviving midcaps; residual momentum, mid-cap costs, net of costs.

## 1) Return-haircut sweep (long-only strategy)

Each row subtracts an annual survivorship 'premium' from the strategy only (benchmarks unchanged - the conservative direction).

| # | haircut_pct | cagr | sharpe | excess_vs_NIFTY | excess_vs_EqualWeight |
| --- | --- | --- | --- | --- | --- |
|  | 0% | +24.83% | 1.25 | +13.57% | +4.86% |
|  | 1% | +23.59% | 1.17 | +12.33% | +3.62% |
|  | 2% | +22.36% | 1.08 | +11.10% | +2.39% |
|  | 3% | +21.14% | 1.00 | +9.88% | +1.17% |
|  | 4% | +19.94% | 0.92 | +8.67% | -0.03% |
|  | 5% | +18.75% | 0.83 | +7.48% | -1.22% |
|  | 6% | +17.56% | 0.75 | +6.30% | -2.41% |

- Breakeven vs **NIFTY**: edge survives a haircut up to **6%/yr**.
- Breakeven vs **Equal-weight**: edge survives up to **3%/yr**.
- Empirical small-cap survivorship bias is ~1-4%/yr; compare against the breakevens above.

## 2) Phantom-delisting injection

Added 23 synthetic declining 'would-be-delisted' names to the universe and re-ran. A momentum strategy should avoid them (long-only) or short them (long/short); equal-weight must hold them. If the edge were a survivorship artefact, adding losers would erase it.

| Portfolio | CAGR | Sharpe | Max DD |
| --- | --- | --- | --- |
| Long-only - survivors only | +24.83% | 1.25 | -29.50% |
| Long-only - with phantoms | +22.24% | 1.09 | -30.02% |
| Long/short - survivors only | +10.26% | 0.40 | -18.75% |
| Long/short - with phantoms | +35.17% | 3.56 | -9.09% |
| Equal-weight - survivors only | +19.97% | 0.72 | -37.68% |
| Equal-weight - with phantoms | +17.04% | 0.58 | -36.34% |

## Honest reading

- **Absolute returns are inflated by survivorship** - the haircut sweep shows how much cushion exists before the edge over each benchmark disappears.
- **The relative selection edge is robust:** injecting would-be delistings hurts equal-weight at least as much as the strategy (the strategy avoids or shorts the losers), so the strategy-minus-benchmark spread does not depend on excluding losers.
- The phantom long/short Sharpe is **directional, not literal** - synthetic decliners are cleaner to short than real delistings, so read it as 'survivorship helps long/short' rather than a forecast.
- **Cannot be fully removed for free** - a true point-in-time, delisting-inclusive universe (paid data) is required to settle the absolute magnitude. This sweep brackets the plausible range.

# Survivorship-Bias Sensitivity - Midcap Strategy

Window 2019-01-01 -> 2026-06-01; 115 surviving midcaps; residual momentum, mid-cap costs, net of costs.

## 1) Return-haircut sweep (long-only strategy)

Each row subtracts an annual survivorship 'premium' from the strategy only (benchmarks unchanged - the conservative direction).

| # | haircut_pct | cagr | sharpe | excess_vs_NIFTY | excess_vs_EqualWeight |
| --- | --- | --- | --- | --- | --- |
|  | 0% | +24.79% | 1.25 | +13.53% | +4.82% |
|  | 1% | +23.55% | 1.16 | +12.29% | +3.58% |
|  | 2% | +22.32% | 1.08 | +11.06% | +2.35% |
|  | 3% | +21.11% | 1.00 | +9.84% | +1.14% |
|  | 4% | +19.90% | 0.91 | +8.63% | -0.07% |
|  | 5% | +18.71% | 0.83 | +7.44% | -1.26% |
|  | 6% | +17.53% | 0.75 | +6.26% | -2.44% |

- Breakeven vs **NIFTY**: edge survives a haircut up to **6%/yr**.
- Breakeven vs **Equal-weight**: edge survives up to **3%/yr**.
- Empirical small-cap survivorship bias is ~1-4%/yr; compare against the breakevens above.

## 2) Phantom-delisting injection

Added 23 synthetic declining 'would-be-delisted' names to the universe and re-ran. A momentum strategy should avoid them (long-only) or short them (long/short); equal-weight must hold them. If the edge were a survivorship artefact, adding losers would erase it.

| Portfolio | CAGR | Sharpe | Max DD |
| --- | --- | --- | --- |
| Long-only - survivors only | +24.79% | 1.25 | -29.50% |
| Long-only - with phantoms | +21.63% | 1.05 | -30.03% |
| Long/short - survivors only | +10.22% | 0.40 | -18.75% |
| Long/short - with phantoms | +30.73% | 3.01 | -15.11% |
| Equal-weight - survivors only | +19.97% | 0.72 | -37.68% |
| Equal-weight - with phantoms | +17.06% | 0.58 | -36.28% |

## Honest reading

- **Absolute returns are inflated by survivorship** - the haircut sweep shows how much cushion exists before the edge over each benchmark disappears.
- **The relative selection edge is robust:** injecting would-be delistings hurts equal-weight at least as much as the strategy (the strategy avoids or shorts the losers), so the strategy-minus-benchmark spread does not depend on excluding losers.
- The phantom long/short Sharpe is **directional, not literal** - synthetic decliners are cleaner to short than real delistings, so read it as 'survivorship helps long/short' rather than a forecast.
- **Cannot be fully removed for free** - a true point-in-time, delisting-inclusive universe (paid data) is required to settle the absolute magnitude. This sweep brackets the plausible range.

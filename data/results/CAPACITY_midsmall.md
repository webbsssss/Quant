# Capacity / Liquidity Analysis - midsmall

Strategy run at increasing AUM through the square-root market-impact + Indian regulatory cost model (mid-cap tier). Net of all costs; window 2019-01-01 -> 2026-06-01.

| AUM (INR) | CAGR | Sharpe | MaxDD | Turnover | Cost drag (% of AUM) |
| --- | --- | --- | --- | --- | --- |
| 1,000,000 | 24.8% | 1.25 | -29.5% | 0.52 | 26.11% |
| 10,000,000 | 24.6% | 1.24 | -29.5% | 0.52 | 28.67% |
| 25,000,000 | 24.5% | 1.23 | -29.5% | 0.52 | 31.15% |
| 50,000,000 | 24.3% | 1.22 | -29.5% | 0.52 | 34.10% |
| 100,000,000 | 24.1% | 1.20 | -29.5% | 0.52 | 38.42% |
| 250,000,000 | 23.6% | 1.16 | -29.5% | 0.52 | 46.98% |
| 500,000,000 | 23.0% | 1.12 | -29.5% | 0.52 | 55.76% |
| 1,000,000,000 | 22.4% | 1.08 | -29.4% | 0.52 | 64.21% |

**Capacity estimate:** at the 80% Sharpe-retention threshold (base Sharpe 1.25), the book holds its edge up to **~ Rs 1,000,000,000** AUM.

_Capacity is set by liquidity: impact cost grows with order size relative to each name's median traded value (ADV), so net Sharpe decays as AUM rises._
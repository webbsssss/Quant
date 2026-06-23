# Sector-Attribution Analysis - Midcap Strategy

**Question:** how much of the midcap strategy's edge is genuine within-sector
stock selection, versus sector allocation (tilting toward trending / lower-vol
sectors)?

**Method:** re-run the strategy with and without **sector-neutral scoring**
(composite factor z-scores demeaned within GICS sector). Sectors are sourced
from the data provider and cached in `data/universe/sector_map_midsmall.json`
(114/120 names mapped across 11 sectors). Window 2019-01-01 -> 2026-06-01, net of
mid-cap costs.

## Results

| Variant | CAGR | Sharpe | Max DD |
|---|---|---|---|
| Long-only, **not** sector-neutral | 24.83% | 1.25 | -29.5% |
| Long-only, sector-neutral | 18.02% | 0.74 | -40.4% |
| Long/short (market-neutral), not sector-neutral | 10.26% | 0.40 | -18.7% |
| Long/short, sector-neutral | 9.03% | 0.30 | -14.4% |
| _Benchmark: equal-weight universe_ | 19.97% | 0.72 | -37.7% |

Long/short sector-neutral sub-period Sharpe: **0.27 / -0.09 / 0.62**.

## Interpretation (honest)

- **The long-only outperformance is mostly sector allocation, not selection.**
  Sector-neutralizing drops the long-only Sharpe from 1.25 to 0.74 - essentially
  the equal-weight benchmark (0.72). The edge came from tilting into trending,
  lower-volatility sectors plus the universe's size tilt, not from picking the
  best stocks *within* sectors.
- **A small within-sector selection alpha survives, but it is marginal and
  regime-dependent.** The market-neutral long/short keeps a positive Sharpe
  (~0.30) after sector-neutralization, with lower drawdown, but it is negative in
  one of three sub-periods.
- **Reliable edge = sector + style allocation with strong risk control**
  (momentum/low-vol), which beats the index; **pure stock-selection skill is
  weak.** This refines the earlier "beats equal-weight" claim: that result was
  substantially a sector/size effect.

## Implication

Sector-neutralization is therefore **not** adopted as the default (it lowers
risk-adjusted return here, because the sector/low-vol tilt is beneficial), but it
is available (`--cs-sector-neutral` with the cached midcap sector map) and the
attribution above is disclosed so the edge is not overstated as selection alpha.

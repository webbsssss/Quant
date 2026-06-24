# Factor IC Analysis - midsmall

Leakage-free Spearman rank IC of each factor score (as-of date) vs the forward 21-trading-day return; window 2019-01-01 -> 2026-06-01; 115 names; monthly rebalances. Residual momentum on, sector-neutral off.

| Factor | IC mean | IC IR | t-stat | hit rate | Q-spread/mo | n |
| --- | --- | --- | --- | --- | --- | --- |
| momentum | +0.044 | +0.229 | +2.147 | 64% | +1.12% | 88 |
| low_vol | +0.002 | +0.011 | +0.107 | 52% | -0.71% | 88 |
| composite | +0.032 | +0.145 | +1.362 | 58% | +0.26% | 88 |

## IC decay (mean IC by forward horizon, trading days)

| Factor | 21d | 63d | 126d | 252d |
| --- | --- | --- | --- | --- |
| momentum | +0.044 | +0.077 | +0.080 | +0.039 |
| low_vol | +0.002 | +0.018 | +0.034 | +0.019 |
| composite | +0.032 | +0.066 | +0.079 | +0.044 |

_IC > 0 means the factor ranks winners above losers; |IC| ~ 0.03-0.05 is typical for a genuine single equity factor. IR and t-stat gauge consistency._
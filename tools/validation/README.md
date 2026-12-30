# Validation scripts (December 2026)

These scripts produce every number in [`docs/VALIDATION_2026_12.md`](../../docs/VALIDATION_2026_12.md).
They are research tools: they read the repo's code, never change it, and write only to
`data/validation/` (git-ignored) unless told otherwise.

`PREREGISTRATION.md` is the test plan, committed unchanged. It was last edited on
29 December 2026 at 22:37 IST and the first holdout results were written at 22:39 IST (local
file times; git history cannot prove this order).

## Setup

```bash
pip install -r requirements.txt
pip install arch statsmodels      # only for period_stats.py and bootstrap_check.py
```

Run everything from the repo root. Prices come from Yahoo Finance, which revises history, so a
fresh download can differ slightly from the December 2026 one used here.

## Steps

```bash
# 1. Data: two folders outside the repo's own data/ (a few minutes each)
python tools/validation/fetch_data.py --period insample --out ../validation_data/insample --end 2026-12-29
python tools/validation/fetch_data.py --period holdout  --out ../validation_data/holdout

# 2. Backtests (1-3 minutes each). The design sample and the forward window come from one run.
python tools/validation/run_period.py --data-dir ../validation_data/holdout  --start 2009-01-01 --end 2018-12-31 --tag holdout --clean --top8
python tools/validation/run_period.py --data-dir ../validation_data/holdout  --start 2009-01-01 --end 2018-12-31 --tag holdout_raw
python tools/validation/run_period.py --data-dir ../validation_data/holdout  --start 2009-01-01 --end 2018-12-31 --tag holdout_excl --clean --exclude-jumps 0.30
python tools/validation/run_period.py --data-dir ../validation_data/insample --start 2019-01-01 --end 2026-12-28 --tag insample --clean --top8
python tools/validation/run_period.py --data-dir ../validation_data/insample --start 2019-01-01 --end 2026-06-01 --tag insample_excl --clean --exclude-jumps 0.30

# 3. Statistics (seconds each; --rc adds a few minutes)
python tools/validation/period_stats.py --tag holdout --rc --rc-light
python tools/validation/period_stats.py --tag holdout_raw
python tools/validation/period_stats.py --tag holdout_excl
python tools/validation/period_stats.py --tag insample --before 2026-06-01 --rc --rc-light   # design sample
python tools/validation/period_stats.py --tag insample --after 2026-06-30                    # forward (after the code freeze)
python tools/validation/period_stats.py --tag insample --after 2026-06-01                    # forward (plan's start date)
python tools/validation/period_stats.py --tag insample_excl

# 4. Checks
python tools/validation/bootstrap_check.py --run holdout --run insample:before:2026-06-01 --run insample:after:2026-06-30
python tools/validation/check_sharpe_test.py
python tools/validation/index_comparison.py --run holdout:2009-01-01:2018-12-31 --run insample:2019-01-01:2026-06-01
```

With the June 2026 price cache (the `data/stocks/` and `data/macro/` files the evidence pack was
built from; they are not in git), the June numbers re-run with
`--data-dir data --start 2019-01-01 --end 2026-06-01 --tag june --no-renamed --top8`.

## Files

| Script | What it does |
|---|---|
| `fetch_data.py` | Downloads the universe (renamed tickers mapped), `^NSEI` and NIFTYBEES; cuts holdout files at 31 Dec 2018 |
| `run_period.py` | Backtests the frozen strategy, the comparison portfolios and the variants; checks its instrumented backtester against the repo's |
| `period_stats.py` | Performance, Sharpe-difference tests, alpha and the Reality Check |
| `bootstrap_check.py` | Re-tests the main comparisons with a paired stationary bootstrap |
| `check_sharpe_test.py` | Checks the Sharpe-difference test on simulated data |
| `index_comparison.py` | Compares the universe's equal weight with NSE index series |

`data/results/validation_2026_12/` holds the statistics (`*_stats.json`) and run details
(`*_meta.json`: names used, stale-price days removed, NIFTYBEES days repaired) behind the write-up.
The daily-return files are not committed; step 2 recreates them.

The 2019-2026 run used a NIFTYBEES file in which two bad prices (19-20 Dec 2019) had been
corrected by hand. On a fresh download the script's automatic rule (days where the ETF and the
index differ by more than 5% take the index's return) handles them with a negligible difference.

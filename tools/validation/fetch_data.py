"""Download the price data for the validation runs (Yahoo Finance via yfinance).

    python tools/validation/fetch_data.py --period insample --out ../validation_data/insample
    python tools/validation/fetch_data.py --period holdout --out ../validation_data/holdout

insample: 2017-01-01 to --end (the 2019-2026 design sample, its lookback, and the forward period).
holdout:  2005-01-01 to 2018-12-31. Every file is cut at 2018-12-31, so a holdout backtest
          (including the cost model's liquidity estimate) cannot see later data.

Each --out folder gets stocks/<symbol>.csv and macro/nifty50_index.csv, macro/niftybees.csv
(NIFTYBEES adjusted close is the NIFTY 50 total-return proxy). Renamed tickers are fetched
under their current Yahoo symbols (see _shared.RENAMED).
"""

import argparse
import os
import sys

import pandas as pd
import yfinance as yf
from _shared import RENAMED, REPO

sys.path.insert(0, REPO)
from src import config as cfg  # noqa: E402
from src.data_collection import IndianMarketDataCollector  # noqa: E402

PERIODS = {"insample": ("2017-01-01", None), "holdout": ("2005-01-01", "2018-12-31")}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--period", required=True, choices=sorted(PERIODS))
    ap.add_argument("--out", required=True, help="folder to create stocks/ and macro/ in")
    ap.add_argument("--end", default=None, help="insample only: exclusive end date (default: today)")
    args = ap.parse_args()

    start, last = PERIODS[args.period]
    if last:
        end_excl = str((pd.Timestamp(last) + pd.Timedelta(days=1)).date())
    else:
        end_excl = args.end or str(pd.Timestamp.today().date())
    names = [RENAMED.get(s, s) for s in cfg.STOCK_UNIVERSE_MIDSMALL]
    collector = IndianMarketDataCollector(data_dir=args.out)
    collector.fetch_all_stocks_data(start, end_excl, names)

    kept = []
    for s in names:
        p = os.path.join(args.out, "stocks", f"{s}.csv")
        if not os.path.exists(p):
            continue
        if last:
            df = pd.read_csv(p, index_col=0)
            idx = pd.to_datetime(df.index, utc=True).tz_localize(None)
            df = df.loc[idx <= pd.Timestamp(last) + pd.Timedelta(hours=23)]
            if df.empty:
                os.remove(p)
                continue
            df.to_csv(p)
        kept.append(s)
    print(f"stocks saved: {len(kept)}/{len(names)}; missing: {sorted(set(names) - set(kept))}")

    index_start = "2015-01-01" if args.period == "insample" else start
    for ticker, fname in (("^NSEI", "nifty50_index.csv"), ("NIFTYBEES.NS", "niftybees.csv")):
        h = yf.Ticker(ticker).history(start=index_start, end=end_excl, auto_adjust=True)
        h.index = h.index.tz_localize(None)
        h[["Open", "High", "Low", "Close", "Volume"]].to_csv(os.path.join(args.out, "macro", fname))
        print(f"{ticker}: {len(h)} rows, {h.index.min().date()} to {h.index.max().date()}")


if __name__ == "__main__":
    main()

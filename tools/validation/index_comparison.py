"""How much does picking today's names flatter history? Compare the universe's equal weight
with NSE index series that had no hindsight in their membership.

    python tools/validation/index_comparison.py --run holdout:2009-01-01:2018-12-31 \
        --run insample:2019-01-01:2026-06-01

Reads EW_plain and ENS from <tag>_returns.csv in --dir; downloads ^NSEMDCP50 (NIFTY Midcap 50,
price index), JUNIORBEES.NS (NIFTY Next 50 ETF, total return net of fees), ^NSEI and
NIFTYBEES.NS from Yahoo Finance.
"""

import argparse

import pandas as pd
import yfinance as yf
from _shared import DEFAULT_OUT

SERIES = {"^NSEMDCP50": "NIFTY Midcap 50", "JUNIORBEES.NS": "NIFTY Next 50 ETF",
          "^NSEI": "NIFTY 50", "NIFTYBEES.NS": "NIFTY 50 ETF"}


def cagr(level):
    level = level.dropna()
    years = (level.index[-1] - level.index[0]).days / 365.25
    return (level.iloc[-1] / level.iloc[0]) ** (1 / years) - 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=DEFAULT_OUT)
    ap.add_argument("--run", action="append", required=True, help="<tag>:<start>:<end>")
    args = ap.parse_args()
    prices = {}
    for t in SERIES:
        h = yf.Ticker(t).history(start="2008-12-01", end="2026-12-29", auto_adjust=True)["Close"]
        h.index = h.index.tz_localize(None)
        prices[t] = h
    for spec in args.run:
        tag, lo, hi = spec.split(":")
        R = pd.read_csv(f"{args.dir}/{tag}_returns.csv", index_col=0, parse_dates=True).iloc[1:]
        R = R.loc[lo:hi]
        parts = [f"universe equal weight {cagr((1 + R['EW_plain']).cumprod()):.1%}",
                 f"strategy {cagr((1 + R['ENS']).cumprod()):.1%}"]
        for t, name in SERIES.items():
            w = prices[t].loc[lo:hi]
            if len(w) > 200 and (w.index[0] - pd.Timestamp(lo)).days < 20:
                parts.append(f"{name} {cagr(w):.1%}")
        print(f"{lo[:4]}-{hi[:4]} CAGR: " + " | ".join(parts))


if __name__ == "__main__":
    main()

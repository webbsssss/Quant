import os

import numpy as np
import pandas as pd

from src.tearsheet import annual_returns_table, rolling_sharpe, build_tearsheet


def _curve(years=3, daily=0.0005, start="2021-01-01"):
    idx = pd.bdate_range(start, periods=years * 252)
    return pd.Series(1_000_000 * np.exp(np.cumsum(np.full(len(idx), daily))), index=idx)


def test_annual_returns_table():
    eq = _curve()
    tbl = annual_returns_table({"S": eq})
    assert list(tbl.columns) == ["S"]
    # Constant positive drift -> every full year positive.
    assert (tbl["S"].dropna() > 0).all()
    assert tbl.index.is_monotonic_increasing


def test_rolling_sharpe_shape():
    eq = _curve()
    rets = eq.pct_change().dropna()
    rs = rolling_sharpe(rets, window=126, rf_annual=0.0)
    assert len(rs) == len(rets)
    assert rs.iloc[:120].isna().all()       # not enough data early
    assert rs.dropna().shape[0] > 0


def test_build_tearsheet_writes_png(tmp_path):
    curves = {"Strategy": _curve(daily=0.0006), "Benchmark": _curve(daily=0.0003)}
    out = os.path.join(str(tmp_path), "ts.png")
    res = build_tearsheet(curves, out, rf_annual=0.065, title="Test")
    # matplotlib is installed in this environment; expect a real file.
    assert res == out
    assert os.path.exists(out)
    assert os.path.getsize(out) > 1000

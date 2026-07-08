import numpy as np
import pandas as pd

from src.survivorship import (
    apply_return_haircut,
    breakeven_haircut,
    phantom_delisting_panel,
    survivorship_sweep,
)


def _curve(daily=0.0008, n=756, start="2022-01-01"):
    idx = pd.bdate_range(start, periods=n)
    return pd.Series(1_000_000 * np.exp(np.cumsum(np.full(n, daily))), index=idx)


def test_haircut_reduces_return_by_expected_amount():
    eq = _curve(daily=0.0008)
    base_cagr = (eq.iloc[-1] / eq.iloc[0]) ** (252 / (len(eq) - 1)) - 1
    cut = apply_return_haircut(eq, 0.03)
    cut_cagr = (cut.iloc[-1] / cut.iloc[0]) ** (252 / (len(cut) - 1)) - 1
    # ~3 percentage points lower (compounding makes it approximate).
    assert 0.02 < (base_cagr - cut_cagr) < 0.04
    assert cut.iloc[0] == eq.iloc[0]


def test_sweep_monotonic_and_breakeven():
    strat = _curve(daily=0.0009)
    weak = _curve(daily=0.0004)  # benchmark the strategy beats at 0 haircut
    sweep = survivorship_sweep(strat, {"Bench": weak}, rf_annual=0.0,
                               haircuts=[0.0, 0.02, 0.04, 0.06, 0.20])
    # Excess over benchmark shrinks monotonically as the haircut grows.
    ex = sweep["excess_vs_Bench"].values
    assert all(ex[i] >= ex[i + 1] - 1e-9 for i in range(len(ex) - 1))
    # A large enough haircut erases the edge.
    assert ex[0] > 0 and ex[-1] < 0
    be = breakeven_haircut(sweep, "excess_vs_Bench")
    assert 0 <= be < 20


def test_phantom_delistings_decline_and_flatline():
    idx = pd.bdate_range("2020-01-01", periods=600)
    ph = phantom_delisting_panel(idx, n=6, seed=1)
    assert len(ph) == 6
    finals, firsts = [], []
    for _name, df in ph.items():
        assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]
        # Flatlines at the end (delisted): last 20 closes identical.
        assert df["Close"].iloc[-20:].nunique() == 1
        finals.append(df["Close"].iloc[-1])
        firsts.append(df["Close"].iloc[0])
    # On aggregate, the phantoms decline (they are designed as losers).
    assert np.mean(finals) < np.mean(firsts)

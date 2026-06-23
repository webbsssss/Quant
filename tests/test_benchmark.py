import numpy as np
import pandas as pd

from src.benchmark import (
    performance_stats,
    deflated_sharpe_ratio,
    cscv_pbo,
    equal_weight_equity,
    buy_and_hold_equity,
)


def _daily_index(n):
    return pd.bdate_range("2022-01-03", periods=n)


def test_performance_stats_constant_growth():
    n = 252
    r = pd.Series(np.full(n, 0.0005), index=_daily_index(n))  # ~13% annual, zero vol-ish
    stats = performance_stats(r, rf_annual=0.0)
    assert stats["cagr"] > 0.10
    assert stats["max_drawdown"] == 0.0  # monotonic up
    assert stats["positive_day_rate"] == 1.0


def test_buy_and_hold_and_equal_weight():
    idx = _daily_index(50)
    a = pd.Series(np.linspace(100, 150, 50), index=idx)
    b = pd.Series(np.linspace(200, 220, 50), index=idx)
    bh = buy_and_hold_equity(a, 1_000_000)
    assert abs(bh.iloc[0] - 1_000_000) < 1e-6
    assert abs(bh.iloc[-1] - 1_000_000 * 150 / 100) < 1e-3
    ew = equal_weight_equity({"A": a, "B": b}, 1_000_000)
    assert abs(ew.iloc[0] - 1_000_000) < 1e-6  # both normalised to 1 at start


def test_deflated_sharpe_discounts_for_trials():
    rng = np.random.default_rng(42)
    n = 500
    # Genuine positive drift with noise.
    r = pd.Series(rng.normal(0.0008, 0.01, n), index=_daily_index(n))

    single = deflated_sharpe_ratio(r, sr_trials=None, rf_annual=0.0)
    # Many trials with spread in Sharpe -> higher SR* -> lower DSR than PSR.
    trials = list(rng.normal(0.03, 0.05, 50))
    many = deflated_sharpe_ratio(r, sr_trials=trials, rf_annual=0.0)

    assert 0.0 <= single["psr"] <= 1.0
    assert many["sr_star_per_period"] > 0.0
    assert many["deflated_sharpe"] <= single["psr"] + 1e-9
    assert many["n_trials"] == 50


def test_pbo_high_for_pure_noise():
    rng = np.random.default_rng(7)
    T, N = 1000, 8
    noise = pd.DataFrame(rng.normal(0, 0.01, (T, N)),
                         columns=[f"c{i}" for i in range(N)])
    res = cscv_pbo(noise, n_splits=10)
    # With no real edge, the IS winner is essentially random OOS -> PBO ~ 0.5.
    assert 0.30 <= res["pbo"] <= 0.70
    assert res["n_combinations"] == 252  # C(10,5)


def test_pbo_low_for_dominant_config():
    rng = np.random.default_rng(11)
    T, N = 1000, 8
    base = rng.normal(0, 0.01, (T, N))
    # Column 0 has a persistent positive drift -> best both IS and OOS.
    base[:, 0] += 0.004
    M = pd.DataFrame(base, columns=[f"c{i}" for i in range(N)])
    res = cscv_pbo(M, n_splits=10)
    assert res["pbo"] <= 0.10

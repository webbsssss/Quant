import numpy as np
import pandas as pd

from src.cross_sectional import (
    CrossSectionalConfig,
    _winsorized_zscore,
    composite_score,
    build_target_weights,
    build_close_panel,
    backtest_weights,
    compute_adv,
    rebalance_dates,
    SECTOR_MAP,
)


def _synthetic_prices(n_days=700, seed=1):
    """Stocks with distinct, constant drifts so momentum ranking is deterministic."""
    idx = pd.bdate_range("2020-01-01", periods=n_days)
    rng = np.random.default_rng(seed)
    price_dict = {}
    drifts = {f"S{i}": d for i, d in enumerate(np.linspace(-0.0005, 0.0010, 20))}
    for sym, drift in drifts.items():
        noise = rng.normal(0, 0.005, n_days)
        close = 100 * np.exp(np.cumsum(drift + noise))
        vol = np.full(n_days, 1_000_000)
        df = pd.DataFrame(
            {"Open": close, "High": close * 1.01, "Low": close * 0.99,
             "Close": close, "Volume": vol},
            index=idx,
        )
        price_dict[sym] = df
    return price_dict, drifts


def test_winsorized_zscore():
    s = pd.Series([1, 2, 3, 4, 100.0])
    z = _winsorized_zscore(s, bound=3.0)
    assert abs(z.mean()) < 1.0           # centred-ish
    assert z.max() <= 3.0 + 1e-9         # winsorised


def test_composite_no_lookahead():
    price_dict, _ = _synthetic_prices()
    close = build_close_panel(price_dict)
    cfg = CrossSectionalConfig()
    t = close.index[600]

    full = composite_score(close, t, cfg)
    truncated = composite_score(close.loc[:t], t, cfg)
    # Scores as-of t must not change when future rows are removed.
    pd.testing.assert_series_equal(full.sort_index(), truncated.sort_index())


def test_momentum_selects_high_drift_names():
    price_dict, drifts = _synthetic_prices()
    close = build_close_panel(price_dict)
    cfg = CrossSectionalConfig(w_momentum=1.0, w_lowvol=0.0, top_quantile=0.25)
    t = close.index[-1]
    comp = composite_score(close, t, cfg)
    top = comp.sort_values(ascending=False).head(5).index.tolist()
    # The 5 highest-drift names should dominate the top of the momentum ranking.
    high_drift = [s for s, _ in sorted(drifts.items(), key=lambda kv: kv[1])[-8:]]
    assert len(set(top) & set(high_drift)) >= 4


def test_target_weights_structure():
    price_dict, _ = _synthetic_prices()
    close = build_close_panel(price_dict)
    # Cap at 0.30 so that 4 holdings (top 20% of 20 names) are not constrained.
    cfg = CrossSectionalConfig(top_quantile=0.20, max_weight=0.30)
    rebs = [pd.Timestamp(d) for d in rebalance_dates(close.index[-200:], "ME")]
    tw = build_target_weights(close, rebs, cfg)
    assert not tw.empty
    row = tw.iloc[-1]
    assert int((row > 0).sum()) == 4               # top 20% of 20 names
    assert abs(row.sum() - 1.0) < 1e-9             # long-only fully invested
    assert (row <= cfg.max_weight + 1e-9).all()    # per-name cap respected
    assert abs(row[row > 0].iloc[0] - 0.25) < 1e-9  # equal weight 1/4


def test_backtester_runs_and_charges_costs():
    price_dict, _ = _synthetic_prices()
    close = build_close_panel(price_dict)
    adv = compute_adv(price_dict)
    cfg = CrossSectionalConfig(target_vol=None)  # isolate raw book
    eval_close = close.loc[close.index[300]:]
    rebs = [pd.Timestamp(d) for d in rebalance_dates(eval_close.index, "ME")]
    tw = build_target_weights(close, rebs, cfg)

    res = backtest_weights(eval_close, tw, adv, cfg, initial_capital=1_000_000)
    assert res.equity.notna().all()
    assert res.rebalances > 0
    assert res.total_cost_inr > 0          # turnover was charged
    assert res.avg_holdings >= 1
    # Equity must be finite and positive throughout.
    assert (res.equity > 0).all()



def test_residual_momentum_isolates_idiosyncratic():
    idx = pd.bdate_range("2020-01-01", periods=420)
    rng = np.random.default_rng(0)
    mkt = pd.Series(rng.normal(0.0009, 0.010, 420), index=idx)  # strong uptrend

    price = {}
    # A: high beta, zero alpha (rides the market). B: low beta, positive alpha.
    rA = 1.6 * mkt.values + rng.normal(0, 0.003, 420)
    rB = 0.3 * mkt.values + 0.0011 + rng.normal(0, 0.003, 420)
    for name, r in [("A", rA), ("B", rB)]:
        c = 100 * np.exp(np.cumsum(r))
        price[name] = pd.DataFrame(
            {"Open": c, "High": c, "Low": c, "Close": c,
             "Volume": np.full(420, 1e6)}, index=idx)
    for i in range(12):  # filler names for cross-sectional breadth
        r = (0.5 + 0.05 * i) * mkt.values + rng.normal(0, 0.004, 420)
        c = 100 * np.exp(np.cumsum(r))
        price[f"F{i}"] = pd.DataFrame(
            {"Open": c, "High": c, "Low": c, "Close": c,
             "Volume": np.full(420, 1e6)}, index=idx)

    close = build_close_panel(price)
    t = close.index[-1]
    res = composite_score(close, t, CrossSectionalConfig(use_residual_momentum=True, w_lowvol=0.0),
                          market_rets=mkt)

    # Residual momentum strips beta: the only name with genuine idiosyncratic
    # drift (B) tops the ranking; the pure high-beta market rider (A) does not.
    assert res.idxmax() == "B"
    assert res["B"] > res["A"]


def test_sector_neutral_demeans_within_sector():
    idx = pd.bdate_range("2020-01-01", periods=420)
    rng = np.random.default_rng(3)
    syms = {"HDFCBANK": 0.0012, "ICICIBANK": -0.0004,
            "TCS": 0.0010, "INFY": -0.0002}
    price = {}
    for s, drift in syms.items():
        c = 100 * np.exp(np.cumsum(drift + rng.normal(0, 0.004, 420)))
        price[s] = pd.DataFrame(
            {"Open": c, "High": c, "Low": c, "Close": c,
             "Volume": np.full(420, 1e6)}, index=idx)
    close = build_close_panel(price)
    t = close.index[-1]
    cfg = CrossSectionalConfig(sector_neutral=True, w_lowvol=0.0, min_names=2)
    comp = composite_score(close, t, cfg, sector_map=SECTOR_MAP)
    sectors = pd.Series({s: SECTOR_MAP[s] for s in comp.index})
    sector_means = comp.groupby(sectors).mean()
    assert sector_means.abs().max() < 1e-9   # each sector demeaned to zero

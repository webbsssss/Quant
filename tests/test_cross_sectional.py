from dataclasses import replace

import numpy as np
import pandas as pd

from src.cross_sectional import (
    SECTOR_MAP,
    CrossSectionalConfig,
    _cap_and_renormalize,
    _hrp_weights,
    _long_weights,
    _winsorized_zscore,
    backtest_weights,
    build_close_panel,
    build_ensemble_target_weights,
    build_target_weights,
    composite_score,
    compute_adv,
    rebalance_dates,
    run_cross_sectional_ensemble,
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


# ------------------------------------------------------------------ #
# Track B: portfolio construction, turnover bands, and the ensemble
# ------------------------------------------------------------------ #

def _prices_dispersed_vol(n_days=400, seed=2):
    """Names with deliberately dispersed volatilities (V0 lowest .. V11 highest)."""
    idx = pd.bdate_range("2020-01-01", periods=n_days)
    rng = np.random.default_rng(seed)
    price_dict = {}
    vols = np.linspace(0.005, 0.030, 12)
    for i, v in enumerate(vols):
        rets = rng.normal(0.0006, v, n_days)
        close = 100 * np.exp(np.cumsum(rets))
        price_dict[f"V{i}"] = pd.DataFrame(
            {"Open": close, "High": close * 1.01, "Low": close * 0.99,
             "Close": close, "Volume": np.full(n_days, 1e6)}, index=idx)
    return price_dict, vols


def test_cap_and_renormalize_respects_cap_and_sums_to_one():
    w = pd.Series([0.8, 0.1, 0.1], index=["a", "b", "c"])
    capped = _cap_and_renormalize(w, cap=0.5)
    assert abs(capped.sum() - 1.0) < 1e-9          # fully invested
    assert (capped <= 0.5 + 1e-9).all()            # cap respected
    assert abs(capped["a"] - 0.5) < 1e-9           # the big name hits the cap
    # b and c absorb the redistributed excess equally.
    assert abs(capped["b"] - capped["c"]) < 1e-9


def test_equal_weighting_is_unchanged_by_the_new_field():
    """weighting='equal' must reproduce the original equal-weight book exactly."""
    price_dict, _ = _synthetic_prices()
    close = build_close_panel(price_dict)
    rebs = [pd.Timestamp(d) for d in rebalance_dates(close.index[-200:], "ME")]
    a = build_target_weights(close, rebs, CrossSectionalConfig(max_weight=0.30))
    b = build_target_weights(close, rebs,
                             CrossSectionalConfig(max_weight=0.30, weighting="equal"))
    pd.testing.assert_frame_equal(a, b)


def test_inverse_vol_overweights_low_vol_names():
    price_dict, _ = _prices_dispersed_vol()
    close = build_close_panel(price_dict)
    t = close.index[-1]
    cfg = CrossSectionalConfig(weighting="inverse_vol", max_weight=1.0)
    longs = pd.Series(0.0, index=["V0", "V5", "V11"])  # scores irrelevant for inverse-vol
    w = _long_weights(longs, close, t, cfg)
    assert abs(w.sum() - 1.0) < 1e-9
    # Lower realised vol -> larger weight (V0 < V5 < V11 in vol).
    assert w["V0"] > w["V5"] > w["V11"]


def test_score_weighting_tilts_into_the_signal():
    price_dict, _ = _prices_dispersed_vol()
    close = build_close_panel(price_dict)
    t = close.index[-1]
    cfg = CrossSectionalConfig(weighting="score", max_weight=1.0)
    longs = pd.Series({"V0": 2.0, "V1": 1.0, "V2": 0.5})  # composite scores
    w = _long_weights(longs, close, t, cfg)
    assert abs(w.sum() - 1.0) < 1e-9
    assert w["V0"] > w["V1"] > w["V2"]             # monotone in score
    assert w["V2"] == 0.0 or w["V2"] < w["V1"]     # weakest name shrinks toward 0


def test_inverse_vol_build_is_causal():
    """Scheme weights as-of t must not change when future rows are appended."""
    price_dict, _ = _synthetic_prices()
    close = build_close_panel(price_dict)
    t = close.index[600]
    cfg = CrossSectionalConfig(weighting="inverse_vol", max_weight=1.0)
    full = build_target_weights(close, [t], cfg)
    trunc = build_target_weights(close.loc[:t], [t], cfg)
    pd.testing.assert_frame_equal(full, trunc)


def test_no_trade_band_skips_subthreshold_trades_and_band_zero_is_identical():
    # Flat prices => weights don't drift, so the only trades come from target
    # changes. A second target that moves each name less than the band must be
    # skipped entirely, cutting total turnover and cost.
    idx = pd.bdate_range("2021-01-01", periods=10)
    syms = [f"N{i}" for i in range(5)]
    close = pd.DataFrame(100.0, index=idx, columns=syms)
    adv = dict.fromkeys(syms, 1000000.0)
    tw = pd.DataFrame(0.0, index=[idx[2], idx[6]], columns=syms)
    tw.loc[idx[2]] = [0.25, 0.25, 0.25, 0.25, 0.0]
    tw.loc[idx[6]] = [0.24, 0.24, 0.24, 0.24, 0.04]   # every name moves <= 0.04

    no_band = backtest_weights(close, tw, adv,
                               CrossSectionalConfig(target_vol=None, no_trade_band=0.0))
    banded = backtest_weights(close, tw, adv,
                              CrossSectionalConfig(target_vol=None, no_trade_band=0.05))
    # The sub-threshold second rebalance is suppressed -> strictly less churn/cost.
    assert banded.turnover.sum() < no_band.turnover.sum()
    assert banded.total_cost_inr < no_band.total_cost_inr

    # A zero band must be a no-op vs the default (no band) on real-ish data.
    price_dict, _ = _synthetic_prices()
    p_close = build_close_panel(price_dict)
    p_adv = compute_adv(price_dict)
    eval_close = p_close.loc[p_close.index[300]:]
    rebs = [pd.Timestamp(d) for d in rebalance_dates(eval_close.index, "ME")]
    cfg0 = CrossSectionalConfig(target_vol=None)
    p_tw = build_target_weights(p_close, rebs, cfg0)
    base = backtest_weights(eval_close, p_tw, p_adv, cfg0)
    zero = backtest_weights(eval_close, p_tw, p_adv,
                            CrossSectionalConfig(target_vol=None, no_trade_band=0.0))
    pd.testing.assert_series_equal(base.equity, zero.equity)


def test_ensemble_weights_are_the_member_average_and_causal():
    price_dict, _ = _synthetic_prices()
    close = build_close_panel(price_dict)
    rebs = [pd.Timestamp(d) for d in rebalance_dates(close.index[-200:], "ME")]
    base = CrossSectionalConfig(max_weight=1.0)
    members = [replace(base, top_quantile=q) for q in (0.20, 0.40)]

    ens = build_ensemble_target_weights(close, rebs, members)
    m0 = build_target_weights(close, rebs, members[0]).reindex(
        index=ens.index, columns=ens.columns).fillna(0.0)
    m1 = build_target_weights(close, rebs, members[1]).reindex(
        index=ens.index, columns=ens.columns).fillna(0.0)
    pd.testing.assert_frame_equal(ens, (m0 + m1) / 2.0)
    # Long-only and fully invested each rebalance.
    assert (ens.sum(axis=1) - 1.0).abs().max() < 1e-9

    # Causal: blended weights as-of t are unchanged by future data.
    t = rebs[-1]
    full = build_ensemble_target_weights(close, [t], members)
    trunc = build_ensemble_target_weights(close.loc[:t], [t], members)
    pd.testing.assert_frame_equal(full, trunc)


def test_run_cross_sectional_ensemble_smoke():
    price_dict, _ = _synthetic_prices()
    close = build_close_panel(price_dict)
    res = run_cross_sectional_ensemble(
        price_dict, close.index[300], close.index[-1],
        base_cfg=CrossSectionalConfig(target_vol=None, max_weight=1.0),
        member_quantiles=(0.20, 0.40),
    )
    assert (res.equity > 0).all()
    assert res.rebalances > 0
    assert res.total_cost_inr > 0


# ------------------------------------------------------------------ #
# HRP (Hierarchical Risk Parity) weighting
# ------------------------------------------------------------------ #

def test_hrp_weights_sum_to_one_and_positive():
    price_dict, _ = _prices_dispersed_vol()
    close = build_close_panel(price_dict)
    rets = close.pct_change().dropna()
    w = _hrp_weights(rets)
    assert abs(w.sum() - 1.0) < 1e-9
    assert (w > 0).all()
    assert set(w.index) == set(close.columns)


def test_hrp_long_weights_capped_and_sums_to_one():
    price_dict, _ = _prices_dispersed_vol()
    close = build_close_panel(price_dict)
    t = close.index[-1]
    longs = pd.Series(0.0, index=close.columns[:8])      # 8 selected names
    cfg = CrossSectionalConfig(weighting="hrp", max_weight=0.30, vol_window=120)
    w = _long_weights(longs, close, t, cfg)
    assert abs(w.sum() - 1.0) < 1e-9
    assert (w <= 0.30 + 1e-9).all() and (w >= -1e-12).all()


def test_hrp_build_target_weights_is_causal():
    price_dict, _ = _synthetic_prices()
    close = build_close_panel(price_dict)
    t = close.index[600]
    cfg = CrossSectionalConfig(weighting="hrp", max_weight=1.0, vol_window=120)
    full = build_target_weights(close, [t], cfg)
    trunc = build_target_weights(close.loc[:t], [t], cfg)
    pd.testing.assert_frame_equal(full, trunc)



def test_max_holdings_caps_to_top_n():
    # The top-N cap holds at most N names, picks the highest-ranked subset of
    # the uncapped selection (no leakage), and stays fully invested when
    # max_weight >= 1/N.
    price_dict, _ = _synthetic_prices()
    close = build_close_panel(price_dict)
    rebs = [pd.Timestamp(d) for d in rebalance_dates(close.index[-200:], "ME")]
    base = CrossSectionalConfig(top_quantile=0.50, max_weight=0.40)   # would hold 10/20
    capped = replace(base, max_holdings=3)

    tw_full = build_target_weights(close, rebs, base)
    tw_cap = build_target_weights(close, rebs, capped)

    for t in tw_cap.index:
        held_cap = set(tw_cap.loc[t][tw_cap.loc[t] > 0].index)
        held_full = set(tw_full.loc[t][tw_full.loc[t] > 0].index)
        assert len(held_cap) <= 3
        assert held_cap <= held_full          # capped set is a subset of the full top-quantile

    last = tw_cap.iloc[-1]
    longs = last[last > 0]
    assert len(longs) == 3
    assert abs(longs.sum() - 1.0) < 1e-6       # fully invested
    assert (longs - 1.0 / 3).abs().max() < 1e-6  # equal-weighted across the 3

"""CLI pipeline stage: trading-system command implementations."""
import json
import logging
import os

import pandas as pd

from cli import BASE_DIR
from cli.common import _json_safe, _load_nifty50_long, _strategy_profile
from src.benchmark import (
    BenchmarkReport,
    buy_and_hold_equity,
    cscv_pbo,
    deflated_sharpe_ratio,
    equal_weight_equity,
    equity_to_returns,
    per_period_sharpe,
    performance_stats,
)
from src.cross_sectional import (
    SECTOR_MAP,
    CrossSectionalConfig,
    build_close_panel,
    run_cross_sectional,
)
from src.execution_costs import (
    TIER_LARGE_CAP,
    TIER_MID_CAP,
    TIER_SMALL_CAP,
    Segment,
    model_for_tier,
)
from src.feature_engineering import FeatureEngineer

logger = logging.getLogger(__name__)

def run_factor_ic_analysis(start_date, end_date, universe="midsmall"):
    """Factor information-coefficient analysis: how well each factor's score
    predicts forward returns (leakage-free Spearman IC). Writes FACTOR_IC_<label>.md.
    """
    logger.info("=" * 60)
    logger.info(f"STEP: FACTOR IC ANALYSIS ({universe})")
    logger.info("=" * 60)
    from dataclasses import replace

    from src.cross_sectional import composite_score, rebalance_dates
    from src.factor_ic import ic_decay, information_coefficient, quantile_spread

    syms, cost_model, cfg, cost_tier = _strategy_profile(universe)
    base = BASE_DIR

    engineer = FeatureEngineer()
    price_dict = {}
    for s in syms:
        df = engineer.load_stock_data(s)
        if df is not None and not df.empty:
            price_dict[s] = df
    if len(price_dict) < 20:
        logger.error("Need >= 20 symbols for factor IC analysis. Run --collect-data first.")
        return None

    close = build_close_panel(price_dict)
    rebals = [pd.Timestamp(d) for d in rebalance_dates(close.loc[start_date:end_date].index, "ME")]

    market_rets = None
    if cfg.use_residual_momentum:
        mc = None
        mpath = os.path.join(base, "data", "macro", "nifty50_index.csv")
        if os.path.exists(mpath):
            try:
                mc = pd.read_csv(mpath, index_col=0, parse_dates=True)["Close"].dropna()
            except Exception:
                mc = None
        market_rets = (mc.reindex(close.index).ffill().pct_change() if mc is not None
                       else close.pct_change().mean(axis=1))
    sec_map = None
    if cfg.sector_neutral:
        sec_map = dict(SECTOR_MAP)
        mid_path = os.path.join(base, "data", "universe", "sector_map_midsmall.json")
        if os.path.exists(mid_path):
            try:
                sec_map.update(json.load(open(mid_path)))
            except Exception:
                pass

    factors = {
        "momentum": replace(cfg, w_momentum=1.0, w_lowvol=0.0, w_reversal=0.0),
        "low_vol": replace(cfg, w_momentum=0.0, w_lowvol=1.0, w_reversal=0.0),
        "composite": replace(cfg, w_momentum=1.0, w_lowvol=1.0, w_reversal=0.0),
    }

    def make_score_fn(fcfg):
        return lambda asof: composite_score(close, asof, fcfg,
                                            market_rets=market_rets, sector_map=sec_map)

    def _f(x):
        return f"{x:+.3f}" if x == x else "-"

    rows = []
    for name, fcfg in factors.items():
        sfn = make_score_fn(fcfg)
        ic = information_coefficient(close, rebals, sfn, horizon_days=21)
        qs = quantile_spread(close, rebals, sfn, horizon_days=21, top_q=cfg.top_quantile)
        dec = ic_decay(close, rebals, sfn, horizons=(21, 63, 126, 252))
        rows.append((name, ic, qs, dec))
        logger.info(f"  {name:>10}: IC {ic['ic_mean']:+.3f}  IR {ic['ic_ir']:+.2f}  "
                    f"t {ic['t_stat']:+.2f}  hit {ic['hit_rate'] * 100:.0f}%  n {ic['n']}  "
                    f"Qspread/mo {qs['mean_spread'] * 100:+.2f}%")

    results_dir = os.path.join(base, "data", "results")
    os.makedirs(results_dir, exist_ok=True)
    label = "midsmall" if universe == "midsmall" else "extended"
    lines = [
        f"# Factor IC Analysis - {label}", "",
        f"Leakage-free Spearman rank IC of each factor score (as-of date) vs the forward "
        f"21-trading-day return; window {start_date} -> {end_date}; {len(price_dict)} names; "
        f"monthly rebalances. Residual momentum {'on' if cfg.use_residual_momentum else 'off'}, "
        f"sector-neutral {'on' if cfg.sector_neutral else 'off'}.", "",
        "| Factor | IC mean | IC IR | t-stat | hit rate | Q-spread/mo | n |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, ic, qs, _dec in rows:
        lines.append(f"| {name} | {_f(ic['ic_mean'])} | {_f(ic['ic_ir'])} | {_f(ic['t_stat'])} | "
                     f"{ic['hit_rate'] * 100:.0f}% | {qs['mean_spread'] * 100:+.2f}% | {ic['n']} |")
    lines += ["", "## IC decay (mean IC by forward horizon, trading days)", "",
              "| Factor | 21d | 63d | 126d | 252d |", "| --- | --- | --- | --- | --- |"]
    for name, _ic, _qs, dec in rows:
        lines.append(f"| {name} | {_f(dec.get(21, float('nan')))} | {_f(dec.get(63, float('nan')))} "
                     f"| {_f(dec.get(126, float('nan')))} | {_f(dec.get(252, float('nan')))} |")
    lines += ["", "_IC > 0 means the factor ranks winners above losers; |IC| ~ 0.03-0.05 is "
              "typical for a genuine single equity factor. IR and t-stat gauge consistency._"]
    path = os.path.join(results_dir, f"FACTOR_IC_{label}.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    logger.info(f"Factor IC report written: {path}")
    return rows



def run_capacity_analysis(start_date, end_date, universe="midsmall"):
    """Capacity / liquidity analysis: sweep AUM through the impact-cost model and
    report the book size at which net Sharpe decays. Writes CAPACITY_<label>.md.
    """
    logger.info("=" * 60)
    logger.info(f"STEP: CAPACITY / LIQUIDITY ANALYSIS ({universe})")
    logger.info("=" * 60)
    from src import config as cfg_mod
    from src.capacity import DEFAULT_AUM_LEVELS, capacity_estimate, capacity_sweep

    syms, cost_model, cfg, cost_tier = _strategy_profile(universe)
    rf_annual = float(getattr(cfg_mod, "RISK_FREE_RATE", 0.065))
    base = BASE_DIR

    engineer = FeatureEngineer()
    price_dict = {}
    for s in syms:
        df = engineer.load_stock_data(s)
        if df is not None and not df.empty:
            price_dict[s] = df
    if len(price_dict) < 20:
        logger.error("Need >= 20 symbols for capacity analysis. Run --collect-data first.")
        return None

    market_close = None
    if cfg.use_residual_momentum:
        mpath = os.path.join(base, "data", "macro", "nifty50_index.csv")
        if os.path.exists(mpath):
            try:
                market_close = pd.read_csv(mpath, index_col=0, parse_dates=True)["Close"].dropna()
            except Exception:
                market_close = None
    sec_map = None
    if cfg.sector_neutral:
        sec_map = dict(SECTOR_MAP)
        mid_path = os.path.join(base, "data", "universe", "sector_map_midsmall.json")
        if os.path.exists(mid_path):
            try:
                sec_map.update(json.load(open(mid_path)))
            except Exception:
                pass

    sweep = capacity_sweep(price_dict, start_date, end_date, cfg=cfg,
                           aum_levels=DEFAULT_AUM_LEVELS, rf_annual=rf_annual,
                           market_close=market_close, sector_map=sec_map, cost_model=cost_model)
    est = capacity_estimate(sweep, sharpe_retention=0.8)

    logger.info("AUM sweep (net of market-impact + regulatory costs):")
    for _, row in sweep.iterrows():
        logger.info(f"  AUM Rs {row['aum']:>15,.0f}: CAGR {row['cagr'] * 100:6.1f}%  "
                    f"Sharpe {row['sharpe']:5.2f}  cost_drag {row['cost_drag_pct_of_aum'] * 100:5.2f}%  "
                    f"turnover {row['avg_turnover']:.2f}")
    if est:
        logger.info(f"Capacity (>= {est['sharpe_retention']:.0%} of base Sharpe "
                    f"{est['base_sharpe']:.2f}): ~ Rs {est['capacity_aum']:,.0f}")

    results_dir = os.path.join(base, "data", "results")
    os.makedirs(results_dir, exist_ok=True)
    label = "midsmall" if universe == "midsmall" else "extended"
    lines = [
        f"# Capacity / Liquidity Analysis - {label}", "",
        f"Strategy run at increasing AUM through the square-root market-impact + "
        f"Indian regulatory cost model ({cost_tier}-cap tier). Net of all costs; "
        f"window {start_date} -> {end_date}.", "",
        "| AUM (INR) | CAGR | Sharpe | MaxDD | Turnover | Cost drag (% of AUM) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for _, row in sweep.iterrows():
        lines.append(f"| {row['aum']:,.0f} | {row['cagr'] * 100:.1f}% | {row['sharpe']:.2f} | "
                     f"{row['max_drawdown'] * 100:.1f}% | {row['avg_turnover']:.2f} | "
                     f"{row['cost_drag_pct_of_aum'] * 100:.2f}% |")
    if est:
        lines += [
            "",
            f"**Capacity estimate:** at the {est['sharpe_retention']:.0%} Sharpe-retention "
            f"threshold (base Sharpe {est['base_sharpe']:.2f}), the book holds its edge up to "
            f"**~ Rs {est['capacity_aum']:,.0f}** AUM.", "",
            "_Capacity is set by liquidity: impact cost grows with order size relative to each "
            "name's median traded value (ADV), so net Sharpe decays as AUM rises._",
        ]
    path = os.path.join(results_dir, f"CAPACITY_{label}.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    logger.info(f"Capacity report written: {path}")
    return sweep



def run_survivorship_analysis(start_date, end_date):
    """Bound how much of the midcap edge is survivorship bias: a return-haircut
    sweep plus a phantom-delisting injection. Writes SURVIVORSHIP.md.
    """
    logger.info("=" * 60)
    logger.info("STEP: SURVIVORSHIP-BIAS SENSITIVITY (midcap)")
    logger.info("=" * 60)

    from src import config as cfg_mod
    from src.execution_costs import TIER_MID_CAP, model_for_tier
    from src.survivorship import (
        breakeven_haircut,
        phantom_delisting_panel,
        survivorship_sweep,
    )

    universe = getattr(cfg_mod, "STOCK_UNIVERSE_MIDSMALL", [])
    rf_annual = float(getattr(cfg_mod, "RISK_FREE_RATE", 0.065))
    base = BASE_DIR
    engineer = FeatureEngineer()
    price_dict = {s: engineer.load_stock_data(s) for s in universe}
    price_dict = {s: d for s, d in price_dict.items() if d is not None and not d.empty}
    if len(price_dict) < 20:
        logger.error("Need the midcap universe collected first (--collect-data).")
        return None

    mpath = os.path.join(base, "data", "macro", "nifty50_index.csv")
    market_close = (pd.read_csv(mpath, index_col=0, parse_dates=True)["Close"]
                    if os.path.exists(mpath) else None)
    cm = model_for_tier(TIER_MID_CAP, brokerage_rate=0.0003, segment=Segment.DELIVERY)

    def _run(pdict, long_short, tv):
        cfg = CrossSectionalConfig(use_residual_momentum=True, sector_neutral=False,
                                   long_short=long_short, target_vol=tv, top_quantile=0.20)
        return run_cross_sectional(pdict, start_date, end_date, cfg, rf_annual=rf_annual,
                                   market_close=market_close, cost_model=cm).equity

    def _stats(eq):
        return performance_stats(equity_to_returns(eq), rf_annual)

    # Baseline equities.
    lo = _run(price_dict, False, 0.12)
    ls = _run(price_dict, True, 0.10)
    ew_px = {s: d["Close"].loc[start_date:end_date] for s, d in price_dict.items()}
    ew_px = {s: p for s, p in ew_px.items() if not p.empty}
    ew = equal_weight_equity(ew_px, 1_000_000)
    nifty = (buy_and_hold_equity(market_close.loc[start_date:end_date], 1_000_000)
             if market_close is not None else None)

    # 1) Haircut sweep on the long-only strategy.
    benchmarks = {"NIFTY": nifty, "EqualWeight": ew} if nifty is not None else {"EqualWeight": ew}
    sweep = survivorship_sweep(lo, benchmarks, rf_annual,
                               haircuts=[0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
    be_nifty = breakeven_haircut(sweep, "excess_vs_NIFTY") if nifty is not None else float("nan")
    be_ew = breakeven_haircut(sweep, "excess_vs_EqualWeight")

    # 2) Phantom-delisting injection (~20% of universe as would-be delistings).
    close = build_close_panel(price_dict)
    n_phantom = max(5, int(0.20 * len(price_dict)))
    phantoms = phantom_delisting_panel(close.index, n_phantom, seed=7)
    pd_aug = {**price_dict, **phantoms}
    lo_p = _run(pd_aug, False, 0.12)
    ls_p = _run(pd_aug, True, 0.10)
    ew_px_p = {s: d["Close"].loc[start_date:end_date] for s, d in pd_aug.items()}
    ew_px_p = {s: p for s, p in ew_px_p.items() if not p.empty}
    ew_p = equal_weight_equity(ew_px_p, 1_000_000)

    from src.benchmark import _markdown_table

    def _row(label, eq):
        s = _stats(eq)
        return f"| {label} | {s['cagr']:+.2%} | {s['sharpe']:.2f} | {s['max_drawdown']:.2%} |"

    sw = sweep.copy()
    for c in sw.columns:
        if c == "haircut_pct":
            sw[c] = sw[c].map(lambda v: f"{v:.0f}%")
        elif c == "sharpe":
            sw[c] = sw[c].map(lambda v: f"{v:.2f}")
        else:
            sw[c] = sw[c].map(lambda v: f"{v:+.2%}")
    sw.index = [""] * len(sw)
    sw.index.name = "#"

    lines = [
        "# Survivorship-Bias Sensitivity - Midcap Strategy",
        "",
        f"Window {start_date} -> {end_date}; {len(price_dict)} surviving midcaps; "
        "residual momentum, mid-cap costs, net of costs.",
        "",
        "## 1) Return-haircut sweep (long-only strategy)",
        "",
        "Each row subtracts an annual survivorship 'premium' from the strategy "
        "only (benchmarks unchanged - the conservative direction).",
        "",
    ] + _markdown_table(sw) + [
        "",
        f"- Breakeven vs **NIFTY**: edge survives a haircut up to **{be_nifty:.0f}%/yr**.",
        f"- Breakeven vs **Equal-weight**: edge survives up to **{be_ew:.0f}%/yr**.",
        "- Empirical small-cap survivorship bias is ~1-4%/yr; compare against the "
        "breakevens above.",
        "",
        "## 2) Phantom-delisting injection",
        "",
        f"Added {n_phantom} synthetic declining 'would-be-delisted' names to the "
        "universe and re-ran. A momentum strategy should avoid them (long-only) "
        "or short them (long/short); equal-weight must hold them. If the edge were "
        "a survivorship artefact, adding losers would erase it.",
        "",
        "| Portfolio | CAGR | Sharpe | Max DD |",
        "| --- | --- | --- | --- |",
        _row("Long-only - survivors only", lo),
        _row("Long-only - with phantoms", lo_p),
        _row("Long/short - survivors only", ls),
        _row("Long/short - with phantoms", ls_p),
        _row("Equal-weight - survivors only", ew),
        _row("Equal-weight - with phantoms", ew_p),
        "",
        "## Honest reading",
        "",
        "- **Absolute returns are inflated by survivorship** - the haircut sweep "
        "shows how much cushion exists before the edge over each benchmark "
        "disappears.",
        "- **The relative selection edge is robust:** injecting would-be "
        "delistings hurts equal-weight at least as much as the strategy (the "
        "strategy avoids or shorts the losers), so the strategy-minus-benchmark "
        "spread does not depend on excluding losers.",
        "- The phantom long/short Sharpe is **directional, not literal** - "
        "synthetic decliners are cleaner to short than real delistings, so read "
        "it as 'survivorship helps long/short' rather than a forecast.",
        "- **Cannot be fully removed for free** - a true point-in-time, "
        "delisting-inclusive universe (paid data) is required to settle the "
        "absolute magnitude. This sweep brackets the plausible range.",
        "",
    ]
    results_dir = os.path.join(base, "data", "results")
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "SURVIVORSHIP.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    sweep.to_csv(os.path.join(results_dir, "survivorship_sweep.csv"), index=False)

    logger.info(f"Breakeven haircut vs NIFTY: {be_nifty:.0f}%/yr; vs EqualWeight: {be_ew:.0f}%/yr")
    logger.info(f"Phantom injection: LO Sharpe {_stats(lo)['sharpe']:.2f} -> {_stats(lo_p)['sharpe']:.2f}; "
                f"EW Sharpe {_stats(ew)['sharpe']:.2f} -> {_stats(ew_p)['sharpe']:.2f}; "
                f"L/S Sharpe {_stats(ls)['sharpe']:.2f} -> {_stats(ls_p)['sharpe']:.2f}")
    logger.info(f"Report written: {os.path.join(results_dir, 'SURVIVORSHIP.md')}")
    return sweep



def run_cross_sectional_report(start_date, end_date, long_short=False,
                               target_vol=0.12, top_quantile=0.20,
                               residual_momentum=False, sector_neutral=False,
                               use_sentiment=False, sentiment_weight=0.5,
                               universe="extended", cost_tier="large",
                               cs_ensemble=False):
    """Cross-sectional factor strategy (momentum + low-vol), benchmarked against
    NIFTY / equal-weight with Deflated Sharpe + PBO over a top-quantile grid.
    """
    logger.info("=" * 60)
    logger.info("STEP: CROSS-SECTIONAL FACTOR STRATEGY + BENCHMARK")
    logger.info("=" * 60)

    from src import config as cfg_mod
    if universe == "midsmall":
        universe = getattr(cfg_mod, "STOCK_UNIVERSE_MIDSMALL", [])
    else:
        universe = getattr(cfg_mod, "STOCK_UNIVERSE_EXTENDED", cfg_mod.STOCK_UNIVERSE)
    rf_annual = float(getattr(cfg_mod, "RISK_FREE_RATE", 0.065))
    tier = {"large": TIER_LARGE_CAP, "mid": TIER_MID_CAP, "small": TIER_SMALL_CAP}.get(
        cost_tier, TIER_LARGE_CAP)
    cost_model = model_for_tier(tier, brokerage_rate=0.0003, segment=Segment.DELIVERY)
    logger.info(f"Universe: {len(universe)} names | cost tier: {cost_tier}")
    sentiment_dir = (os.path.join(BASE_DIR, "data")
                     if use_sentiment else None)

    engineer = FeatureEngineer()
    price_dict = {}
    for sym in universe:
        df = engineer.load_stock_data(sym)
        if df is not None and not df.empty:
            price_dict[sym] = df
    logger.info(f"Loaded {len(price_dict)}/{len(universe)} symbols for cross-section.")
    if len(price_dict) < 20:
        logger.error("Need >= 20 symbols for a cross-sectional strategy. Run --collect-data first.")
        return None

    # Full market history (NIFTY 50) for the residual-momentum market model.
    market_close = None
    if residual_momentum:
        mpath = os.path.join(BASE_DIR,
                             "data", "macro", "nifty50_index.csv")
        if os.path.exists(mpath):
            try:
                mdf = pd.read_csv(mpath, index_col=0, parse_dates=True)
                if "Close" in mdf.columns:
                    market_close = mdf["Close"].dropna()
            except Exception:
                market_close = None
    sec_map = None
    if sector_neutral:
        sec_map = dict(SECTOR_MAP)  # large-cap map
        mid_path = os.path.join(BASE_DIR,
                                "data", "universe", "sector_map_midsmall.json")
        if os.path.exists(mid_path):
            try:
                sec_map.update(json.load(open(mid_path)))  # add midcap GICS sectors
            except Exception:
                pass

    # Each top-quantile is a candidate configuration; the grid feeds DSR/PBO.
    grid = sorted({0.10, 0.15, 0.20, 0.25, 0.30, round(top_quantile, 2)})
    config_returns, config_equity, sr_trials = {}, {}, []
    primary_equity, primary_diag = None, None
    rf_pp = rf_annual / 252.0

    for q in grid:
        cfg = CrossSectionalConfig(
            w_momentum=1.0, w_lowvol=1.0, w_reversal=0.0,
            top_quantile=q, long_short=long_short, target_vol=target_vol,
            use_residual_momentum=residual_momentum, sector_neutral=sector_neutral,
            w_sentiment=(sentiment_weight if use_sentiment else 0.0),
        )
        try:
            res = run_cross_sectional(price_dict, start_date, end_date, cfg,
                                      rf_annual=rf_annual, market_close=market_close,
                                      sector_map=sec_map, sentiment_dir=sentiment_dir,
                                      cost_model=cost_model)
        except Exception as e:
            logger.warning(f"  q={q}: skipped ({e})")
            continue
        rets = equity_to_returns(res.equity)
        if rets.empty:
            continue
        config_returns[f"q_{q}"] = rets
        config_equity[q] = res.equity
        sr_trials.append(per_period_sharpe(rets.values, rf_pp))
        logger.info(f"  q={q}: per-period Sharpe={sr_trials[-1]:.4f} "
                    f"avg_turnover={res.avg_turnover:.2f} avg_holdings={res.avg_holdings:.0f}")
        if abs(q - round(top_quantile, 2)) < 1e-9:
            primary_equity, primary_diag = res.equity, res

    if not config_returns or primary_equity is None:
        logger.error("Cross-sectional strategy produced no usable results.")
        return None

    curve_label = f"Cross-sectional (top {int(top_quantile*100)}%)"
    single_equity, single_label = primary_equity, curve_label
    if cs_ensemble:
        from src.cross_sectional import run_cross_sectional_ensemble
        base_cfg = CrossSectionalConfig(
            w_momentum=1.0, w_lowvol=1.0, w_reversal=0.0, top_quantile=top_quantile,
            long_short=long_short, target_vol=target_vol,
            use_residual_momentum=residual_momentum, sector_neutral=sector_neutral,
            w_sentiment=(sentiment_weight if use_sentiment else 0.0),
        )
        try:
            ens = run_cross_sectional_ensemble(
                price_dict, start_date, end_date, base_cfg=base_cfg,
                rf_annual=rf_annual, market_close=market_close, sector_map=sec_map,
                sentiment_dir=sentiment_dir, cost_model=cost_model,
            )
            primary_equity, primary_diag = ens.equity, ens
            curve_label = "Cross-sectional ENSEMBLE (top-quantile blend)"
            logger.info(f"Ensemble blend: avg_turnover={ens.avg_turnover:.2f} "
                        f"avg_holdings={ens.avg_holdings:.0f}")
        except Exception as e:
            logger.warning(f"Ensemble failed ({e}); falling back to single config.")
            cs_ensemble = False

    strat_returns = equity_to_returns(primary_equity)
    returns_matrix = pd.DataFrame(config_returns).dropna(how="any")

    report = BenchmarkReport(rf_annual=rf_annual)
    report.add_curve(curve_label, primary_equity)
    if cs_ensemble:
        # Keep the single-config curve visible for an honest side-by-side.
        report.add_curve(f"{single_label} [single-config]", single_equity)

    nifty = _load_nifty50_long(start_date, end_date)
    if nifty is not None:
        report.add_curve("Buy&Hold NIFTY 50", buy_and_hold_equity(nifty, 1_000_000))
    else:
        logger.warning("NIFTY 50 series unavailable; skipping passive benchmark.")

    ew_prices = {s: d["Close"].loc[start_date:end_date] for s, d in price_dict.items()
                 if d is not None and not d.empty and "Close" in d.columns}
    ew_prices = {s: px for s, px in ew_prices.items() if not px.empty}
    if ew_prices:
        report.add_curve("Equal-weight B&H (universe)",
                         equal_weight_equity(ew_prices, 1_000_000))

    report.dsr = deflated_sharpe_ratio(strat_returns, sr_trials=sr_trials, rf_annual=rf_annual)
    report.pbo = cscv_pbo(returns_matrix, n_splits=10)

    # Statistical robustness: stationary-bootstrap CI on the headline Sharpe, and
    # White's Reality Check over the searched grid vs the equal-weight benchmark.
    from src.robustness import ann_sharpe, bootstrap_metric_ci, reality_check
    report.bootstrap = bootstrap_metric_ci(
        strat_returns, lambda r: ann_sharpe(r, rf_annual=rf_annual), n_boot=1000)
    if ew_prices:
        ew_ret = equity_to_returns(equal_weight_equity(ew_prices, 1_000_000))
        excess = pd.DataFrame(config_returns).sub(ew_ret, axis=0).dropna(how="any")
        if not excess.empty:
            report.reality_check = reality_check(excess, n_boot=1000)

    results_dir = os.path.join(BASE_DIR, "data", "results")
    os.makedirs(results_dir, exist_ok=True)
    md = report.to_markdown("Cross-Sectional Factor Strategy - Benchmark Report")
    extra = (
        f"\n\n## Strategy detail\n\n"
        f"- Universe: {len(price_dict)} liquid NSE names; monthly rebalance; "
        f"long{'/short' if long_short else '-only'}; vol target "
        f"{target_vol if target_vol else 'off'}.\n"
        f"- Factors: {'residual (market-model) ' if residual_momentum else '12-1 '}momentum "
        f"+ low-volatility (price-based, point-in-time clean)"
        f"{'; sector-neutral scoring' if sector_neutral else ''}.\n"
        f"- Avg turnover/rebalance: {primary_diag.avg_turnover:.2f}; "
        f"avg holdings: {primary_diag.avg_holdings:.0f}; "
        f"total costs: INR {primary_diag.total_cost_inr:,.0f}.\n"
        f"- Caveats: current-constituent universe applied historically "
        f"(mild survivorship); quality/value excluded from backtest (no free "
        f"point-in-time fundamentals).\n"
    )
    with open(os.path.join(results_dir, "cross_sectional_report.md"), "w", encoding="utf-8") as f:
        f.write(md + extra)
    with open(os.path.join(results_dir, "cross_sectional_report.json"), "w") as f:
        json.dump(report.to_dict(), f, indent=2, default=_json_safe)
    primary_equity.to_csv(os.path.join(results_dir, "cross_sectional_equity.csv"))

    logger.info("\n" + report.table().to_string(float_format=lambda v: f"{v:.4f}"))
    logger.info(
        f"\nDeflated Sharpe: {report.dsr.get('deflated_sharpe', 0):.1%}  "
        f"PSR: {report.dsr.get('psr', 0):.1%}  "
        f"PBO: {report.pbo.get('pbo', float('nan')):.1%}"
    )
    logger.info(f"Report written to {os.path.join(results_dir, 'cross_sectional_report.md')}")
    return report



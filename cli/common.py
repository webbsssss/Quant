"""CLI pipeline stage: trading-system command implementations."""
import json
import logging
import os

import numpy as np
import pandas as pd

from cli import BASE_DIR
from src.backtesting import BacktestEngine
from src.broker_adapter import PaperBrokerAdapter, Position
from src.cross_sectional import (
    SECTOR_MAP,
    CrossSectionalConfig,
    build_close_panel,
    build_target_weights,
)
from src.execution_costs import TIER_LARGE_CAP, TIER_MID_CAP, Segment, model_for_tier
from src.feature_engineering import FeatureEngineer

logger = logging.getLogger(__name__)

def _compute_adv(price_dict):
    """Average daily traded value (INR) per symbol for the impact model.

    Uses the median of Close * Volume over the available window - a robust,
    slowly-varying liquidity proxy that the square-root impact term divides
    order size against to estimate slippage.
    """
    adv = {}
    for sym, df in price_dict.items():
        if df is None or df.empty or "Volume" not in df.columns:
            continue
        turnover = (df["Close"] * df["Volume"]).replace(0, np.nan).dropna()
        if not turnover.empty:
            adv[sym] = float(turnover.median())
    return adv



def _build_engine(price_dict, initial_capital=1_000_000, sizer=None):
    """BacktestEngine wired with a realistic large-cap market-impact cost
    model (half-spread + square-root impact) and per-symbol ADV.

    The default engine uses a flat 1 bp slippage, which materially flatters
    results. The Nifty constituents traded here are all large caps, so the
    large-cap tier (3 bp spread, 20 bp impact at full ADV participation) is
    the right default; pass real per-symbol spreads later if needed.
    """
    cost_model = model_for_tier(
        TIER_LARGE_CAP, brokerage_rate=0.0003, segment=Segment.DELIVERY
    )
    kwargs = {
        "initial_capital": initial_capital,
        "cost_model": cost_model,
        "adv_data": _compute_adv(price_dict),
    }
    if sizer is not None:
        kwargs["sizer"] = sizer
    return BacktestEngine(**kwargs)


def _load_nifty50(start_date, end_date):
    """NIFTY 50 index closes from the cached sector-indices file (or None)."""
    path = os.path.join(
        BASE_DIR,
        "data", "macro", "sector_indices.csv",
    )
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_csv(path, index_col=0, parse_dates=True)
    except Exception:
        return None
    if "NIFTY_50" not in df.columns:
        return None
    series = df["NIFTY_50"].loc[start_date:end_date].dropna()
    return series if not series.empty else None



def _json_safe(obj):
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return str(obj)



def _load_nifty50_long(start_date, end_date):
    """NIFTY 50 closes, preferring the long history file, else sector indices."""
    long_path = os.path.join(
        BASE_DIR,
        "data", "macro", "nifty50_index.csv",
    )
    if os.path.exists(long_path):
        try:
            df = pd.read_csv(long_path, index_col=0, parse_dates=True)
            if "Close" in df.columns:
                s = df["Close"].loc[start_date:end_date].dropna()
                if not s.empty:
                    return s
        except Exception:
            pass
    return _load_nifty50(start_date, end_date)


# Live/paper concentrated variant: cap the live book to the top-N names by
# score so a small account can hold the basket in whole shares. None = the full
# validated strategy. This affects ONLY the live tracker / paper trading - the
# evidence pack always runs the full strategy.
LIVE_MAX_HOLDINGS = {"midsmall": 8}



def _live_max_holdings(universe_label, override=None):
    """Resolve the live top-N cap: an explicit override wins, else the
    configured per-universe default, else None (the full strategy)."""
    if override is not None:
        return int(override)
    return LIVE_MAX_HOLDINGS.get(universe_label)


# Volatility overlay (annualised target) per universe; None = off. The December
# 2026 validation (docs/VALIDATION_2026_12.md) found that the 12% overlay lowered
# the mid/small-cap strategy's return and Sharpe in-sample, in the 2009-2018
# holdout and in the Jul-Dec 2026 forward period, so it is off there. The
# large/mid-cap setting was not re-tested and is unchanged.
PROFILE_TARGET_VOL = {"midsmall": None, "extended": 0.12}



def _strategy_profile(universe_label, max_holdings=None):
    """Canonical (universe -> symbols, cost model, config, tier) for the live
    tracker and evidence pack. Large caps use sector-neutral scoring; mid/small
    caps skip it (no sector map) and use the mid-cap cost tier.

    max_holdings (top-N cap) is applied only when passed - by the live/paper
    paths for a low-capital concentrated book. The evidence pack calls this
    without it, so the headline evidence always reflects the full strategy.
    """
    from src import config as cfg_mod
    if universe_label == "midsmall":
        syms = getattr(cfg_mod, "STOCK_UNIVERSE_MIDSMALL", [])
        tier, cost_tier, sector_neutral = TIER_MID_CAP, "mid", False
    else:
        syms = getattr(cfg_mod, "STOCK_UNIVERSE_EXTENDED", cfg_mod.STOCK_UNIVERSE)
        tier, cost_tier, sector_neutral = TIER_LARGE_CAP, "large", True
    mh = int(max_holdings) if max_holdings else None
    cfg = CrossSectionalConfig(
        w_momentum=1.0, w_lowvol=1.0, w_reversal=0.0, top_quantile=0.20,
        long_short=False, target_vol=PROFILE_TARGET_VOL.get(universe_label, 0.12),
        use_residual_momentum=True, sector_neutral=sector_neutral, max_holdings=mh,
        max_weight=(max(0.10, 1.0 / mh + 1e-9) if mh else 0.10),
    )
    cost_model = model_for_tier(tier, brokerage_rate=0.0003, segment=Segment.DELIVERY)
    return syms, cost_model, cfg, cost_tier



def _paper_state_path(live_dir):
    return os.path.join(live_dir, "paper_state.json")



def _load_paper(live_dir, initial_balance):
    """Load a persisted PaperBrokerAdapter (so positions survive between runs)."""
    adapter = PaperBrokerAdapter(initial_balance=initial_balance)
    path = _paper_state_path(live_dir)
    if os.path.exists(path):
        with open(path) as f:
            d = json.load(f)
        adapter.balance = d.get("balance", initial_balance)
        adapter.used_margin = d.get("used_margin", 0.0)
        adapter.order_counter = d.get("order_counter", 0)
        adapter.trade_history = d.get("trade_history", [])
        adapter.positions = {k: Position(**v) for k, v in d.get("positions", {}).items()}
    return adapter



def _save_paper(adapter, live_dir):
    os.makedirs(live_dir, exist_ok=True)
    d = {
        "balance": adapter.balance,
        "used_margin": adapter.used_margin,
        "order_counter": adapter.order_counter,
        "trade_history": adapter.trade_history,
        "positions": {k: vars(p) for k, p in adapter.positions.items()},
    }
    with open(_paper_state_path(live_dir), "w") as f:
        json.dump(d, f, indent=2)



def _paper_equity(adapter):
    return float(adapter.balance + sum(p.quantity * (p.last_price or p.average_price)
                                       for p in adapter.positions.values()))



def _mark_paper_to_market(adapter):
    """Refresh each open position's last_price from the latest cached close.

    The paper adapter only stamps last_price at fill time, so between trades the
    equity would be measured at cost. Re-mark against the most recent cached bar
    before any equity/profit calculation so MTM reflects actual price moves.
    Falls back to the entry price for any symbol with no cached data.
    """
    engineer = FeatureEngineer()
    for pos in adapter.positions.values():
        df = engineer.load_stock_data(pos.symbol)
        if df is None or df.empty or "Close" not in df.columns:
            continue
        last = float(df["Close"].iloc[-1])
        pos.last_price = last
        pos.pnl = (last - pos.average_price) * pos.quantity
        pos.mtm = last * pos.quantity
    return adapter



def _latest_target_weights(universe_label, max_holdings=None):
    """Point-in-time target weights as of the latest cached data, plus a price map."""
    syms, _, cfg, _ = _strategy_profile(universe_label, max_holdings=max_holdings)
    engineer = FeatureEngineer()
    price_dict = {s: engineer.load_stock_data(s) for s in syms}
    price_dict = {s: d for s, d in price_dict.items() if d is not None and not d.empty}
    if len(price_dict) < 20:
        return None, None, None
    close = build_close_panel(price_dict)
    asof = pd.Timestamp(close.index.max())
    base = BASE_DIR
    mpath = os.path.join(base, "data", "macro", "nifty50_index.csv")
    market_close = (pd.read_csv(mpath, index_col=0, parse_dates=True)["Close"]
                    if os.path.exists(mpath) else None)
    market_rets = (market_close.reindex(close.index).ffill().pct_change()
                   if (cfg.use_residual_momentum and market_close is not None)
                   else (close.pct_change().mean(axis=1) if cfg.use_residual_momentum else None))
    tw = build_target_weights(close, [asof], cfg, market_rets=market_rets,
                              sector_map=(SECTOR_MAP if cfg.sector_neutral else None))
    if tw.empty:
        return None, None, asof
    weights = tw.loc[asof][tw.loc[asof].abs() > 1e-9]
    price_map = {s: float(close[s].loc[:asof].iloc[-1]) for s in close.columns}
    return weights, price_map, asof



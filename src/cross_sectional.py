"""
Cross-sectional factor strategy for Indian equities.

Instead of forecasting each stock's absolute return (which the ML pipeline
showed is near-impossible at a daily horizon), this ranks stocks against each
other every month and holds the top of the ranking. The factors used are the
ones that are both well documented in Indian equities AND computable from free,
point-in-time-clean price data:

  * Momentum   : 12-month return skipping the most recent month (t-252 .. t-21).
  * Low vol    : negative of trailing one-year daily-return volatility.
  * Reversal   : negative of the last month's return (optional, off by default
                 because it lifts turnover).

Quality and value are deliberately excluded from the *backtest*: the only free
source (yfinance) gives current fundamental snapshots, and applying today's
fundamentals to historical dates is look-ahead. They belong in a live overlay,
not a historical simulation.

Portfolio construction is long-only top-quantile by default (optionally a
dollar-neutral long/short), equal-weighted, monthly rebalanced, with an
optional volatility target applied causally from trailing realised vol. The
backtester drifts weights between rebalances and charges turnover through the
same market-impact + regulatory cost model used everywhere else.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .execution_costs import TIER_LARGE_CAP, MarketImpactModel, Segment, model_for_tier

logger = logging.getLogger(__name__)

TRADING_DAYS = 252


# Broad sector classification for the extended universe, used for
# sector-neutral scoring. Approximate GICS-style buckets; a stock not listed
# here falls into "OTHER".
SECTOR_MAP: Dict[str, str] = {
    # Financials (banks + NBFC + insurance)
    "HDFCBANK": "FIN", "ICICIBANK": "FIN", "KOTAKBANK": "FIN", "SBIN": "FIN",
    "AXISBANK": "FIN", "INDUSINDBK": "FIN", "PNB": "FIN", "BANKBARODA": "FIN",
    "CANBK": "FIN", "IDFCFIRSTB": "FIN", "FEDERALBNK": "FIN", "CHOLAFIN": "FIN",
    "BAJFINANCE": "FIN", "BAJAJFINSV": "FIN", "ICICIPRULI": "FIN", "ICICIGI": "FIN",
    "HDFCLIFE": "FIN", "SBILIFE": "FIN", "MUTHOOTFIN": "FIN", "LICHSGFIN": "FIN",
    "PFC": "FIN", "RECLTD": "FIN",
    # IT
    "TCS": "IT", "INFY": "IT", "HCLTECH": "IT", "WIPRO": "IT", "TECHM": "IT",
    "MPHASIS": "IT", "OFSS": "IT", "PERSISTENT": "IT", "COFORGE": "IT",
    # Autos / ancillaries
    "MARUTI": "AUTO", "M&M": "AUTO", "HEROMOTOCO": "AUTO", "EICHERMOT": "AUTO",
    "BAJAJ-AUTO": "AUTO", "TVSMOTOR": "AUTO", "ASHOKLEY": "AUTO",
    "MOTHERSON": "AUTO", "BALKRISIND": "AUTO", "MRF": "AUTO", "BOSCHLTD": "AUTO",
    # Pharma / healthcare
    "SUNPHARMA": "PHARMA", "DRREDDY": "PHARMA", "CIPLA": "PHARMA",
    "DIVISLAB": "PHARMA", "APOLLOHOSP": "PHARMA", "LUPIN": "PHARMA",
    "AUROPHARMA": "PHARMA", "BIOCON": "PHARMA", "TORNTPHARM": "PHARMA",
    "ALKEM": "PHARMA",
    # Consumer staples
    "HINDUNILVR": "FMCG", "NESTLEIND": "FMCG", "BRITANNIA": "FMCG",
    "TATACONSUM": "FMCG", "DABUR": "FMCG", "MARICO": "FMCG", "COLPAL": "FMCG",
    "UBL": "FMCG", "GODREJCP": "FMCG",
    # Consumer discretionary
    "TITAN": "DISC", "DMART": "DISC", "TRENT": "DISC", "PAGEIND": "DISC",
    "INDHOTEL": "DISC",
    # Metals & mining
    "TATASTEEL": "METAL", "JSWSTEEL": "METAL", "HINDALCO": "METAL",
    "VEDL": "METAL", "COALINDIA": "METAL", "JINDALSTEL": "METAL",
    "SAIL": "METAL", "NMDC": "METAL",
    # Energy / utilities
    "RELIANCE": "ENERGY", "NTPC": "ENERGY", "POWERGRID": "ENERGY",
    "ONGC": "ENERGY", "BPCL": "ENERGY", "IOC": "ENERGY", "GAIL": "ENERGY",
    "PETRONET": "ENERGY", "TATAPOWER": "ENERGY", "TORNTPOWER": "ENERGY",
    # Industrials / capital goods
    "LT": "INDU", "BEL": "INDU", "HAL": "INDU", "SIEMENS": "INDU", "ABB": "INDU",
    "HAVELLS": "INDU", "VOLTAS": "INDU", "BHEL": "INDU", "CUMMINSIND": "INDU",
    # Materials / chemicals / cement / paints
    "ULTRACEMCO": "MATL", "GRASIM": "MATL", "SHREECEM": "MATL", "ACC": "MATL",
    "AMBUJACEM": "MATL", "SRF": "MATL", "UPL": "MATL", "PIIND": "MATL",
    "DEEPAKNTR": "MATL", "AARTIIND": "MATL", "PIDILITIND": "MATL",
    "ASIANPAINT": "MATL", "BERGEPAINT": "MATL",
    # Telecom
    "BHARTIARTL": "TELCO", "INDUSTOWER": "TELCO",
    # Realty
    "DLF": "REALTY", "GODREJPROP": "REALTY", "OBEROIRLTY": "REALTY",
    # Transport / logistics
    "ADANIPORTS": "TRANSPORT", "CONCOR": "TRANSPORT", "IRCTC": "TRANSPORT",
}


# ------------------------------------------------------------------ #
# Configuration
# ------------------------------------------------------------------ #

@dataclass
class CrossSectionalConfig:
    # Factor weights (set to 0 to disable a factor).
    w_momentum: float = 1.0
    w_lowvol: float = 1.0
    w_reversal: float = 0.0
    # Soft news-sentiment overlay. Applied as an additive z-score tilt over
    # names that have a point-in-time score; names without one stay neutral,
    # so enabling this never drops names or alters history where no sentiment
    # was captured.
    w_sentiment: float = 0.0

    # Use market-model residual (idiosyncratic) momentum instead of raw
    # total-return momentum. Strips out beta/sector drift so the signal is
    # closer to genuine selection rather than a market tilt.
    use_residual_momentum: bool = False
    # Demean composite scores within sector before ranking, removing sector bets.
    sector_neutral: bool = False
    resid_min_obs: int = 120

    # Momentum: skip the most recent `mom_skip` rows, look back `mom_lookback`.
    mom_skip: int = 21
    mom_lookback: int = 252
    # Low-vol / reversal windows (trading rows).
    vol_window: int = 252
    rev_window: int = 21

    # Portfolio.
    top_quantile: float = 0.20      # hold the top 20% of ranked names
    # Hard cap on the number of long names (top-N by score). None = no cap
    # (the canonical strategy). Used for low-capital / concentrated variants:
    # fewer, equally weighted names cost far less to hold in whole shares, at
    # the cost of higher concentration and variance. Pair with
    # max_weight >= 1/max_holdings to stay fully invested.
    max_holdings: Optional[int] = None
    long_short: bool = False        # long-only by default
    max_weight: float = 0.10        # per-name cap (gross)
    rebalance: str = "ME"           # month-end rebalances

    # Intra-book weighting of the selected names:
    #   "equal"       - equal-weight (default; preserves the canonical strategy)
    #   "inverse_vol" - risk-parity-lite: weight ~ 1/trailing-vol, capped and
    #                   renormalised. Uses only data up to each rebalance (causal).
    #   "score"       - proportional to composite score (tilts into the signal).
    #   "hrp"         - Hierarchical Risk Parity (Lopez de Prado) on the longs'
    #                   trailing-return covariance (causal); capped and renormalised.
    weighting: str = "equal"

    # Turnover control: per-name no-trade band (as a fraction of equity). At a
    # rebalance, a name whose target vs current (drifted) weight differs by less
    # than this is left untraded, cutting churn/costs on slow-moving signals.
    # 0.0 disables (default; preserves the canonical strategy).
    no_trade_band: float = 0.0

    # Volatility targeting (None disables).
    target_vol: Optional[float] = 0.12
    vol_est_window: int = 63        # ~3 months of strategy returns
    vt_min: float = 0.30
    vt_max: float = 1.50

    # Minimum names with a complete factor row required to trade a rebalance.
    min_names: int = 10
    # Winsorisation bound for cross-sectional z-scores.
    winsor: float = 3.0


# ------------------------------------------------------------------ #
# Panel construction
# ------------------------------------------------------------------ #

def build_close_panel(price_dict: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Date x symbol panel of adjusted closes from a dict of OHLCV frames."""
    cols = {}
    for sym, df in price_dict.items():
        if df is None or df.empty or "Close" not in df.columns:
            continue
        cols[sym] = df["Close"].astype(float)
    if not cols:
        return pd.DataFrame()
    panel = pd.DataFrame(cols).sort_index()
    panel = panel[~panel.index.duplicated(keep="last")]
    return panel


def compute_adv(price_dict: Dict[str, pd.DataFrame]) -> Dict[str, float]:
    """Median daily traded value (INR) per symbol for the impact model."""
    adv = {}
    for sym, df in price_dict.items():
        if df is None or df.empty or "Volume" not in df.columns:
            continue
        turnover = (df["Close"] * df["Volume"]).replace(0, np.nan).dropna()
        if not turnover.empty:
            adv[sym] = float(turnover.median())
    return adv


# ------------------------------------------------------------------ #
# Factor scoring
# ------------------------------------------------------------------ #

def _winsorized_zscore(raw: pd.Series, bound: float = 3.0) -> pd.Series:
    """Cross-sectional z-score with winsorisation; NaNs preserved."""
    s = raw.astype(float)
    valid = s.dropna()
    if valid.size < 2:
        return pd.Series(np.nan, index=s.index)
    mu, sd = valid.mean(), valid.std(ddof=0)
    if sd == 0 or not np.isfinite(sd):
        return pd.Series(np.nan, index=s.index)
    z = (s - mu) / sd
    return z.clip(-bound, bound)


def _residual_momentum(rets: pd.DataFrame, market_rets: pd.Series,
                       skip: int, lookback: int, min_obs: int = 120) -> pd.Series:
    """Market-model residual momentum (information-ratio form) over t-skip-lookback..t-skip.

    For each stock, beta and alpha against the market are estimated on the
    momentum window, and the score is mean(residual)/std(residual). This
    isolates the idiosyncratic part of momentum from broad-market drift.
    """
    end = -skip if skip > 0 else len(rets)
    win = rets.iloc[end - lookback:end]
    m = market_rets.reindex(win.index)
    keep = m.notna()
    win, m = win.loc[keep], m.loc[keep]
    if len(win) < min_obs:
        return pd.Series(np.nan, index=rets.columns)

    var_m = float(m.var(ddof=0))
    if not np.isfinite(var_m) or var_m <= 0:
        return pd.Series(np.nan, index=rets.columns)

    m_mean = float(m.mean())
    # Market beta from the centred covariance.
    cov = win.sub(win.mean()).mul((m - m_mean), axis=0).sum() / len(win)
    beta = cov / var_m
    # Residual = return minus the beta*market component. We deliberately do
    # NOT subtract an intercept: the residual mean then equals the stock's
    # idiosyncratic drift (its alpha), which is exactly the signal we want.
    # Subtracting an in-sample alpha would force every residual mean to ~0.
    pred = pd.DataFrame(np.outer(m.values, beta.values),
                        index=win.index, columns=win.columns)
    resid = win - pred
    sd = resid.std(ddof=0)
    score = resid.mean() / sd.replace(0, np.nan)
    # Require enough valid observations per stock.
    score[win.notna().sum() < min_obs] = np.nan
    return score


def composite_score(close: pd.DataFrame, asof: pd.Timestamp,
                    cfg: CrossSectionalConfig,
                    market_rets: Optional[pd.Series] = None,
                    sector_map: Optional[Dict[str, str]] = None,
                    sentiment_scores: Optional[pd.Series] = None) -> pd.Series:
    """Composite cross-sectional score for all symbols as of `asof`.

    Only data up to and including `asof` is used. Names missing any active
    factor are dropped, so the surviving scores are directly comparable.
    """
    hist = close.loc[:asof]
    if hist.shape[0] < cfg.mom_skip + cfg.mom_lookback + 5:
        return pd.Series(dtype=float)

    rets = hist.pct_change(fill_method=None)
    raw_factors: Dict[str, pd.Series] = {}

    if cfg.w_momentum != 0:
        if cfg.use_residual_momentum and market_rets is not None:
            raw_factors["momentum"] = _residual_momentum(
                rets, market_rets, cfg.mom_skip, cfg.mom_lookback, cfg.resid_min_obs
            )
        else:
            recent = hist.shift(cfg.mom_skip).iloc[-1]
            base = hist.shift(cfg.mom_skip + cfg.mom_lookback).iloc[-1]
            raw_factors["momentum"] = recent / base - 1.0

    if cfg.w_lowvol != 0:
        vol = rets.iloc[-cfg.vol_window:].std(ddof=0)
        raw_factors["lowvol"] = -vol

    if cfg.w_reversal != 0:
        rev = hist.iloc[-1] / hist.shift(cfg.rev_window).iloc[-1] - 1.0
        raw_factors["reversal"] = -rev

    weights = {"momentum": cfg.w_momentum, "lowvol": cfg.w_lowvol,
               "reversal": cfg.w_reversal}

    comp = None
    for name, raw in raw_factors.items():
        z = _winsorized_zscore(raw, cfg.winsor) * weights[name]
        comp = z if comp is None else comp + z   # NaN propagates -> needs all factors
    if comp is None:
        return pd.Series(dtype=float)
    comp = comp.dropna()

    # Soft sentiment overlay: tilt by sentiment z-score among names that have a
    # point-in-time score; names without one stay neutral (0). This never drops
    # names, so it has no effect over history where no sentiment was captured.
    if cfg.w_sentiment != 0 and sentiment_scores is not None and not comp.empty:
        raw_sent = sentiment_scores.reindex(comp.index)
        if raw_sent.notna().sum() >= 2:
            z_sent = _winsorized_zscore(raw_sent, cfg.winsor).fillna(0.0)
            comp = comp + cfg.w_sentiment * z_sent

    if cfg.sector_neutral and sector_map and not comp.empty:
        sectors = pd.Series({s: sector_map.get(s, "OTHER") for s in comp.index})
        comp = comp - comp.groupby(sectors).transform("mean")

    return comp.dropna()


def _cap_and_renormalize(w: pd.Series, cap: float, n_iter: int = 8) -> pd.Series:
    """Long-only weights summing to 1 with each <= cap, via simple water-filling.

    Excess above the cap is redistributed proportionally to the still-uncapped
    names, repeated until it converges. If the cap is infeasible (cap * n <= 1,
    i.e. it cannot sum to 1), returns the best-effort capped vector.
    """
    w = w.clip(lower=0.0)
    total = float(w.sum())
    if total <= 0:
        return pd.Series(1.0 / len(w), index=w.index)
    w = w / total
    if cap is None or cap <= 0 or cap * len(w) <= 1.0:
        return w.clip(upper=cap) if (cap and cap > 0) else w
    for _ in range(n_iter):
        over = w > cap + 1e-12
        if not over.any():
            break
        excess = float((w[over] - cap).sum())
        w[over] = cap
        under = ~over
        under_sum = float(w[under].sum())
        if under_sum <= 0:
            break
        w[under] = w[under] + excess * (w[under] / under_sum)
    return w


def _quasi_diag(link: np.ndarray) -> list:
    """Leaf order from a linkage matrix (Lopez de Prado quasi-diagonalisation)."""
    link = link.astype(int)
    sort_ix = pd.Series([link[-1, 0], link[-1, 1]])
    n_items = link[-1, 3]
    while sort_ix.max() >= n_items:
        sort_ix.index = range(0, sort_ix.shape[0] * 2, 2)
        clusters = sort_ix[sort_ix >= n_items]
        i = clusters.index
        j = clusters.values - n_items
        sort_ix[i] = link[j, 0]
        right = pd.Series(link[j, 1], index=i + 1)
        sort_ix = pd.concat([sort_ix, right]).sort_index()
        sort_ix.index = range(sort_ix.shape[0])
    return sort_ix.tolist()


def _ivp(cov: pd.DataFrame, items: list) -> np.ndarray:
    iv = 1.0 / np.diag(cov.loc[items, items].values)
    return iv / iv.sum()


def _cluster_var(cov: pd.DataFrame, items: list) -> float:
    w = _ivp(cov, items).reshape(-1, 1)
    sub = cov.loc[items, items].values
    return float((w.T @ sub @ w)[0, 0])


def _hrp_bisect(cov: pd.DataFrame, ordered: list) -> pd.Series:
    """Recursive bisection: split the quasi-diagonal order, allocate by inverse
    cluster variance (lower-variance cluster gets more weight)."""
    w = pd.Series(1.0, index=ordered, dtype=float)
    clusters = [ordered]
    while clusters:
        clusters = [half for c in clusters if len(c) > 1
                    for half in (c[:len(c) // 2], c[len(c) // 2:])]
        for i in range(0, len(clusters), 2):
            c0, c1 = clusters[i], clusters[i + 1]
            v0, v1 = _cluster_var(cov, c0), _cluster_var(cov, c1)
            alpha = 1.0 - v0 / (v0 + v1) if (v0 + v1) > 0 else 0.5
            w[c0] *= alpha
            w[c1] *= 1.0 - alpha
    return w


def _hrp_weights(returns: pd.DataFrame) -> pd.Series:
    """Hierarchical Risk Parity weights (Lopez de Prado, 2016) over `returns`
    (dates x names): cluster names by correlation distance, then allocate by
    recursive bisection of inverse variance - no covariance inversion required.
    """
    import scipy.cluster.hierarchy as sch
    from scipy.spatial.distance import squareform
    cov = returns.cov()
    corr = returns.corr()
    names = list(cov.columns)
    if len(names) < 2:
        return pd.Series(1.0, index=names)
    dist = np.sqrt(np.clip((1.0 - corr.values) / 2.0, 0.0, None))
    np.fill_diagonal(dist, 0.0)
    link = sch.linkage(squareform(dist, checks=False), method="single")
    ordered = [names[i] for i in _quasi_diag(link)]
    return _hrp_bisect(cov, ordered).reindex(names)


def _long_weights(longs: pd.Series, close: pd.DataFrame, asof: pd.Timestamp,
                  cfg: CrossSectionalConfig) -> pd.Series:
    """Causal per-name weights over the selected `longs` (index=symbols, sum=1).

    Only data up to and including `asof` is used, so weights are leakage-free.
    """
    n = len(longs)
    if cfg.weighting == "inverse_vol":
        rets = close.loc[:asof].pct_change(fill_method=None)
        vol = rets.iloc[-cfg.vol_window:].std(ddof=0).reindex(longs.index)
        inv = (1.0 / vol).replace([np.inf, -np.inf], np.nan)
        if inv.notna().sum() == 0:
            return pd.Series(1.0 / n, index=longs.index)
        inv = inv.fillna(inv.median())
        return _cap_and_renormalize(inv, cfg.max_weight)
    if cfg.weighting == "score":
        # Shift so the weakest selected name gets ~zero weight; tilt into signal.
        s = longs - longs.min()
        if float(s.sum()) <= 0:
            return pd.Series(1.0 / n, index=longs.index)
        return _cap_and_renormalize(s, cfg.max_weight)
    if cfg.weighting == "hrp":
        rets = close.loc[:asof].pct_change(fill_method=None).iloc[-cfg.vol_window:]
        rets = rets.reindex(columns=longs.index).dropna(axis=1, how="any")
        if rets.shape[1] < 2:
            return pd.Series(1.0 / n, index=longs.index)
        w = _hrp_weights(rets).reindex(longs.index).fillna(0.0)
        if float(w.sum()) <= 0:
            return pd.Series(1.0 / n, index=longs.index)
        return _cap_and_renormalize(w, cfg.max_weight)
    # "equal" (default): exact 1/k, preserving the canonical strategy.
    return pd.Series(1.0 / n, index=longs.index)


def build_target_weights(close: pd.DataFrame, rebalance_dates: List[pd.Timestamp],
                        cfg: CrossSectionalConfig,
                        market_rets: Optional[pd.Series] = None,
                        sector_map: Optional[Dict[str, str]] = None,
                        sentiment_fn=None, eligibility_fn=None) -> pd.DataFrame:
    """Target portfolio weights at each rebalance date (rows=dates, cols=symbols).

    `sentiment_fn`, if given, is called as sentiment_fn(asof) -> Series(symbol->score)
    to supply a point-in-time sentiment tilt at each rebalance.
    `eligibility_fn`, if given, is called as eligibility_fn(asof) -> set(symbols)
    to restrict the universe to point-in-time index members (reduces
    survivorship); names outside the set are dropped before ranking.
    """
    rows: Dict[pd.Timestamp, pd.Series] = {}
    for t in rebalance_dates:
        sent = sentiment_fn(t) if (sentiment_fn is not None and cfg.w_sentiment != 0) else None
        comp = composite_score(close, t, cfg, market_rets=market_rets,
                               sector_map=sector_map, sentiment_scores=sent)
        if eligibility_fn is not None:
            elig = eligibility_fn(t)
            if elig:
                comp = comp[comp.index.isin(elig)]
        if comp.size < cfg.min_names:
            continue
        k = max(1, int(round(cfg.top_quantile * comp.size)))
        if cfg.max_holdings is not None:
            k = max(1, min(k, int(cfg.max_holdings)))
        ordered = comp.sort_values(ascending=False)
        longs = ordered.head(k)

        w = pd.Series(0.0, index=close.columns)
        lw = _long_weights(longs, close, t, cfg)
        if cfg.long_short:
            shorts = ordered.tail(k)
            w[lw.index] = 0.5 * lw.values
            w[shorts.index] = -0.5 / len(shorts)
        else:
            w[lw.index] = lw.values

        # The cap is already enforced by _long_weights for the non-equal schemes;
        # for "equal" we keep the original clip so the baseline is bit-identical.
        if cfg.weighting == "equal":
            w = w.clip(-cfg.max_weight, cfg.max_weight)
        rows[t] = w

    if not rows:
        return pd.DataFrame(columns=close.columns)
    return pd.DataFrame(rows).T.reindex(columns=close.columns).fillna(0.0)


# ------------------------------------------------------------------ #
# Weight-based, turnover-aware backtester
# ------------------------------------------------------------------ #

@dataclass
class PortfolioResult:
    equity: pd.Series
    turnover: pd.Series
    avg_turnover: float = 0.0
    avg_holdings: float = 0.0
    total_cost_inr: float = 0.0
    rebalances: int = 0


def backtest_weights(
    close_eval: pd.DataFrame,
    target_weights: pd.DataFrame,
    adv: Dict[str, float],
    cfg: CrossSectionalConfig,
    cost_model: Optional[MarketImpactModel] = None,
    rf_annual: float = 0.065,
    initial_capital: float = 1_000_000,
) -> PortfolioResult:
    """Simulate a monthly-rebalanced weight portfolio over `close_eval`.

    Weights are decided from the close of each rebalance date and take effect
    the following day (no same-bar look-ahead). Between rebalances they drift
    with prices; uninvested capital earns the risk-free rate. Turnover at each
    rebalance is charged through the market-impact + regulatory cost model.
    """
    if cost_model is None:
        cost_model = model_for_tier(TIER_LARGE_CAP, brokerage_rate=0.0003,
                                    segment=Segment.DELIVERY)

    syms = list(close_eval.columns)
    rets = close_eval.pct_change(fill_method=None).fillna(0.0)
    dates = close_eval.index
    rf_d = rf_annual / TRADING_DAYS

    tw = target_weights.reindex(columns=syms).fillna(0.0)
    rebal_dates = [d for d in tw.index if d in set(dates)]
    rebal_lookup = {d: tw.loc[d] for d in rebal_dates}

    equity = pd.Series(index=dates, dtype=float)
    turnover = pd.Series(0.0, index=dates, dtype=float)
    w = pd.Series(0.0, index=syms)          # current weights as fraction of equity
    eq = float(initial_capital)
    total_cost = 0.0
    holdings_counts: List[int] = []

    for i, t in enumerate(dates):
        if i > 0:
            r = rets.loc[t]
            invested = float(w.sum())
            port_ret = float((w * r).sum()) + (1.0 - invested) * rf_d
            eq *= (1.0 + port_ret)
            denom = 1.0 + port_ret
            if denom != 0:
                w = (w * (1.0 + r)) / denom   # drift, as fraction of new equity

        # Rebalance using weights decided from this date's close.
        if t in rebal_lookup:
            target = rebal_lookup[t].copy()

            if cfg.target_vol:
                eq_hist = equity.loc[:t].dropna()
                eq_ret = eq_hist.pct_change().dropna()
                if len(eq_ret) >= cfg.vol_est_window:
                    rv = eq_ret.iloc[-cfg.vol_est_window:].std(ddof=1) * math.sqrt(TRADING_DAYS)
                    if rv > 0:
                        k = min(max(cfg.target_vol / rv, cfg.vt_min), cfg.vt_max)
                        target = target * k

            # No-trade band: leave sub-threshold adjustments untraded so a
            # slow-moving signal doesn't churn the book (and pay costs) for tiny
            # weight drifts. Names crossing the band still move fully to target.
            if cfg.no_trade_band and cfg.no_trade_band > 0:
                within = (target - w).abs() < cfg.no_trade_band
                target = target.where(~within, w)

            trade = (target - w).abs()
            turn = float(trade.sum())
            cost_inr = 0.0
            for s in syms:
                d = float(trade[s])
                if d > 0:
                    notional = d * eq
                    cost_inr += cost_model.estimate_cost_inr(
                        notional, adv.get(s, 0.0), is_buy=(target[s] >= w[s])
                    )
            if eq > 0:
                eq *= (1.0 - cost_inr / eq)
            total_cost += cost_inr
            turnover.loc[t] = turn
            w = target
            holdings_counts.append(int((target.abs() > 1e-9).sum()))

        equity.loc[t] = eq

    equity = equity.ffill()
    realized_turn = turnover[turnover > 0]
    return PortfolioResult(
        equity=equity,
        turnover=turnover,
        avg_turnover=float(realized_turn.mean()) if not realized_turn.empty else 0.0,
        avg_holdings=float(np.mean(holdings_counts)) if holdings_counts else 0.0,
        total_cost_inr=float(total_cost),
        rebalances=len(holdings_counts),
    )


def rebalance_dates(index: pd.DatetimeIndex, freq: str = "ME") -> List[pd.Timestamp]:
    """Last available trading day on or before each period end in `index`."""
    s = pd.Series(index, index=index)
    grouped = s.resample(freq).last().dropna()
    return list(grouped.values.astype("datetime64[ns]"))


def run_cross_sectional(
    price_dict: Dict[str, pd.DataFrame],
    start_date,
    end_date,
    cfg: Optional[CrossSectionalConfig] = None,
    rf_annual: float = 0.065,
    initial_capital: float = 1_000_000,
    market_close: Optional[pd.Series] = None,
    sector_map: Optional[Dict[str, str]] = None,
    sentiment_dir: Optional[str] = None,
    cost_model: Optional[MarketImpactModel] = None,
    membership: Optional[dict] = None,
) -> PortfolioResult:
    """End-to-end: build weights from full history, backtest over [start, end]."""
    cfg = cfg or CrossSectionalConfig()
    close = build_close_panel(price_dict)
    if close.empty:
        raise ValueError("Empty price panel.")
    adv = compute_adv(price_dict)

    eval_close = close.loc[start_date:end_date]
    if eval_close.shape[0] < 30:
        raise ValueError("Evaluation window too short.")

    # Market returns for residual momentum (use an equal-weight proxy of the
    # panel if no explicit market series is supplied).
    if cfg.use_residual_momentum:
        if market_close is not None:
            market_rets = market_close.reindex(close.index).ffill().pct_change()
        else:
            market_rets = close.pct_change().mean(axis=1)
    else:
        market_rets = None
    if sector_map is None and cfg.sector_neutral:
        sector_map = SECTOR_MAP

    # Optional point-in-time sentiment provider.
    sentiment_fn = None
    if cfg.w_sentiment != 0 and sentiment_dir:
        from .news_sentiment import sentiment_scores_asof
        symbols = list(close.columns)
        sentiment_fn = lambda asof: sentiment_scores_asof(sentiment_dir, symbols, asof)

    rebals = [pd.Timestamp(d) for d in rebalance_dates(eval_close.index, cfg.rebalance)]
    elig_fn = None
    if membership:
        from .pit_universe import eligibility_fn as _pit_eligibility
        elig_fn = _pit_eligibility(membership)
    target_weights = build_target_weights(
        close, rebals, cfg, market_rets=market_rets, sector_map=sector_map,
        sentiment_fn=sentiment_fn, eligibility_fn=elig_fn,
    )
    if target_weights.empty:
        raise ValueError("No tradeable rebalances (insufficient history/names).")

    if cost_model is None:
        cost_model = model_for_tier(TIER_LARGE_CAP, brokerage_rate=0.0003,
                                    segment=Segment.DELIVERY)
    return backtest_weights(eval_close, target_weights, adv, cfg,
                            cost_model=cost_model, rf_annual=rf_annual,
                            initial_capital=initial_capital)



# ------------------------------------------------------------------ #
# Factor-config ensemble (robustness / lower PBO)
# ------------------------------------------------------------------ #

def build_ensemble_target_weights(
    close: pd.DataFrame,
    rebalance_dates: List[pd.Timestamp],
    configs: List[CrossSectionalConfig],
    market_rets: Optional[pd.Series] = None,
    sector_map: Optional[Dict[str, str]] = None,
    sentiment_fn=None,
) -> pd.DataFrame:
    """Equal-weighted average of several configs' target weights (causal).

    Averaging across member configs (e.g. a range of top-quantiles) removes the
    dependence on any single hyperparameter choice - exactly the in-sample
    selection that PBO penalises - for a small cost in peak in-sample Sharpe.
    Each member is built with the same leakage-free machinery as the single
    strategy, so the blended book inherits the no-look-ahead guarantee.
    """
    frames = []
    for c in configs:
        tw = build_target_weights(close, rebalance_dates, c, market_rets=market_rets,
                                  sector_map=sector_map, sentiment_fn=sentiment_fn)
        if not tw.empty:
            frames.append(tw.reindex(columns=close.columns).fillna(0.0))
    if not frames:
        return pd.DataFrame(columns=close.columns)
    all_dates = sorted(set().union(*[set(f.index) for f in frames]))
    stacked = [f.reindex(index=all_dates).fillna(0.0) for f in frames]
    avg = sum(stacked) / float(len(stacked))
    return avg


def run_cross_sectional_ensemble(
    price_dict: Dict[str, pd.DataFrame],
    start_date,
    end_date,
    base_cfg: Optional[CrossSectionalConfig] = None,
    member_quantiles=(0.10, 0.15, 0.20, 0.25, 0.30),
    rf_annual: float = 0.065,
    initial_capital: float = 1_000_000,
    market_close: Optional[pd.Series] = None,
    sector_map: Optional[Dict[str, str]] = None,
    sentiment_dir: Optional[str] = None,
    cost_model: Optional[MarketImpactModel] = None,
) -> PortfolioResult:
    """End-to-end ensemble: average target weights across `member_quantiles`
    (all other settings inherited from `base_cfg`), then backtest the blended
    book over [start, end]. Vol-targeting and the no-trade band from `base_cfg`
    apply to the blended book, so the ensemble is risk-managed as a whole.
    """
    base_cfg = base_cfg or CrossSectionalConfig()
    close = build_close_panel(price_dict)
    if close.empty:
        raise ValueError("Empty price panel.")
    adv = compute_adv(price_dict)

    eval_close = close.loc[start_date:end_date]
    if eval_close.shape[0] < 30:
        raise ValueError("Evaluation window too short.")

    if base_cfg.use_residual_momentum:
        if market_close is not None:
            market_rets = market_close.reindex(close.index).ffill().pct_change()
        else:
            market_rets = close.pct_change().mean(axis=1)
    else:
        market_rets = None
    if sector_map is None and base_cfg.sector_neutral:
        sector_map = SECTOR_MAP

    sentiment_fn = None
    if base_cfg.w_sentiment != 0 and sentiment_dir:
        from .news_sentiment import sentiment_scores_asof
        symbols = list(close.columns)
        sentiment_fn = lambda asof: sentiment_scores_asof(sentiment_dir, symbols, asof)  # noqa: E731

    rebals = [pd.Timestamp(d) for d in rebalance_dates(eval_close.index, base_cfg.rebalance)]
    members = [replace(base_cfg, top_quantile=float(q)) for q in member_quantiles]
    target_weights = build_ensemble_target_weights(
        close, rebals, members, market_rets=market_rets, sector_map=sector_map,
        sentiment_fn=sentiment_fn,
    )
    if target_weights.empty:
        raise ValueError("No tradeable rebalances for the ensemble.")

    if cost_model is None:
        cost_model = model_for_tier(TIER_LARGE_CAP, brokerage_rate=0.0003,
                                    segment=Segment.DELIVERY)
    return backtest_weights(eval_close, target_weights, adv, base_cfg,
                            cost_model=cost_model, rf_annual=rf_annual,
                            initial_capital=initial_capital)

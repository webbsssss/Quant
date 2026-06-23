"""
Fundamental data integration for Indian equities.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Graceful import of yfinance
try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False
    logger.warning("yfinance not available. Fundamental features disabled.")

# ------------------------------------------------------------------ #
# Data Structures
# ------------------------------------------------------------------ #

@dataclass
class FundamentalSnapshot:
    """Single-point fundamental metrics for a stock."""
    
    symbol: str
    date: Optional[str]
    
    # Valuation
    pe_trailing: Optional[float] = None
    pe_forward: Optional[float] = None
    pb_ratio: Optional[float] = None
    ps_ratio: Optional[float] = None
    ev_ebitda: Optional[float] = None
    
    # Profitability
    roe: Optional[float] = None
    roa: Optional[float] = None
    roic: Optional[float] = None
    gross_margin: Optional[float] = None
    operating_margin: Optional[float] = None
    net_margin: Optional[float] = None
    
    # Growth (trailing 12m vs prior 12m)
    revenue_growth: Optional[float] = None
    earnings_growth: Optional[float] = None
    fcf_growth: Optional[float] = None
    
    # Financial Health
    debt_to_equity: Optional[float] = None
    current_ratio: Optional[float] = None
    interest_coverage: Optional[float] = None
    
    # Cash Flow
    fcf_yield: Optional[float] = None
    ocf_yield: Optional[float] = None
    capex_ratio: Optional[float] = None
    
    # Quality
    accruals_ratio: Optional[float] = None
    asset_turnover: Optional[float] = None
    inventory_turnover: Optional[float] = None
    
    # Dividend
    dividend_yield: Optional[float] = None
    payout_ratio: Optional[float] = None
    
    # Size
    market_cap: Optional[float] = None
    enterprise_value: Optional[float] = None
    
    def to_dict(self) -> Dict[str, Optional[float]]:
        return {
            "pe_trailing": self.pe_trailing,
            "pe_forward": self.pe_forward,
            "pb_ratio": self.pb_ratio,
            "ps_ratio": self.ps_ratio,
            "ev_ebitda": self.ev_ebitda,
            "roe": self.roe,
            "roa": self.roa,
            "roic": self.roic,
            "gross_margin": self.gross_margin,
            "operating_margin": self.operating_margin,
            "net_margin": self.net_margin,
            "revenue_growth": self.revenue_growth,
            "earnings_growth": self.earnings_growth,
            "fcf_growth": self.fcf_growth,
            "debt_to_equity": self.debt_to_equity,
            "current_ratio": self.current_ratio,
            "interest_coverage": self.interest_coverage,
            "fcf_yield": self.fcf_yield,
            "ocf_yield": self.ocf_yield,
            "capex_ratio": self.capex_ratio,
            "accruals_ratio": self.accruals_ratio,
            "asset_turnover": self.asset_turnover,
            "inventory_turnover": self.inventory_turnover,
            "dividend_yield": self.dividend_yield,
            "payout_ratio": self.payout_ratio,
            "market_cap": self.market_cap,
            "enterprise_value": self.enterprise_value,
        }

# ------------------------------------------------------------------ #
# Data Fetcher
# ------------------------------------------------------------------ #

class FundamentalDataFetcher:
    """Fetch fundamental data for Indian equities via yfinance."""
    
    def __init__(self, cache_dir: Optional[str] = None):
        self.cache_dir = cache_dir or os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "data", "fundamentals"
        )
        os.makedirs(self.cache_dir, exist_ok=True)
    
    def fetch(self, symbol: str) -> FundamentalSnapshot:
        """
        Fetch latest fundamental snapshot for a symbol.
        
        For Indian equities, yfinance tickers are:
        - RELIANCE.NS (NSE)
        - TCS.NS
        - HDFCBANK.NS
        etc.
        """
        if not YFINANCE_AVAILABLE:
            logger.warning("yfinance not available. Returning empty snapshot.")
            return FundamentalSnapshot(symbol=symbol, date=None)
        
        # Ensure .NS suffix for NSE
        ticker_str = symbol if symbol.endswith(".NS") else f"{symbol}.NS"
        
        try:
            ticker = yf.Ticker(ticker_str)
            info = ticker.info or {}
            
            # Fetch financials
            income_stmt = ticker.income_stmt
            balance_sheet = ticker.balance_sheet
            cash_flow = ticker.cashflow
            
            return self._parse_snapshot(symbol, info, income_stmt, balance_sheet, cash_flow)
            
        except Exception as e:
            logger.error(f"Failed to fetch fundamentals for {symbol}: {e}")
            return FundamentalSnapshot(symbol=symbol, date=None)
    
    def _parse_snapshot(
        self,
        symbol: str,
        info: Dict,
        income_stmt: Optional[pd.DataFrame],
        balance_sheet: Optional[pd.DataFrame],
        cash_flow: Optional[pd.DataFrame],
    ) -> FundamentalSnapshot:
        """Parse raw financial data into structured snapshot."""
        
        snap = FundamentalSnapshot(
            symbol=symbol,
            date=pd.Timestamp.now().strftime("%Y-%m-%d"),
        )
        
        # --- Valuation from info ---
        snap.pe_trailing = info.get("trailingPE")
        snap.pe_forward = info.get("forwardPE")
        snap.pb_ratio = info.get("priceToBook")
        snap.ps_ratio = info.get("priceToSalesTrailing12Months")
        snap.ev_ebitda = info.get("enterpriseToEbitda")
        snap.dividend_yield = info.get("dividendYield")
        snap.payout_ratio = info.get("payoutRatio")
        snap.market_cap = info.get("marketCap")
        snap.enterprise_value = info.get("enterpriseValue")
        
        # --- Profitability from info ---
        snap.roe = info.get("returnOnEquity")
        snap.roa = info.get("returnOnAssets")
        snap.gross_margin = info.get("grossMargins")
        snap.operating_margin = info.get("operatingMargins")
        snap.net_margin = info.get("profitMargins")
        snap.debt_to_equity = info.get("debtToEquity")
        snap.current_ratio = info.get("currentRatio")
        snap.asset_turnover = info.get("revenuePerShare")
        
        # --- Growth from financial statements ---
        if income_stmt is not None and not income_stmt.empty:
            snap = self._add_income_stmt_metrics(snap, income_stmt)
        
        if balance_sheet is not None and not balance_sheet.empty:
            snap = self._add_balance_sheet_metrics(snap, balance_sheet)
        
        if cash_flow is not None and not cash_flow.empty:
            snap = self._add_cash_flow_metrics(snap, cash_flow, income_stmt)
        
        return snap
    
    def _add_income_stmt_metrics(
        self,
        snap: FundamentalSnapshot,
        income_stmt: pd.DataFrame,
    ) -> FundamentalSnapshot:
        """Extract metrics from income statement."""
        
        try:
            # Revenue growth (TTM vs prior year)
            if "Total Revenue" in income_stmt.index:
                revenues = income_stmt.loc["Total Revenue"].dropna()
                if len(revenues) >= 2:
                    snap.revenue_growth = (revenues.iloc[0] / revenues.iloc[1]) - 1
            
            # Earnings growth
            if "Net Income" in income_stmt.index:
                earnings = income_stmt.loc["Net Income"].dropna()
                if len(earnings) >= 2:
                    snap.earnings_growth = (earnings.iloc[0] / earnings.iloc[1]) - 1
            
            # Margins (if not in info)
            if snap.gross_margin is None and "Gross Profit" in income_stmt.index:
                gross = income_stmt.loc["Gross Profit"].iloc[0]
                revenue = income_stmt.loc["Total Revenue"].iloc[0]
                snap.gross_margin = gross / revenue if revenue else None
            
            if snap.operating_margin is None and "Operating Income" in income_stmt.index:
                op_income = income_stmt.loc["Operating Income"].iloc[0]
                revenue = income_stmt.loc["Total Revenue"].iloc[0]
                snap.operating_margin = op_income / revenue if revenue else None
            
        except Exception as e:
            logger.debug(f"Income statement parsing error: {e}")
        
        return snap
    
    def _add_balance_sheet_metrics(
        self,
        snap: FundamentalSnapshot,
        balance_sheet: pd.DataFrame,
    ) -> FundamentalSnapshot:
        """Extract metrics from balance sheet."""
        
        try:
            # Current ratio
            if "Current Assets" in balance_sheet.index and "Current Liabilities" in balance_sheet.index:
                ca = balance_sheet.loc["Current Assets"].iloc[0]
                cl = balance_sheet.loc["Current Liabilities"].iloc[0]
                snap.current_ratio = ca / cl if cl else None
            
            # Interest coverage (needs income stmt, approximated)
            if snap.interest_coverage is None:
                # Will be filled if we have EBIT and Interest Expense
                pass
            
            # Inventory turnover: planned (needs COGS from the income statement).
            
        except Exception as e:
            logger.debug(f"Balance sheet parsing error: {e}")
        
        return snap
    
    def _add_cash_flow_metrics(
        self,
        snap: FundamentalSnapshot,
        cash_flow: pd.DataFrame,
        income_stmt: Optional[pd.DataFrame],
    ) -> FundamentalSnapshot:
        """Extract metrics from cash flow statement."""
        
        try:
            # Free cash flow
            if "Operating Cash Flow" in cash_flow.index and "Capital Expenditure" in cash_flow.index:
                ocf = cash_flow.loc["Operating Cash Flow"].iloc[0]
                capex = cash_flow.loc["Capital Expenditure"].iloc[0]
                fcf = ocf + capex  # capex is negative
                
                # FCF yield
                if snap.market_cap and snap.market_cap > 0:
                    snap.fcf_yield = fcf / snap.market_cap
                
                # OCF yield
                if snap.market_cap and snap.market_cap > 0:
                    snap.ocf_yield = ocf / snap.market_cap
                
                # Capex ratio
                if income_stmt is not None and "Total Revenue" in income_stmt.index:
                    revenue = income_stmt.loc["Total Revenue"].iloc[0]
                    snap.capex_ratio = abs(capex) / revenue if revenue else None
                
                # FCF growth
                fcf_series = cash_flow.loc["Operating Cash Flow"] + cash_flow.loc["Capital Expenditure"]
                fcf_series = fcf_series.dropna()
                if len(fcf_series) >= 2:
                    snap.fcf_growth = (fcf_series.iloc[0] / fcf_series.iloc[1]) - 1
                
                # Accruals ratio
                if income_stmt is not None and "Net Income" in income_stmt.index:
                    net_income = income_stmt.loc["Net Income"].iloc[0]
                    snap.accruals_ratio = (net_income - fcf) / snap.market_cap if snap.market_cap else None
            
        except Exception as e:
            logger.debug(f"Cash flow parsing error: {e}")
        
        return snap

# ------------------------------------------------------------------ #
# Feature Engineering
# ------------------------------------------------------------------ #

class FundamentalFeatureEngineer:
    """
    Engineer quant features from fundamental snapshots.
    
    Outputs features ready for ML pipeline:
    - Z-scores (cross-sectional standardization)
    - Percentile ranks
    - Quality/Value/Growth composites
    - Trend signals (improving/deteriorating)
    """
    
    def __init__(self):
        self.history: Dict[str, List[FundamentalSnapshot]] = {}
    
    def compute_features(
        self,
        snapshot: FundamentalSnapshot,
        cross_sectional_stats: Optional[Dict[str, Tuple[float, float]]] = None,
    ) -> Dict[str, float]:
        """
        Convert raw fundamental snapshot into ML-ready features.
        
        Args:
            snapshot: Fundamental data for one stock
            cross_sectional_stats: Dict of {metric: (mean, std)} for z-scoring
        """
        features = {}
        d = snapshot.to_dict()
        
        # --- Raw value features ---
        for key, value in d.items():
            if value is not None and np.isfinite(value):
                features[f"fund_{key}"] = value
        
        # --- Cross-sectional z-scores ---
        if cross_sectional_stats:
            for key, value in d.items():
                if value is not None and key in cross_sectional_stats:
                    mean, std = cross_sectional_stats[key]
                    if std and std > 0:
                        features[f"fund_{key}_zscore"] = (value - mean) / std
        
        # --- Composite scores ---
        features.update(self._quality_score(d))
        features.update(self._value_score(d))
        features.update(self._growth_score(d))
        features.update(self._health_score(d))
        
        # --- Combined QVGM ---
        q = features.get("fund_quality_score", 0)
        v = features.get("fund_value_score", 0)
        g = features.get("fund_growth_score", 0)
        h = features.get("fund_health_score", 0)
        
        features["fund_qvgm_score"] = 0.35 * q + 0.25 * v + 0.25 * g + 0.15 * h
        
        return features
    
    def _quality_score(self, d: Dict) -> Dict[str, float]:
        """Business quality composite (higher = better)."""
        score = 0
        count = 0
        
        # ROE > 15% is good
        if d.get("roe") is not None:
            score += min(d["roe"] / 0.15, 2.0)  # Cap at 2x
            count += 1
        
        # Margins
        if d.get("gross_margin") is not None:
            score += d["gross_margin"] * 2
            count += 1
        if d.get("operating_margin") is not None:
            score += d["operating_margin"] * 2
            count += 1
        
        # ROIC
        if d.get("roic") is not None:
            score += min(d["roic"] / 0.10, 2.0)
            count += 1
        
        return {"fund_quality_score": score / max(count, 1)}
    
    def _value_score(self, d: Dict) -> Dict[str, float]:
        """Value composite (higher = cheaper)."""
        score = 0
        count = 0
        
        # Lower P/E = better
        if d.get("pe_trailing") is not None and d["pe_trailing"] > 0:
            score += max(0, 1 - d["pe_trailing"] / 25)  # Invert: cheap = high score
            count += 1
        
        # Lower P/B = better
        if d.get("pb_ratio") is not None and d["pb_ratio"] > 0:
            score += max(0, 1 - d["pb_ratio"] / 3)
            count += 1
        
        # Higher FCF yield = better
        if d.get("fcf_yield") is not None:
            score += min(d["fcf_yield"] * 10, 2.0)
            count += 1
        
        # Higher dividend yield = better
        if d.get("dividend_yield") is not None:
            score += min(d["dividend_yield"] * 20, 2.0)
            count += 1
        
        return {"fund_value_score": score / max(count, 1)}
    
    def _growth_score(self, d: Dict) -> Dict[str, float]:
        """Growth momentum composite."""
        score = 0
        count = 0
        
        if d.get("revenue_growth") is not None:
            score += min(max(d["revenue_growth"], -1), 1) + 1  # Map [-1,1] to [0,2]
            count += 1
        if d.get("earnings_growth") is not None:
            score += min(max(d["earnings_growth"], -1), 1) + 1
            count += 1
        if d.get("fcf_growth") is not None:
            score += min(max(d["fcf_growth"], -1), 1) + 1
            count += 1
        
        return {"fund_growth_score": score / max(count, 1) if count > 0 else 0}
    
    def _health_score(self, d: Dict) -> Dict[str, float]:
        """Financial health composite."""
        score = 0
        count = 0
        
        # Lower debt = better
        if d.get("debt_to_equity") is not None:
            score += max(0, 1 - d["debt_to_equity"] / 100)
            count += 1
        
        # Higher current ratio = better
        if d.get("current_ratio") is not None:
            score += min(d["current_ratio"] / 2, 1.5)
            count += 1
        
        # Lower accruals = better (earnings quality)
        if d.get("accruals_ratio") is not None:
            score += max(0, 1 - abs(d["accruals_ratio"]) * 10)
            count += 1
        
        # Interest coverage
        if d.get("interest_coverage") is not None:
            score += min(d["interest_coverage"] / 5, 1.5)
            count += 1
        
        return {"fund_health_score": score / max(count, 1)}

# ------------------------------------------------------------------ #
#  Functions
# ------------------------------------------------------------------ #

def fetch_fundamental_features(symbol: str) -> Dict[str, float]:
    """
    One-shot function: fetch fundamentals and engineer features.
    
    Args:
        symbol: NSE symbol ("RELIANCE")
    
    Returns:
        Dict of fundamental features ready for ML
    """
    fetcher = FundamentalDataFetcher()
    snapshot = fetcher.fetch(symbol)
    engineer = FundamentalFeatureEngineer()
    return engineer.compute_features(snapshot)

def fetch_multiple_fundamentals(symbols: List[str]) -> pd.DataFrame:
    """
    Fetch fundamentals for multiple symbols and return as DataFrame.
    
    Args:
        symbols: List of NSE symbols
    
    Returns:
        DataFrame with one row per symbol, columns = features
    """
    fetcher = FundamentalDataFetcher()
    engineer = FundamentalFeatureEngineer()
    
    # First pass: collect all snapshots
    snapshots = {}
    for sym in symbols:
        snapshots[sym] = fetcher.fetch(sym)
    
    # Compute cross-sectional stats for z-scoring
    all_values: Dict[str, List[float]] = {}
    for snap in snapshots.values():
        for key, val in snap.to_dict().items():
            if val is not None and np.isfinite(val):
                all_values.setdefault(key, []).append(val)
    
    cross_stats = {
        key: (np.mean(vals), np.std(vals))
        for key, vals in all_values.items()
        if len(vals) > 1 and np.std(vals) > 0
    }
    
    # Second pass: compute features with z-scores
    rows = []
    for sym, snap in snapshots.items():
        features = engineer.compute_features(snap, cross_stats)
        features["symbol"] = sym
        rows.append(features)
    
    df = pd.DataFrame(rows)
    if not df.empty and "symbol" in df.columns:
        df = df.set_index("symbol")
    
    return df

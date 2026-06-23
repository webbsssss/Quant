"""
Fama-French style factor model for Indian equities.

Provides:
    - FactorBuilder: compute daily factor returns (MKT, SMB, MOM).
    - compute_factor_exposures: regress stock returns on factors.
    - compute_residual_returns: idiosyncratic return (alpha + epsilon).

The residual return is a cleaner ML target because common systematic
risk is stripped out - alpha is what remains after market/size/momentum.

Factors computed:
    MKT:  Nifty 50 excess return (market - risk-free).
    SMB:  Nifty Midcap 100 - Nifty 50 (small minus big proxy).
    MOM:  Top-decile 12-1 momentum stocks - bottom-decile (universe-based).

Note: True HML (value) requires P/B ratios which aren't freely available
daily. This implementation focuses on the most impactful factors.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ #
# Factor builder
# ------------------------------------------------------------------ #

@dataclass
class FactorBuilder:
    """
    Build daily factor returns from market index data and stock universe.

    Args:
        risk_free_rate_annual: annualised risk-free rate (default 6.5%).
        momentum_lookback:     days for 12-1 momentum (skip last 21 days).
        momentum_skip:         days to skip at end (avoid reversal).
    """
    risk_free_rate_annual: float = 0.065
    momentum_lookback: int = 252
    momentum_skip: int = 21

    def compute_mkt_factor(
        self,
        nifty50_close: pd.Series,
    ) -> pd.Series:
        """
        MKT = Nifty 50 daily return - daily risk-free rate.
        """
        rf_daily = self.risk_free_rate_annual / 252
        mkt_ret = nifty50_close.pct_change()
        return (mkt_ret - rf_daily).rename("MKT")

    def compute_smb_factor(
        self,
        nifty50_close: pd.Series,
        midcap_close: pd.Series,
    ) -> pd.Series:
        """
        SMB = Midcap return - Large-cap (Nifty 50) return.

        This is a proxy; true SMB would sort all stocks by market cap.
        """
        large_ret = nifty50_close.pct_change()
        small_ret = midcap_close.pct_change()
        return (small_ret - large_ret).rename("SMB")

    def compute_mom_factor(
        self,
        stock_returns: Dict[str, pd.Series],
        top_pct: float = 0.3,
        bottom_pct: float = 0.3,
    ) -> pd.Series:
        """
        MOM = avg return of top-momentum stocks - avg return of bottom.

        Momentum = cumulative return over [t-252, t-21] (12-1 month).
        Each day, rank stocks by momentum, go long top decile, short bottom.
        """
        if not stock_returns:
            return pd.Series(dtype=float, name="MOM")

        # Align all returns to common index
        ret_df = pd.DataFrame(stock_returns)
        if ret_df.empty:
            return pd.Series(dtype=float, name="MOM")

        # Compute rolling momentum signal
        lookback = self.momentum_lookback
        skip = self.momentum_skip

        def rolling_momentum(s):
            # Cumulative return from t-lookback to t-skip
            return s.shift(skip).rolling(lookback - skip).apply(
                lambda x: (1 + x).prod() - 1, raw=False
            )

        momentum_df = ret_df.apply(rolling_momentum)

        # Daily factor return: long top, short bottom
        mom_factor = []
        for date in ret_df.index:
            if date not in momentum_df.index:
                mom_factor.append(np.nan)
                continue

            mom_ranks = momentum_df.loc[date].dropna()
            if len(mom_ranks) < 5:
                mom_factor.append(np.nan)
                continue

            n = len(mom_ranks)
            n_top = max(1, int(n * top_pct))
            n_bot = max(1, int(n * bottom_pct))

            sorted_syms = mom_ranks.sort_values()
            bottom_syms = sorted_syms.index[:n_bot]
            top_syms = sorted_syms.index[-n_top:]

            today_ret = ret_df.loc[date]
            top_ret = today_ret[top_syms].mean()
            bot_ret = today_ret[bottom_syms].mean()

            mom_factor.append(top_ret - bot_ret)

        return pd.Series(mom_factor, index=ret_df.index, name="MOM")

    def build_factor_df(
        self,
        nifty50_close: pd.Series,
        midcap_close: Optional[pd.Series] = None,
        stock_returns: Optional[Dict[str, pd.Series]] = None,
    ) -> pd.DataFrame:
        """
        Build a DataFrame with columns [MKT, SMB, MOM].

        Missing inputs -> that factor column is NaN.
        """
        factors = {}

        # MKT
        factors["MKT"] = self.compute_mkt_factor(nifty50_close)

        # SMB
        if midcap_close is not None and len(midcap_close) > 0:
            factors["SMB"] = self.compute_smb_factor(nifty50_close, midcap_close)
        else:
            factors["SMB"] = pd.Series(np.nan, index=nifty50_close.index, name="SMB")

        # MOM
        if stock_returns:
            factors["MOM"] = self.compute_mom_factor(stock_returns)
        else:
            factors["MOM"] = pd.Series(np.nan, index=nifty50_close.index, name="MOM")

        df = pd.DataFrame(factors)
        df.index.name = "date"
        return df

# ------------------------------------------------------------------ #
# Factor exposure regression
# ------------------------------------------------------------------ #

def compute_factor_exposures(
    stock_returns: pd.Series,
    factor_df: pd.DataFrame,
    min_obs: int = 60,
) -> Dict[str, float]:
    """
    Regress stock returns on factors via OLS.

    Returns dict with keys: alpha, beta_MKT, beta_SMB, beta_MOM, r_squared.
    """
    # Handle empty factor_df
    if factor_df is None or factor_df.empty:
        return {
            "alpha": np.nan,
            "beta_MKT": np.nan,
            "beta_SMB": np.nan,
            "beta_MOM": np.nan,
            "r_squared": np.nan,
        }

    # Align data
    aligned = pd.concat([stock_returns.rename("ret"), factor_df], axis=1).dropna()
    if len(aligned) < min_obs:
        return {
            "alpha": np.nan,
            "beta_MKT": np.nan,
            "beta_SMB": np.nan,
            "beta_MOM": np.nan,
            "r_squared": np.nan,
        }

    y = aligned["ret"].values
    factor_cols = [c for c in ["MKT", "SMB", "MOM"] if c in aligned.columns]
    X = aligned[factor_cols].values
    # Add intercept
    X = np.column_stack([np.ones(len(X)), X])

    # OLS: (X'X)^-1 X'y
    try:
        betas = np.linalg.lstsq(X, y, rcond=None)[0]
    except np.linalg.LinAlgError:
        return {
            "alpha": np.nan,
            "beta_MKT": np.nan,
            "beta_SMB": np.nan,
            "beta_MOM": np.nan,
            "r_squared": np.nan,
        }

    y_pred = X @ betas
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r_sq = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    result = {"alpha": betas[0], "r_squared": r_sq}
    for i, col in enumerate(factor_cols):
        result[f"beta_{col}"] = betas[i + 1]

    # Fill missing betas with NaN
    for col in ["MKT", "SMB", "MOM"]:
        if f"beta_{col}" not in result:
            result[f"beta_{col}"] = np.nan

    return result

def compute_residual_returns(
    stock_returns: pd.Series,
    factor_df: pd.DataFrame,
    exposures: Optional[Dict[str, float]] = None,
    rolling_window: Optional[int] = None,
) -> pd.Series:
    """
    Compute residual (idiosyncratic) returns: actual - factor-explained.

    If rolling_window is set, re-estimate exposures every `rolling_window`
    days using an expanding window. Otherwise, use fixed exposures.

    Residual = r_stock - (alpha + beta_MKT * MKT + beta_SMB * SMB + beta_MOM * MOM)
    """
    # Handle empty factor_df
    if factor_df is None or factor_df.empty:
        return stock_returns.rename("residual_return")

    if exposures is None:
        exposures = compute_factor_exposures(stock_returns, factor_df)

    aligned = pd.concat([stock_returns.rename("ret"), factor_df], axis=1)

    alpha = exposures.get("alpha", 0) or 0
    b_mkt = exposures.get("beta_MKT", 0) or 0
    b_smb = exposures.get("beta_SMB", 0) or 0
    b_mom = exposures.get("beta_MOM", 0) or 0

    explained = alpha
    if "MKT" in aligned.columns:
        explained = explained + b_mkt * aligned["MKT"].fillna(0)
    if "SMB" in aligned.columns:
        explained = explained + b_smb * aligned["SMB"].fillna(0)
    if "MOM" in aligned.columns:
        explained = explained + b_mom * aligned["MOM"].fillna(0)

    residual = aligned["ret"] - explained
    return residual.rename("residual_return")

# ------------------------------------------------------------------ #
# : load factors from saved CSV or build from scratch
# ------------------------------------------------------------------ #

def load_or_build_factors(
    data_dir: str,
    stock_data: Optional[Dict[str, pd.DataFrame]] = None,
) -> pd.DataFrame:
    """
    Load factor returns from data/macro/factor_returns.csv if exists,
    otherwise build from sector indices and stock data.
    """
    factor_path = os.path.join(data_dir, "macro", "factor_returns.csv")

    if os.path.exists(factor_path):
        logger.info(f"Loading factor returns from {factor_path}")
        return pd.read_csv(factor_path, parse_dates=["date"], index_col="date")

    # Build from scratch
    logger.info("Building factor returns from index data...")

    sector_path = os.path.join(data_dir, "macro", "sector_indices.csv")
    if not os.path.exists(sector_path):
        logger.warning("No sector_indices.csv found; returning empty factor df.")
        return pd.DataFrame(columns=["MKT", "SMB", "MOM"])

    sectors = pd.read_csv(sector_path, parse_dates=["date"], index_col="date")

    # Need NIFTY_50 for MKT, and ideally NIFTY_MIDCAP_100 for SMB
    nifty50 = sectors.get("NIFTY_50")
    midcap = sectors.get("NIFTY_MIDCAP_100") if "NIFTY_MIDCAP_100" in sectors.columns else None

    # Stock returns for momentum factor
    stock_rets = {}
    if stock_data:
        for sym, df in stock_data.items():
            if "Close" in df.columns:
                stock_rets[sym] = df["Close"].pct_change()

    builder = FactorBuilder()
    factor_df = builder.build_factor_df(nifty50, midcap, stock_rets)

    # Save for future use
    os.makedirs(os.path.dirname(factor_path), exist_ok=True)
    factor_df.to_csv(factor_path)
    logger.info(f"Saved factor returns to {factor_path}")

    return factor_df

def add_residual_return_target(
    stock_df: pd.DataFrame,
    factor_df: pd.DataFrame,
    horizon: int = 20,
) -> pd.DataFrame:
    """
    Add a 'Residual_Return_<horizon>d' column to stock_df.

    This is the forward residual return after stripping out factor exposure.
    """
    if "Close" not in stock_df.columns:
        return stock_df

    data = stock_df.copy()

    # Handle empty factor_df
    if factor_df is None or factor_df.empty:
        data[f"Residual_Return_{horizon}d"] = np.nan
        data["beta_MKT"] = np.nan
        data["beta_SMB"] = np.nan
        data["beta_MOM"] = np.nan
        return data

    # Compute stock returns
    stock_ret = data["Close"].pct_change()

    # Get factor exposures (using all available history)
    exposures = compute_factor_exposures(stock_ret, factor_df)

    # Compute residual returns
    residual = compute_residual_returns(stock_ret, factor_df, exposures)

    # Forward residual return
    forward_residual = residual.shift(-horizon).rolling(horizon).sum()
    data[f"Residual_Return_{horizon}d"] = forward_residual

    # Also store factor betas as features
    data["beta_MKT"] = exposures.get("beta_MKT", np.nan)
    data["beta_SMB"] = exposures.get("beta_SMB", np.nan)
    data["beta_MOM"] = exposures.get("beta_MOM", np.nan)

    return data

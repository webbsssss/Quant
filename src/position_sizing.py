"""
Position-sizing algorithms.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ #
# Base class
# ------------------------------------------------------------------ #

@dataclass
class PositionRequest:
    """Input for a single sizing decision."""
    symbol: str
    price: float
    signal_strength: float    # typically probability in (0,1]
    win_rate: float = 0.5     # historical win rate (for Kelly)
    avg_win_pct: float = 0.02 # avg % gain on winners
    avg_loss_pct: float = 0.02  # avg % loss on losers (positive number)
    volatility_ann: float = 0.25  # annualised vol of the stock
    atr: float = 0.0          # current ATR in price units
    adv_value: float = 0.0    # average daily traded value (INR)

class BaseSizer(ABC):
    """Abstract sizer interface."""

    @abstractmethod
    def size(
        self,
        request: PositionRequest,
        portfolio_value: float,
        existing_exposure: float = 0.0,
    ) -> float:
        """
        Return the target weight for *this* position as a fraction of
        portfolio_value. The caller converts to shares.

        Args:
            request:           per-symbol info.
            portfolio_value:   current total portfolio value (INR).
            existing_exposure: sum of absolute weights of all current positions.

        Returns:
            weight in [0, self.max_weight]. Caller handles direction (long/short).
        """
        ...

# ------------------------------------------------------------------ #
# Equal weight (baseline)
# ------------------------------------------------------------------ #

@dataclass
class EqualWeightSizer(BaseSizer):
    """
    Equal-weight across all active signals, capped by max_weight.
    This replicates the current BacktestEngine behaviour.
    """
    max_weight: float = 0.10
    max_portfolio_exposure: float = 0.95

    def size(self, request, portfolio_value, existing_exposure=0.0,
             n_active: int = 1) -> float:
        if n_active <= 0:
            return 0.0
        target = min(self.max_weight, self.max_portfolio_exposure / n_active)
        return target

# ------------------------------------------------------------------ #
# Fractional Kelly
# ------------------------------------------------------------------ #

@dataclass
class KellySizer(BaseSizer):
    """
    Kelly criterion with a fractional cap for safety.

    Full Kelly: f* = (p * b - q) / b
        where p = win probability, q = 1-p, b = win/loss ratio.

    We then take: weight = min(kelly_fraction * f*, max_weight)

    Typical kelly_fraction = 0.25 ("quarter Kelly") to manage
    estimation error in p and b.
    """
    kelly_fraction: float = 0.25
    max_weight: float = 0.15
    min_weight: float = 0.01
    max_portfolio_exposure: float = 0.95

    def size(self, request, portfolio_value, existing_exposure=0.0) -> float:
        p = request.win_rate
        q = 1.0 - p
        if request.avg_loss_pct <= 0 or request.avg_win_pct <= 0:
            return self.min_weight

        b = request.avg_win_pct / request.avg_loss_pct  # payoff ratio
        full_kelly = (p * b - q) / b if b > 0 else 0.0

        if full_kelly <= 0:
            # Negative edge -> don't trade.
            return 0.0

        weight = full_kelly * self.kelly_fraction

        # Respect exposure budget.
        remaining = max(0.0, self.max_portfolio_exposure - existing_exposure)
        weight = min(weight, self.max_weight, remaining)
        weight = max(weight, self.min_weight) if weight > 0 else 0.0

        return weight

# ------------------------------------------------------------------ #
# Volatility-target
# ------------------------------------------------------------------ #

@dataclass
class VolTargetSizer(BaseSizer):
    """
    Size each position so the portfolio's annualised volatility
    stays near `target_vol`.

    Simple version (diagonal - ignores cross-correlations):
        weight_i = (target_vol / sqrt(N)) / vol_i

    A more sophisticated version would use a covariance matrix;
    this is a reasonable first approximation for <=20 positions.
    """
    target_vol: float = 0.12          # 12% annualised
    max_weight: float = 0.20
    min_weight: float = 0.01
    max_portfolio_exposure: float = 0.95

    def size(self, request, portfolio_value, existing_exposure=0.0,
             n_active: int = 1) -> float:
        vol = request.volatility_ann
        if vol <= 0:
            logger.debug(f"Vol <= 0 for {request.symbol}; using min_weight.")
            return self.min_weight

        n = max(n_active, 1)
        per_asset_vol_budget = self.target_vol / np.sqrt(n)
        weight = per_asset_vol_budget / vol

        remaining = max(0.0, self.max_portfolio_exposure - existing_exposure)
        weight = min(weight, self.max_weight, remaining)
        weight = max(weight, self.min_weight) if weight > 0 else 0.0

        return weight

# ------------------------------------------------------------------ #
# ATR-based risk sizer
# ------------------------------------------------------------------ #

@dataclass
class ATRSizer(BaseSizer):
    """
    Risk a fixed fraction of capital per trade, defined as:
        risk_amount = portfolio_value * risk_per_trade
        shares      = risk_amount / (atr_multiplier * ATR)
        weight      = shares * price / portfolio_value

    Common parameters:
        risk_per_trade = 0.01  (risk 1% of capital per position)
        atr_multiplier = 2.0   (stop-loss at 2 x ATR)
    """
    risk_per_trade: float = 0.01
    atr_multiplier: float = 2.0
    max_weight: float = 0.15
    min_weight: float = 0.005
    max_portfolio_exposure: float = 0.95

    def size(self, request, portfolio_value, existing_exposure=0.0) -> float:
        atr = request.atr
        price = request.price
        if atr <= 0 or price <= 0 or portfolio_value <= 0:
            return self.min_weight

        risk_inr = portfolio_value * self.risk_per_trade
        stop_distance = self.atr_multiplier * atr
        shares = risk_inr / stop_distance
        weight = (shares * price) / portfolio_value

        remaining = max(0.0, self.max_portfolio_exposure - existing_exposure)
        weight = min(weight, self.max_weight, remaining)
        weight = max(weight, self.min_weight) if weight > 0 else 0.0

        return weight

# ------------------------------------------------------------------ #
# Factory
# ------------------------------------------------------------------ #

SIZER_REGISTRY = {
    "equal_weight": EqualWeightSizer,
    "kelly": KellySizer,
    "vol_target": VolTargetSizer,
    "atr": ATRSizer,
}

def get_sizer(name: str = "equal_weight", **kwargs) -> BaseSizer:
    """Instantiate a sizer by name (from config or CLI)."""
    cls = SIZER_REGISTRY.get(name)
    if cls is None:
        raise ValueError(
            f"Unknown sizer '{name}'. Available: {list(SIZER_REGISTRY)}"
        )
    return cls(**kwargs)

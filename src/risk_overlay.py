"""
Portfolio-level risk overlay.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Dict, Optional

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ #
# Shared context passed to every guard
# ------------------------------------------------------------------ #

@dataclass
class RiskContext:
    """Snapshot of current portfolio state, passed to every guard."""
    portfolio_value: float           # current mark-to-market total
    peak_portfolio_value: float      # high-water mark
    day_start_value: float           # portfolio value at today's open
    cash: float                      # available cash
    positions: Dict[str, float]      # symbol -> signed position value (INR)
    symbol: str = ""                 # the symbol we're about to trade
    sector: str = ""                 # sector of the symbol
    proposed_trade_value: float = 0.0  # absolute INR value of proposed trade
    is_opening: bool = True          # True for new positions, False for closes

@dataclass
class AllowResult:
    """Result from a risk guard."""
    allowed: bool = True
    reason: str = ""
    adjusted_weight: Optional[float] = None  # optional override

# ------------------------------------------------------------------ #
# ------------------------------------------------------------------ #

@dataclass
class KillSwitch:
    """
    Hard trading halt that requires manual intervention to reset.
    Once triggered, ALL trading stops until explicitly cleared.

    Triggers on:
        - Max drawdown exceeded (5% from peak)
        - Max trades per minute exceeded (rate limit)
        - Max position size exceeded
    """
    max_drawdown_pct: float = 0.05      # 5% peak-to-trough halt
    max_trades_per_minute: int = 5
    max_position_size_pct: float = 0.25  # 25% of equity in single position

    _halted: bool = field(default=False, repr=False)
    _halt_reason: str = field(default="", repr=False)
    _trade_window: list = field(default_factory=list, repr=False)

    def status(self) -> Dict[str, any]:
        """Return current kill-switch status."""
        return {
            "halted": self._halted,
            "reason": self._halt_reason,
            "trades_in_last_minute": len(self._trade_window),
        }

    def reset(self):
        """Manually reset the kill-switch after human review."""
        self._halted = False
        self._halt_reason = ""
        self._trade_window = []
        logger.warning("Kill-switch MANUALLY RESET - trading resumed")

    def allow(self, ctx: RiskContext) -> AllowResult:
        # If already halted, nothing passes
        if self._halted:
            return AllowResult(
                allowed=False,
                reason=f"KILL-SWITCH ACTIVE: {self._halt_reason}"
            )

        # Check drawdown
        if ctx.peak_portfolio_value > 0:
            dd = 1.0 - (ctx.portfolio_value / ctx.peak_portfolio_value)
            if dd >= self.max_drawdown_pct:
                self._halted = True
                self._halt_reason = (
                    f"Max drawdown exceeded ({dd:.2%} >= {self.max_drawdown_pct:.0%})"
                )
                logger.error(f"KILL-SWITCH TRIGGERED: {self._halt_reason}")
                return AllowResult(allowed=False, reason=self._halt_reason)

        # Check rate limit (trades per minute)
        from datetime import datetime, timedelta
        cutoff = datetime.now() - timedelta(minutes=1)
        self._trade_window = [t for t in self._trade_window if t > cutoff]
        if len(self._trade_window) >= self.max_trades_per_minute:
            self._halted = True
            self._halt_reason = (
                f"Rate limit tripped ({len(self._trade_window)} trades in <1 min)"
            )
            logger.error(f"KILL-SWITCH TRIGGERED: {self._halt_reason}")
            return AllowResult(allowed=False, reason=self._halt_reason)

        # Check position size
        if ctx.proposed_trade_value > 0 and ctx.portfolio_value > 0:
            position_pct = ctx.proposed_trade_value / ctx.portfolio_value
            if position_pct > self.max_position_size_pct:
                self._halted = True
                self._halt_reason = (
                    f"Position size exceeded ({position_pct:.1%} > {self.max_position_size_pct:.0%})"
                )
                logger.error(f"KILL-SWITCH TRIGGERED: {self._halt_reason}")
                return AllowResult(allowed=False, reason=self._halt_reason)

        # Record this trade attempt
        self._trade_window.append(datetime.now())
        return AllowResult(allowed=True)

# ------------------------------------------------------------------ #
# 1. Sector concentration limit
# ------------------------------------------------------------------ #

@dataclass
class SectorConcentrationLimit:
    """
    Reject new entries that would push a single sector's weight
    above `max_sector_weight`.

    Requires a sector map: symbol -> sector name.
    """
    max_sector_weight: float = 0.25
    sector_map: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        if not self.sector_map:
            self._try_load_default_map()

    def _try_load_default_map(self):
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(base, "data", "universe", "sector_map.json")
        if os.path.exists(path):
            try:
                with open(path) as f:
                    data = json.load(f)
                self.sector_map = data.get("symbol_to_sector", {})
                logger.debug(f"Loaded sector map with {len(self.sector_map)} symbols.")
            except Exception:
                pass

    def allow(self, ctx: RiskContext) -> AllowResult:
        if not ctx.is_opening:
            return AllowResult(allowed=True)

        sector = ctx.sector or self.sector_map.get(ctx.symbol, "UNKNOWN")
        if sector == "UNKNOWN":
            return AllowResult(allowed=True, reason="sector unknown - allowed")

        # Current sector exposure
        sector_value = 0.0
        for sym, val in ctx.positions.items():
            sym_sector = self.sector_map.get(sym, "")
            if sym_sector == sector:
                sector_value += abs(val)

        pv = ctx.portfolio_value
        if pv <= 0:
            return AllowResult(allowed=True)

        new_sector_weight = (sector_value + ctx.proposed_trade_value) / pv
        if new_sector_weight > self.max_sector_weight:
            return AllowResult(
                allowed=False,
                reason=(
                    f"Sector {sector} would reach {new_sector_weight:.1%} "
                    f"(limit {self.max_sector_weight:.0%})"
                ),
            )
        return AllowResult(allowed=True)

# ------------------------------------------------------------------ #
# 2. Daily loss circuit breaker
# ------------------------------------------------------------------ #

@dataclass
class DailyLossCircuitBreaker:
    """
    If portfolio value has dropped more than `max_daily_loss_pct` from
    today's opening value, block all new entries for the rest of the day.

    Typical setting: 2% (max_daily_loss_pct=0.02).
    """
    max_daily_loss_pct: float = 0.02
    _tripped: bool = field(default=False, repr=False)
    _tripped_day: Optional[object] = field(default=None, repr=False)

    def allow(self, ctx: RiskContext, current_date=None) -> AllowResult:
        # Reset at the start of a new day.
        if current_date is not None and current_date != self._tripped_day:
            self._tripped = False
            self._tripped_day = None

        if not ctx.is_opening:
            return AllowResult(allowed=True)

        if self._tripped:
            return AllowResult(
                allowed=False,
                reason=f"Circuit breaker tripped (>{self.max_daily_loss_pct:.0%} intraday loss)"
            )

        if ctx.day_start_value <= 0:
            return AllowResult(allowed=True)

        intraday_return = (ctx.portfolio_value - ctx.day_start_value) / ctx.day_start_value
        if intraday_return < -self.max_daily_loss_pct:
            self._tripped = True
            self._tripped_day = current_date
            logger.warning(
                f"Circuit breaker TRIPPED on {current_date}: "
                f"intraday return {intraday_return:.2%} < -{self.max_daily_loss_pct:.0%}"
            )
            return AllowResult(
                allowed=False,
                reason=f"Intraday loss {intraday_return:.2%} exceeds limit"
            )

        return AllowResult(allowed=True)

# ------------------------------------------------------------------ #
# 3. Drawdown-based deleveraging
# ------------------------------------------------------------------ #

@dataclass
class DrawdownDeleverager:
    """
    Reduce target exposure linearly as drawdown deepens.

    At dd = 0              -> exposure_multiplier = 1.0  (full size)
    At dd = full_deleverage_dd -> exposure_multiplier = min_exposure
    At dd > full_deleverage_dd -> exposure_multiplier = min_exposure (floor)

    Example with defaults:
        0%  dd -> 100% sizing
        5%  dd ->  75% sizing   (linear interpolation)
        10% dd ->  50% sizing   (min_exposure floor)
        15% dd ->  50% sizing   (stays at floor)
    """
    full_deleverage_dd: float = 0.10   # 10% peak-to-trough triggers min
    min_exposure: float = 0.50         # never go below 50% of normal sizing

    def exposure_multiplier(self, ctx: RiskContext) -> float:
        """Return a multiplier in [min_exposure, 1.0]."""
        if ctx.peak_portfolio_value <= 0:
            return 1.0
        dd = 1.0 - (ctx.portfolio_value / ctx.peak_portfolio_value)
        dd = max(dd, 0.0)

        if dd >= self.full_deleverage_dd:
            return self.min_exposure

        # Linear ramp from 1.0 -> min_exposure over [0, full_deleverage_dd].
        frac = dd / self.full_deleverage_dd
        return 1.0 - frac * (1.0 - self.min_exposure)

    def allow(self, ctx: RiskContext) -> AllowResult:
        mult = self.exposure_multiplier(ctx)
        if mult < 1.0:
            return AllowResult(
                allowed=True,
                reason=f"Drawdown deleveraging: sizing x {mult:.2f}",
                adjusted_weight=mult,
            )
        return AllowResult(allowed=True)

# ------------------------------------------------------------------ #
# Composite risk overlay
# ------------------------------------------------------------------ #

@dataclass
class RiskOverlay:
    """
    Aggregates multiple risk guards. Call `check(ctx)` to get a
    combined allow/deny decision and an exposure multiplier.
    """
    kill_switch: Optional[KillSwitch] = None
    sector_limit: Optional[SectorConcentrationLimit] = None
    circuit_breaker: Optional[DailyLossCircuitBreaker] = None
    deleverager: Optional[DrawdownDeleverager] = None

    def __post_init__(self):
        if self.kill_switch is None:
            self.kill_switch = KillSwitch()
        if self.sector_limit is None:
            self.sector_limit = SectorConcentrationLimit()
        if self.circuit_breaker is None:
            self.circuit_breaker = DailyLossCircuitBreaker()
        if self.deleverager is None:
            self.deleverager = DrawdownDeleverager()

    def check(self, ctx: RiskContext, current_date=None) -> AllowResult:
        """
        Run all guards. Returns the first veto, or an allow with the
        drawdown-adjusted weight multiplier.
        """
        # Kill-switch (hard halt, requires manual reset)
        r = self.kill_switch.allow(ctx)
        if not r.allowed:
            return r

        # Sector limit
        r = self.sector_limit.allow(ctx)
        if not r.allowed:
            return r

        # Circuit breaker
        r = self.circuit_breaker.allow(ctx, current_date=current_date)
        if not r.allowed:
            return r

        # Drawdown deleveraging (never vetoes, but adjusts sizing)
        r = self.deleverager.allow(ctx)
        return r

    def status(self) -> Dict[str, any]:
        """Return status of all risk guards."""
        return {
            "kill_switch": self.kill_switch.status(),
            "circuit_breaker_tripped": self.circuit_breaker._tripped if self.circuit_breaker else False,
        }

    def reset_kill_switch(self):
        """Manually reset the kill-switch after human review."""
        if self.kill_switch:
            self.kill_switch.reset()

def create_default_overlay(**kwargs) -> RiskOverlay:
    """Create a RiskOverlay with sensible defaults, overridable via kwargs."""
    return RiskOverlay(
        sector_limit=SectorConcentrationLimit(
            max_sector_weight=kwargs.get("max_sector_weight", 0.25),
        ),
        circuit_breaker=DailyLossCircuitBreaker(
            max_daily_loss_pct=kwargs.get("max_daily_loss_pct", 0.02),
        ),
        deleverager=DrawdownDeleverager(
            full_deleverage_dd=kwargs.get("full_deleverage_dd", 0.10),
            min_exposure=kwargs.get("min_exposure", 0.50),
        ),
    )

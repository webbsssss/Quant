"""
Execution-cost model for Indian equities.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Optional

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ #
# Segment-specific regulatory costs (per-side unless noted)
# ------------------------------------------------------------------ #

class Segment(Enum):
    DELIVERY = "delivery"
    INTRADAY = "intraday"
    FUTURES = "futures"
    OPTIONS = "options"

@dataclass(frozen=True)
class RegulatoryCosts:
    """Per-side regulatory cost rates (fraction of turnover)."""
    stt_buy: float
    stt_sell: float
    exchange_txn: float = 0.0000345
    sebi_fee: float = 0.000001
    stamp_duty_buy: float = 0.00015   # only on BUY
    gst_rate: float = 0.18            # on (brokerage + exchange + SEBI)

# STT rates effective FY2024-25:
SEGMENT_COSTS = {
    Segment.DELIVERY:  RegulatoryCosts(stt_buy=0.001,  stt_sell=0.001),
    Segment.INTRADAY:  RegulatoryCosts(stt_buy=0.0,    stt_sell=0.00025),
    Segment.FUTURES:   RegulatoryCosts(stt_buy=0.0,    stt_sell=0.000125),
    Segment.OPTIONS:   RegulatoryCosts(stt_buy=0.0,    stt_sell=0.000625),
}

def regulatory_cost_breakdown(
    trade_value: float,
    brokerage_rate: float,
    is_buy: bool,
    segment: Segment = Segment.DELIVERY,
) -> dict:
    """Itemised regulatory + brokerage cost for one leg of a trade.

    Keys: brokerage, stt, exchange_txn, sebi_fee, stamp_duty, gst, total.
    """
    rc = SEGMENT_COSTS[segment]
    brokerage = trade_value * brokerage_rate
    stt = trade_value * (rc.stt_buy if is_buy else rc.stt_sell)
    exchange_txn = trade_value * rc.exchange_txn
    sebi_fee = trade_value * rc.sebi_fee
    stamp_duty = trade_value * rc.stamp_duty_buy if is_buy else 0.0
    gst = rc.gst_rate * (brokerage + exchange_txn + sebi_fee)
    total = brokerage + stt + exchange_txn + sebi_fee + stamp_duty + gst
    return {
        "brokerage": brokerage,
        "stt": stt,
        "exchange_txn": exchange_txn,
        "sebi_fee": sebi_fee,
        "stamp_duty": stamp_duty,
        "gst": gst,
        "total": total,
    }

def regulatory_cost_one_side(
    trade_value: float,
    brokerage_rate: float,
    is_buy: bool,
    segment: Segment = Segment.DELIVERY,
) -> float:
    """Total regulatory + brokerage cost for one leg of a trade."""
    return regulatory_cost_breakdown(
        trade_value, brokerage_rate, is_buy, segment
    )["total"]

# ------------------------------------------------------------------ #
# Market-impact model
# ------------------------------------------------------------------ #

@dataclass
class MarketImpactModel:
    """
    Execution cost = half-spread + temporary market impact.

    Model (Almgren-style simplified):
        cost_bps = spread_bps / 2
                 + impact_coeff * (participation_rate) ^ impact_exp
                 + permanent_impact_bps * sign(order)

    where:
        participation_rate = order_shares / ADV_shares

    The default parameters are conservative estimates for Indian
    large-cap equities (Nifty 50 constituents).

    Parameters:
        spread_bps:       typical bid-ask spread in basis points.
        impact_coeff:     impact multiplier (bps) at 100% participation.
        impact_exp:       concavity exponent (academic: 0.5-0.6).
        permanent_bps:    permanent price impact (information leakage).
        brokerage_rate:   flat brokerage fraction (0.0003 = 3 bps).
        segment:          trade segment for regulatory cost lookup.
    """

    spread_bps: float = 5.0          # 5 bps typical for Nifty 50 names
    impact_coeff: float = 30.0       # 30 bps at 100% ADV participation
    impact_exp: float = 0.6          # sub-linear (square-root-like)
    permanent_bps: float = 0.0       # assume zero for backtest (no info leak)
    brokerage_rate: float = 0.0003   # 3 bps flat discount broker
    segment: Segment = Segment.DELIVERY

    def estimate_cost_bps(
        self,
        order_value: float,
        adv_value: float,
        price: float = 1.0,
    ) -> float:
        """
        Estimate one-way execution cost in basis points.

        Args:
            order_value: absolute value of the order (INR).
            adv_value:   average daily traded value (INR). If 0 or unknown,
                         falls back to spread + flat brokerage.
            price:       not used directly; included for API consistency.

        Returns:
            Estimated one-way cost in basis points (1 bp = 0.01%).
        """
        half_spread = self.spread_bps / 2.0

        if adv_value <= 0:
            # No volume information - use spread only.
            impact_bps = 0.0
        else:
            participation = min(order_value / adv_value, 1.0)
            impact_bps = self.impact_coeff * (participation ** self.impact_exp)

        return half_spread + impact_bps + self.permanent_bps

    def estimate_cost_inr(
        self,
        order_value: float,
        adv_value: float,
        is_buy: bool,
    ) -> float:
        """
        Total estimated cost in INR = market-impact + regulatory costs.
        """
        impact_bps = self.estimate_cost_bps(order_value, adv_value)
        impact_inr = order_value * impact_bps / 10_000.0
        reg_inr = regulatory_cost_one_side(
            order_value, self.brokerage_rate, is_buy, self.segment
        )
        return impact_inr + reg_inr

def estimate_round_trip_cost_bps(
    order_value: float,
    adv_value: float,
    model: Optional[MarketImpactModel] = None,
    segment: Segment = Segment.DELIVERY,
    brokerage_rate: float = 0.0003,
) -> float:
    """
    : estimate round-trip cost (buy + sell) in basis points.

    Useful for quick sizing decisions ("don't trade if expected
    alpha < round-trip cost").
    """
    if model is None:
        model = MarketImpactModel(
            segment=segment, brokerage_rate=brokerage_rate
        )
    buy_impact = model.estimate_cost_bps(order_value, adv_value)
    sell_impact = model.estimate_cost_bps(order_value, adv_value)

    # Regulatory costs in bps:
    buy_reg_bps = (
        regulatory_cost_one_side(order_value, brokerage_rate, True, segment)
        / order_value * 10_000
    ) if order_value > 0 else 0.0
    sell_reg_bps = (
        regulatory_cost_one_side(order_value, brokerage_rate, False, segment)
        / order_value * 10_000
    ) if order_value > 0 else 0.0

    return buy_impact + sell_impact + buy_reg_bps + sell_reg_bps

# ------------------------------------------------------------------ #
# Liquidity-tier defaults (can be overridden per-symbol)
# ------------------------------------------------------------------ #

@dataclass
class LiquidityTier:
    """Pre-set parameters for different liquidity buckets."""
    name: str
    spread_bps: float
    impact_coeff: float

TIER_LARGE_CAP = LiquidityTier("large_cap", spread_bps=3.0, impact_coeff=20.0)
TIER_MID_CAP = LiquidityTier("mid_cap", spread_bps=8.0, impact_coeff=50.0)
TIER_SMALL_CAP = LiquidityTier("small_cap", spread_bps=20.0, impact_coeff=120.0)

def model_for_tier(tier: LiquidityTier, **kwargs) -> MarketImpactModel:
    """Create a MarketImpactModel with tier-appropriate defaults."""
    return MarketImpactModel(
        spread_bps=tier.spread_bps,
        impact_coeff=tier.impact_coeff,
        **kwargs,
    )

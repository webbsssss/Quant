"""Integer share allocation for live order sizing.

Indian equity delivery trades in whole shares (no fractional units), so a
target weight vector cannot be held exactly - each name must round to an
integer number of shares within the available cash. The naive approach sizes
every name independently as ``floor(capital * weight / price)``, which always
rounds DOWN: it systematically underweights the book, leaves cash idle, and at
low capital silently drops the most expensive names to zero shares.

``allocate_shares`` instead rounds to the NEAREST whole share under the cash
budget: floor every name, then round up the names whose fractional part exceeds
half a share (largest remainders first) while the budget allows. Each such
round-up lowers the weight-tracking error versus the target, and the rule still
buys the expensive names that plain flooring drops to zero - so a small account
holds more of the intended basket with less drift. Residual cash that could only
be deployed by overweighting a name past its target is left idle on purpose.
"""

from __future__ import annotations

from collections.abc import Mapping


def allocate_shares(target_weights: Mapping[str, float],
                    prices: Mapping[str, float],
                    capital: float) -> dict[str, int]:
    """Whole-share counts approximating ``target_weights`` within ``capital``.

    Args:
        target_weights: symbol -> target portfolio weight (fraction of capital).
            Non-positive weights are ignored (delivery is long-only).
        prices: symbol -> per-share price. Missing or non-positive prices skip
            the name (it cannot be priced or bought).
        capital: total cash to deploy, in the same currency as ``prices``.

    Returns:
        symbol -> integer share count (>= 0) for every key in
        ``target_weights``. The rounded book never overshoots a name by more
        than one share above its fair value, and the cash spent never exceeds
        ``capital``.
    """
    qty: dict[str, int] = dict.fromkeys(target_weights, 0)
    if capital <= 0:
        return qty

    remainders = []  # (fractional_remainder, price, symbol)
    spent = 0.0
    for sym, weight in target_weights.items():
        try:
            w = float(weight)
            px = float(prices.get(sym, 0.0) or 0.0)
        except (TypeError, ValueError):
            continue
        if w <= 0.0 or px <= 0.0:
            continue
        fair = capital * w / px          # fair (fractional) share count
        base = int(fair)                 # floor; fair is non-negative
        qty[sym] = base
        spent += base * px
        remainders.append((fair - base, px, sym))

    # Round each name to its NEAREST whole share: round up the names whose
    # fractional part exceeds half a share (largest remainders first), within
    # the cash budget. Each such round-up lowers the weight-tracking error, and
    # the >0.5 rule still buys expensive names that plain flooring drops to
    # zero. Names with a smaller fraction round down (rounding them up would
    # move them further from target), so residual cash that could only be
    # deployed by overweighting a name past its target is left idle on purpose.
    remaining = capital - spent
    for rem, px, sym in sorted(remainders, key=lambda t: t[0], reverse=True):
        if rem <= 0.5:
            break
        if px <= remaining + 1e-9:
            qty[sym] += 1
            remaining -= px
    return qty

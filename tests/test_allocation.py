"""Tests for the budget-aware largest-remainder share allocator."""

from __future__ import annotations

import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.allocation import allocate_shares


def _spent(qty, prices):
    return sum(qty[s] * prices[s] for s in qty if prices.get(s, 0) > 0)


def _naive_floor(weights, prices, capital):
    """The old behaviour: floor(capital * weight / price) per name, no budget."""
    return {s: (int(capital * w / prices[s]) if prices.get(s, 0) > 0 and w > 0 else 0)
            for s, w in weights.items()}


def _tracking_error(qty, weights, prices, capital):
    """Sum of absolute per-name weight deviations from target."""
    return sum(abs(qty.get(s, 0) * prices[s] / capital - w)
               for s, w in weights.items() if prices.get(s, 0) > 0)


# 23-name equal-weight basket with one very expensive name (POLYCAB-like).
EQUAL23 = {f"S{i}": 1.0 / 23.0 for i in range(23)}


def _mixed_prices():
    p = {f"S{i}": 500.0 for i in range(23)}
    p["S0"] = 9700.0
    return p


def test_budget_never_exceeded():
    prices = _mixed_prices()
    for cap in [10_000, 50_000, 100_000, 222_928, 500_000, 1_000_000]:
        qty = allocate_shares(EQUAL23, prices, cap)
        assert _spent(qty, prices) <= cap + 1e-6


def test_no_overshoot_beyond_one_share():
    prices = _mixed_prices()
    for cap in [37_000, 137_000, 451_000]:
        qty = allocate_shares(EQUAL23, prices, cap)
        for s, w in EQUAL23.items():
            ceil = math.ceil(cap * w / prices[s])
            assert 0 <= qty[s] <= ceil


def test_holds_expensive_name_that_floor_drops():
    # At Rs 2 lakh the fair slice (8,696) cannot afford one POLYCAB share
    # (9,700) under naive flooring, but its remainder (0.90) is > 0.5, so the
    # allocator rounds it up and holds the name.
    prices = _mixed_prices()
    cap = 200_000
    naive = _naive_floor(EQUAL23, prices, cap)
    smart = allocate_shares(EQUAL23, prices, cap)
    assert naive["S0"] == 0
    assert smart["S0"] == 1
    assert sum(1 for v in smart.values() if v > 0) >= sum(1 for v in naive.values() if v > 0)


def test_deploys_at_least_as_much_cash_as_floor():
    prices = _mixed_prices()
    for cap in [50_000, 100_000, 250_000, 500_000]:
        naive = _naive_floor(EQUAL23, prices, cap)
        smart = allocate_shares(EQUAL23, prices, cap)
        assert _spent(smart, prices) >= _spent(naive, prices)
        assert _spent(smart, prices) <= cap + 1e-6


def test_tracks_weights_at_least_as_well_as_floor():
    prices = _mixed_prices()
    for cap in [50_000, 100_000, 250_000, 500_000, 1_000_000]:
        naive = _naive_floor(EQUAL23, prices, cap)
        smart = allocate_shares(EQUAL23, prices, cap)
        assert (_tracking_error(smart, EQUAL23, prices, cap)
                <= _tracking_error(naive, EQUAL23, prices, cap) + 1e-9)


def test_matches_floor_on_clean_division():
    # Backward compatibility: zero-remainder cases reproduce floor() exactly.
    weights = {"A": 0.5, "B": 0.5}
    prices = {"A": 100.0, "B": 200.0}
    assert allocate_shares(weights, prices, 100_000) == {"A": 500, "B": 250}


def test_rounds_up_when_pooled_cash_affords_it():
    # A has remainder 0.667 and is cheap (Rs 300); pooled leftover (Rs 800)
    # affords rounding it up. B (Rs 1,100) cannot be afforded afterwards.
    # A: 5000/300 = 16.67 -> 16 (+1) ; B: 5000/1100 = 4.55 -> 4
    qty = allocate_shares({"A": 0.5, "B": 0.5}, {"A": 300.0, "B": 1100.0}, 10_000)
    assert qty == {"A": 17, "B": 4}


def test_rounds_down_small_remainders_even_when_affordable():
    # B has Rs 800 of leftover and costs only Rs 600, but its remainder (0.33)
    # is below 0.5, so rounding it up would increase tracking error -> left as is.
    # A: 5000/2200 = 2.27 -> 2 ; B: 5000/600 = 8.33 -> 8
    qty = allocate_shares({"A": 0.5, "B": 0.5}, {"A": 2200.0, "B": 600.0}, 10_000)
    assert qty == {"A": 2, "B": 8}


def test_edge_cases():
    assert allocate_shares({"A": 1.0}, {"A": 100.0}, 0) == {"A": 0}
    assert allocate_shares({"A": 1.0}, {"A": 100.0}, -5) == {"A": 0}
    assert allocate_shares({"A": 1.0}, {}, 10_000) == {"A": 0}          # missing price
    assert allocate_shares({"A": -0.5}, {"A": 100.0}, 10_000) == {"A": 0}  # short ignored
    out = allocate_shares({"A": 0.5, "B": 0.5}, {"A": 100.0, "B": 0.0}, 10_000)
    assert out["B"] == 0 and out["A"] >= 1                              # zero-price skipped

"""Tests for the live top-N (max_holdings) profile wiring in main.

The evidence pack must always run the FULL validated strategy; only the
live/paper paths apply the concentrated top-N cap for small accounts.
"""

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from cli.common import _live_max_holdings, _strategy_profile


def test_evidence_profile_is_full_strategy():
    # No cap on the evidence/headline path.
    _, _, cfg, _ = _strategy_profile("midsmall")
    assert cfg.max_holdings is None
    assert cfg.top_quantile == 0.20


def test_live_max_holdings_resolution():
    assert _live_max_holdings("midsmall") == 8       # configured live default
    assert _live_max_holdings("midsmall", 5) == 5    # explicit override wins
    assert _live_max_holdings("extended") is None     # full strategy


def test_live_profile_applies_cap_and_weight():
    _, _, cfg, _ = _strategy_profile("midsmall", max_holdings=8)
    assert cfg.max_holdings == 8
    assert cfg.max_weight >= 1.0 / 8       # equal-weight of 8 fits without idle-cash clipping


def test_overlay_default_by_universe():
    # Off for mid/small caps after the Dec 2026 validation; large caps not re-tested.
    _, _, mid, _ = _strategy_profile("midsmall")
    _, _, mid8, _ = _strategy_profile("midsmall", max_holdings=8)
    _, _, ext, _ = _strategy_profile("extended")
    assert mid.target_vol is None and mid8.target_vol is None
    assert ext.target_vol == 0.12


def test_evidence_target_vol_override():
    from cli.evidence import resolve_target_vol
    assert resolve_target_vol(None) is None          # profile default (midsmall)
    assert resolve_target_vol(0.12) == 0.12          # profile default (extended)
    assert resolve_target_vol(None, 0.12) == 0.12    # reproduce the June 2026 evidence
    assert resolve_target_vol(0.12, 0) is None       # explicit off

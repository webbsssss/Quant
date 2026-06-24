"""
Compile / import smoke tests for the Streamlit entry points.

The Streamlit pages (dashboard.py, dashboard_app.py, control_center.py) run
top-to-bottom on import, so they cannot be unit-tested headless. Instead we
(1) AST-parse each entry point to catch syntax errors, and (2) confirm the
shared modules they import from still expose the names they use. This is a cheap
CI guard so the (otherwise untested) UIs can't silently break.
"""

from __future__ import annotations

import ast
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENTRY_POINTS = ["dashboard.py", "dashboard_app.py", "control_center.py"]


def test_entry_points_parse_without_syntax_errors():
    for name in ENTRY_POINTS:
        path = os.path.join(ROOT, name)
        assert os.path.exists(path), f"missing Streamlit entry point: {name}"
        with open(path, encoding="utf-8") as fh:
            ast.parse(fh.read())  # raises SyntaxError on breakage


def test_shared_theme_exposes_palette():
    from src import ui_theme
    for c in ("ACCENT", "GREEN", "RED", "BLUE", "GREY"):
        assert hasattr(ui_theme, c), f"ui_theme missing {c}"
        assert str(getattr(ui_theme, c)).startswith("#")
    assert callable(ui_theme.style_fig)


def test_ui_components_expose_helpers():
    from src import ui_components
    for fn in ("inject_css", "kpi_cards", "header_bar"):
        assert callable(getattr(ui_components, fn, None)), f"ui_components missing {fn}"


def test_dashboard_data_exposes_used_names():
    from src import dashboard_data as dd
    for fn in ("available_symbols", "available_universes", "load_ohlcv",
               "load_current_targets", "load_treasury", "get_live_quotes",
               "load_evidence", "performance_table", "equity_frame",
               "load_annual_returns", "load_live_equity", "load_survivorship_sweep"):
        assert hasattr(dd, fn), f"dashboard_data missing {fn}"


def test_cockpit_helper_modules_expose_used_names():
    from src import control_actions as ca
    from src import news_feed
    for fn in ("broker_status", "compute_rebalance", "add_funds_steps",
               "withdraw_funds_steps", "DHAN_FUNDS_URL"):
        assert hasattr(ca, fn), f"control_actions missing {fn}"
    for fn in ("market_news", "stock_news", "clear_cache"):
        assert hasattr(news_feed, fn), f"news_feed missing {fn}"

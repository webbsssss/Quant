"""
Shared dark "finance terminal" palette for the Streamlit UIs.

Both the research dashboard (``dashboard_app.py``) and the live cockpit
(``control_center.py``) import these so the two views stay visually consistent
and the colours live in exactly one place. The base dark theme itself is set in
``.streamlit/config.toml``; these accents are used for chart series and chips.
"""

from __future__ import annotations

ACCENT = "#f97316"  # orange - primary strategy / SMA50
GREEN = "#22c55e"   # up / positive
RED = "#ef4444"     # down / negative
BLUE = "#38bdf8"    # benchmark / secondary series
GREY = "#64748b"    # neutral / muted

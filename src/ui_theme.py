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

GRID = "#1e2d4a"    # chart gridlines / borders
FONT_SANS = "Inter, system-ui, -apple-system, sans-serif"
FONT_MONO = "'IBM Plex Mono', ui-monospace, monospace"


def style_fig(fig, height: int = 420, title=None, legend: bool = True, log_y: bool = False):
    """Apply the shared dark 'terminal' look to a Plotly figure (in place)."""
    fig.update_layout(
        height=height,
        title=title,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e6edf7", "family": FONT_SANS, "size": 12},
        title_font={"size": 14, "family": FONT_SANS, "color": "#e6edf7"},
        margin={"l": 12, "r": 12, "t": 46 if title else 14, "b": 10},
        hoverlabel={"font_family": FONT_MONO, "font_size": 12},
        legend=({"orientation": "h", "y": -0.18, "x": 0, "bgcolor": "rgba(0,0,0,0)"}
                if legend else {}),
    )
    if log_y:
        fig.update_yaxes(type="log")
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    return fig

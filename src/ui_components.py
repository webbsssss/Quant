"""
Reusable Streamlit UI components for a Bloomberg / Perplexity-Finance look:
a dark "terminal" CSS theme, KPI cards, and a header bar with a stats strip.

Presentation only - these helpers never touch data wiring. Shared by the
research dashboard and (optionally) the control-center cockpit so both views
stay visually consistent.
"""

from __future__ import annotations

from collections.abc import Sequence

import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from .ui_theme import ACCENT, BLUE, GREEN, GREY, RED, style_fig

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap');

:root {
  --bg:#0b1220; --panel:#13203a; --panel2:#0f1a2e; --border:#1e2d4a;
  --txt:#e6edf7; --muted:#8294b4; --accent:#f97316;
  --green:#22c55e; --red:#ef4444; --blue:#38bdf8;
}
.stApp { background: radial-gradient(1200px 620px at 18% -12%, #14233f 0%, #0b1220 56%) fixed; }
html, body, [class*="css"], .stApp, .stMarkdown, p, span, label, div, button {
  font-family: 'Inter', system-ui, -apple-system, sans-serif;
}
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"],
header[data-testid="stHeader"] { display: none !important; }
html { scroll-behavior: smooth; }
.block-container { padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1500px; }
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-thumb { background: #24365c; border-radius: 6px; }
::-webkit-scrollbar-track { background: transparent; }
h1, h2, h3 { letter-spacing: .2px; color: var(--txt); }

/* header bar */
.term-header {
  display:flex; justify-content:space-between; align-items:center; gap:18px;
  background: linear-gradient(90deg,#13203a,#0f1a2e);
  border:1px solid var(--border); border-left:3px solid var(--accent);
  border-radius:12px; padding:13px 18px; margin:2px 0 16px;
}
.hb-title { font-size:1.16rem; font-weight:700; letter-spacing:.3px; color:var(--txt); }
.hb-sub { color:var(--muted); font-size:.78rem; margin-top:3px; }
.hb-stats { display:flex; gap:24px; flex-wrap:wrap; }
.hb-stat { text-align:right; }
.hb-stat-l { display:block; color:var(--muted); font-size:.60rem; text-transform:uppercase; letter-spacing:.9px; }
.hb-stat-v { font-family:'IBM Plex Mono',monospace; font-size:1.02rem; font-weight:600; color:var(--txt); }

/* kpi cards */
.kpi-row { display:flex; gap:12px; flex-wrap:wrap; margin:2px 0 16px; }
.kpi-card {
  flex:1; min-width:148px; background: linear-gradient(180deg,#13203a,#0f1a2e);
  border:1px solid var(--border); border-radius:12px; padding:13px 15px;
  transition: border-color .15s ease;
}
.kpi-card:hover { border-color:#2b3f63; }
.kpi-label { color:var(--muted); font-size:.64rem; text-transform:uppercase; letter-spacing:.9px; margin-bottom:7px; }
.kpi-value { font-family:'IBM Plex Mono',monospace; font-size:1.34rem; font-weight:600; line-height:1.1; color:var(--txt); }
.kpi-sub { color:var(--muted); font-size:.68rem; margin-top:6px; line-height:1.25; }
.kpi-value.pos { color:var(--green); } .kpi-value.neg { color:var(--red); } .kpi-value.accent { color:var(--accent); }

/* tabs */
.stTabs [data-baseweb="tab-list"] { gap:4px; border-bottom:1px solid var(--border); }
.stTabs [data-baseweb="tab"] {
  background:transparent; color:var(--muted); font-weight:600; font-size:.86rem;
  padding:8px 15px; border-radius:8px 8px 0 0;
}
.stTabs [aria-selected="true"] { color:var(--txt); background:#13203a; border-bottom:2px solid var(--accent); }

/* tables, sidebar, inputs */
[data-testid="stDataFrame"] { border:1px solid var(--border); border-radius:10px; }
[data-testid="stMetricValue"] { font-family:'IBM Plex Mono',monospace; }
[data-testid="stSidebar"] { background:#0a111f; border-right:1px solid var(--border); }
section[data-testid="stSidebar"] .stRadio label { font-size:.86rem; }
.stAlert { border-radius:10px; border:1px solid var(--border); }
</style>
"""


def inject_css() -> None:
    """Inject the shared dark terminal theme. Call once after set_page_config."""
    st.markdown(_CSS, unsafe_allow_html=True)


def kpi_cards(items: Sequence[dict]) -> None:
    """Render a row of KPI cards.

    Each item: {label, value, sub?, tone?} where tone in {None, 'pos', 'neg', 'accent'}
    colours the value.
    """
    html = ['<div class="kpi-row">']
    for it in items:
        tone = it.get("tone") or ""
        sub = f'<div class="kpi-sub">{it["sub"]}</div>' if it.get("sub") else ""
        html.append(
            f'<div class="kpi-card"><div class="kpi-label">{it["label"]}</div>'
            f'<div class="kpi-value {tone}">{it["value"]}</div>{sub}</div>'
        )
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)


def header_bar(title: str, subtitle: str = "",
               stats: Sequence[tuple] | None = None) -> None:
    """Render the terminal header bar with an optional right-aligned stats strip.

    `stats`: sequence of (label, value) shown as compact monospace readouts.
    """
    chips = ""
    for label, value in (stats or []):
        chips += (f'<div class="hb-stat"><span class="hb-stat-l">{label}</span>'
                  f'<span class="hb-stat-v">{value}</span></div>')
    st.markdown(
        f'<div class="term-header"><div class="hb-left">'
        f'<div class="hb-title">{title}</div><div class="hb-sub">{subtitle}</div></div>'
        f'<div class="hb-stats">{chips}</div></div>',
        unsafe_allow_html=True,
    )


def price_chart(df, ov, symbol, *, overlays=("SMA50", "SMA200"),
                osc=None, oscillator_names=(), height=None):
    """Build a candlestick + overlays + volume (+ optional oscillators) figure.

    Shared by the cockpit Markets tab and the dashboard Terminal tab so the
    price / volume / overlay rendering stays identical across both UIs.

    `ov` is the dict returned by ``ind.compute_overlays(df)``; `osc` is the
    optional dict returned by ``ind.compute_oscillators(df)``.
    """
    names = list(oscillator_names)
    n_osc = len(names)
    heights = [0.52, 0.13] + [0.35 / n_osc] * n_osc if n_osc else [0.8, 0.2]
    titles = [f"{symbol} price", "Volume"] + names
    fig = make_subplots(rows=2 + n_osc, cols=1, shared_xaxes=True,
                        vertical_spacing=0.03, row_heights=heights,
                        subplot_titles=titles)

    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
        name=symbol, increasing_line_color=GREEN, decreasing_line_color=RED),
        row=1, col=1)

    line_map = {"SMA20": ("SMA20", BLUE), "SMA50": ("SMA50", ACCENT),
                "SMA200": ("SMA200", "#a855f7"), "EMA21": ("EMA21", "#facc15"),
                "Supertrend": ("Supertrend", GREEN), "VWAP": ("VWAP", "#f472b6")}
    for label, (col, color) in line_map.items():
        if label in overlays and col in ov and ov[col].notna().any():
            fig.add_trace(go.Scatter(x=ov.index, y=ov[col], name=label,
                                     line={'color': color, 'width': 1.2}), row=1, col=1)
    if "Bollinger" in overlays and "BB_upper" in ov:
        for col, dash in [("BB_upper", "dot"), ("BB_mid", "dash"), ("BB_lower", "dot")]:
            fig.add_trace(go.Scatter(x=ov.index, y=ov[col], name=col,
                                     line={'color': GREY, 'width': 1, 'dash': dash},
                                     showlegend=False), row=1, col=1)

    vol_colors = [GREEN if c >= o else RED
                  for c, o in zip(df["Close"], df["Open"], strict=True)]
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], marker_color=vol_colors,
                         name="Volume", showlegend=False), row=2, col=1)

    r = 3
    for o in names:
        if o == "RSI" and osc and "RSI" in osc:
            fig.add_trace(go.Scatter(x=osc["RSI"].index, y=osc["RSI"]["RSI14"],
                                     name="RSI", line={'color': BLUE, 'width': 1.2}), row=r, col=1)
            fig.add_hline(y=70, line_dash="dot", line_color=RED, row=r, col=1)
            fig.add_hline(y=30, line_dash="dot", line_color=GREEN, row=r, col=1)
        elif o == "MACD" and osc and "MACD" in osc:
            m = osc["MACD"]
            fig.add_trace(go.Bar(x=m.index, y=m["Hist"], name="Hist",
                                 marker_color=GREY, showlegend=False), row=r, col=1)
            fig.add_trace(go.Scatter(x=m.index, y=m["MACD"], name="MACD",
                                     line={'color': BLUE, 'width': 1.1}), row=r, col=1)
            fig.add_trace(go.Scatter(x=m.index, y=m["Signal"], name="Signal",
                                     line={'color': ACCENT, 'width': 1.1}), row=r, col=1)
        elif o == "ADX" and osc and "ADX" in osc:
            a = osc["ADX"]
            fig.add_trace(go.Scatter(x=a.index, y=a["ADX"], name="ADX",
                                     line={'color': "#facc15", 'width': 1.3}), row=r, col=1)
            fig.add_trace(go.Scatter(x=a.index, y=a["+DI"], name="+DI",
                                     line={'color': GREEN, 'width': 1}), row=r, col=1)
            fig.add_trace(go.Scatter(x=a.index, y=a["-DI"], name="-DI",
                                     line={'color': RED, 'width': 1}), row=r, col=1)
        elif o == "Stochastic" and osc and "Stochastic" in osc:
            s = osc["Stochastic"]
            fig.add_trace(go.Scatter(x=s.index, y=s["%K"], name="%K",
                                     line={'color': BLUE, 'width': 1.1}), row=r, col=1)
            fig.add_trace(go.Scatter(x=s.index, y=s["%D"], name="%D",
                                     line={'color': ACCENT, 'width': 1.1}), row=r, col=1)
        r += 1

    style_fig(fig, height=height if height else (300 + 220 * (1 + n_osc)))
    fig.update_layout(xaxis_rangeslider_visible=False)
    return fig

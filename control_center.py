"""
Trading control center - the operational cockpit for the strategy.

    streamlit run control_center.py

This is the day-to-day control surface (live prices, news, targets, portfolio,
money in/out, risk), as opposed to dashboard_app.py which is the research view
(backtest evidence and validation). It reads live data through dashboard_data
and routes any real orders through the same gated CLI path as the terminal, so
the UI never bypasses the execution safety checks.

Dark finance theme comes from .streamlit/config.toml and the shared
src/ui_components.inject_css() (same look as the research dashboard).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).parent))

from src import control_actions as ca
from src import indicators as ind
from src import news_feed
from src.dashboard_data import (
    available_symbols,
    available_universes,
    get_live_quotes,
    load_current_targets,
    load_ohlcv,
    load_treasury,
)
from src.ui_components import header_bar, inject_css, kpi_cards
from src.ui_theme import ACCENT, GREEN, RED, style_fig

st.set_page_config(page_title="Trading Control Center", layout="wide",
                   initial_sidebar_state="expanded")
inject_css()

# Default watchlist (NIFTY majors); extended by the active universe targets.
DEFAULT_WATCHLIST = ["RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK",
                     "SBIN", "BHARTIARTL", "LT", "ITC", "KOTAKBANK"]


def _sentiment_chip(score: float) -> str:
    if score > 0.15:
        return f":green[+{score:.2f}]"
    if score < -0.15:
        return f":red[{score:.2f}]"
    return f":gray[{score:.2f}]"


def _quote_table(symbols):
    quotes = get_live_quotes(symbols)
    rows = []
    for sym in symbols:
        q = quotes.get(sym, {})
        rows.append({
            "Symbol": sym,
            "LTP": q.get("ltp"),
            "Change": q.get("change"),
            "% Chg": q.get("pct"),
            "Source": q.get("source", "-"),
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ #
# Sidebar
# ------------------------------------------------------------------ #
st.sidebar.title("Control Center")
universes = available_universes() or ["midsmall", "extended"]
universe = st.sidebar.radio("Strategy universe", options=universes)

status = ca.broker_status()
if status["live_ready"]:
    st.sidebar.success(f"Broker: {status['mode']}")
else:
    st.sidebar.warning(f"Broker: {status['mode']}")
st.sidebar.caption(status["detail"])

st.sidebar.divider()
st.sidebar.caption("Money in/out and selling holdings (eDIS T-PIN) are manual by "
                   "regulation. The cockpit places orders and tracks capital; it "
                   "does not move bank funds.")

_t = load_treasury(universe)
_tgt = load_current_targets(universe)
header_bar(
    "TRADING CONTROL CENTER",
    f"Universe: {universe}  -  orders route through the gated CLI (dry-run by default)",
    stats=[
        ("Broker", status["mode"]),
        ("Equity", f"Rs {_t['equity']:,.0f}"),
        ("Profit", f"Rs {_t['profit']:,.0f}"),
        ("Targets", str(len(_tgt)) if not _tgt.empty else "0"),
    ],
)

tabs = st.tabs(["Markets", "News", "Signals & Targets", "Portfolio",
                "Treasury", "Risk"])

# ------------------------------------------------------------------ #
# Markets - watchlist + single-name chart
# ------------------------------------------------------------------ #
with tabs[0]:
    targets = load_current_targets(universe)
    target_syms = list(targets["symbol"]) if not targets.empty else []
    watch = DEFAULT_WATCHLIST + [s for s in target_syms if s not in DEFAULT_WATCHLIST]

    st.subheader("Watchlist")
    st.caption("Live quotes via Dhan when configured, else delayed via public data.")
    qt = _quote_table(watch)
    st.dataframe(qt, width="stretch", hide_index=True, height=380)

    st.subheader("Chart")
    syms = available_symbols() or watch
    default = "RELIANCE" if "RELIANCE" in syms else (syms[0] if syms else None)
    if default:
        c1, c2 = st.columns([3, 2])
        sym = c1.selectbox("Ticker", syms, index=syms.index(default))
        lb = c2.selectbox("Lookback", [126, 252, 504], index=1,
                          format_func=lambda d: f"{d//252}y" if d >= 252 else f"{d//21}m")
        df = load_ohlcv(sym, lookback_days=lb)
        if df.empty or len(df) < 30:
            st.info("Not enough cached data for this symbol.")
        else:
            ov = ind.compute_overlays(df)
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                                vertical_spacing=0.03, row_heights=[0.78, 0.22],
                                subplot_titles=[f"{sym} price", "Volume"])
            fig.add_trace(go.Candlestick(x=df.index, open=df["Open"], high=df["High"],
                                         low=df["Low"], close=df["Close"], name=sym,
                                         increasing_line_color=GREEN,
                                         decreasing_line_color=RED), row=1, col=1)
            for col, color in [("SMA50", ACCENT), ("SMA200", "#a855f7")]:
                if col in ov and ov[col].notna().any():
                    fig.add_trace(go.Scatter(x=ov.index, y=ov[col], name=col,
                                             line=dict(color=color, width=1.2)), row=1, col=1)
            vol_colors = [GREEN if c >= o else RED for c, o in zip(df["Close"], df["Open"])]
            fig.add_trace(go.Bar(x=df.index, y=df["Volume"], marker_color=vol_colors,
                                 showlegend=False), row=2, col=1)
            style_fig(fig, height=520)
            fig.update_layout(xaxis_rangeslider_visible=False,
                              legend=dict(orientation="h", y=1.02, bgcolor="rgba(0,0,0,0)"))
            st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ #
# News
# ------------------------------------------------------------------ #
with tabs[1]:
    st.subheader("Market news")
    if st.button("Refresh news"):
        news_feed.clear_cache()
    items = news_feed.market_news(limit_per_source=12)
    if not items:
        st.info("No news available right now (sources unreachable).")
    else:
        for it in items[:30]:
            link = it.get("link") or ""
            title = it.get("title", "")
            meta = f"{it.get('source','')}  -  {it.get('published','')}"
            if link:
                st.markdown(f"- [{title}]({link})  \n  <span style='color:#64748b'>{meta}</span>",
                            unsafe_allow_html=True)
            else:
                st.markdown(f"- {title}  \n  <span style='color:#64748b'>{meta}</span>",
                            unsafe_allow_html=True)

    st.divider()
    st.subheader("Stock news + sentiment")
    syms = available_symbols() or DEFAULT_WATCHLIST
    pick = st.selectbox("Symbol", syms,
                        index=(syms.index("RELIANCE") if "RELIANCE" in syms else 0))
    for n in news_feed.stock_news(pick, limit=10):
        st.markdown(f"- {n['title']}  {_sentiment_chip(n.get('sentiment', 0.0))}")

# ------------------------------------------------------------------ #
# Signals & Targets
# ------------------------------------------------------------------ #
with tabs[2]:
    st.subheader("Current target portfolio")
    targets = load_current_targets(universe)
    if targets.empty:
        st.info(f"Run `python main.py --live-update --live-universe {universe}` to log "
                "today's targets.")
    else:
        quotes = get_live_quotes(list(targets["symbol"]))
        show = targets.copy()
        show["LTP"] = show["symbol"].map(lambda s: quotes.get(s, {}).get("ltp"))
        show["% Chg"] = show["symbol"].map(lambda s: quotes.get(s, {}).get("pct"))
        show["weight"] = show["weight"].map(lambda w: f"{w:.4f}")
        st.dataframe(show, width="stretch", hide_index=True, height=460)
        st.caption(f"{len(targets)} holdings, equal-weight. Targets come from the "
                   "forward signal log (point-in-time).")

# ------------------------------------------------------------------ #
# Portfolio - positions + one-click rebalance (dry-run by default)
# ------------------------------------------------------------------ #
with tabs[3]:
    st.subheader("Account & positions")
    t = load_treasury(universe)
    kpi_cards([
        {"label": "Net invested", "value": f"Rs {t['net_invested']:,.0f}"},
        {"label": "Equity (MTM)", "value": f"Rs {t['equity']:,.0f}"},
        {"label": "Profit", "value": f"Rs {t['profit']:,.0f}",
         "tone": "pos" if t["profit"] >= 0 else "neg"},
        {"label": "Open positions", "value": str(len(t["positions"]))},
    ])
    if t["positions"]:
        st.dataframe(pd.DataFrame(t["positions"]), width="stretch", hide_index=True)
    else:
        st.caption("No open positions yet.")

    st.divider()
    st.subheader("Rebalance to target")
    st.caption("Preview is read-only. Placing orders runs the gated CLI cycle "
               "(dry-run unless you opt in).")

    broker = "dhan" if status["live_ready"] else "paper"
    execute = st.toggle("Place orders for real (uncheck = dry-run preview only)",
                        value=False)
    confirm = False
    if execute:
        st.warning(f"This will place live orders via **{broker}**." if broker == "dhan"
                   else "This will place simulated orders on the paper account.")
        confirm = st.checkbox("I understand and want to proceed")

    if st.button("Run rebalance cycle"):
        cmd = [sys.executable, "main.py", "--live-trade",
               "--trade-universe", universe, "--broker", broker]
        if execute and confirm:
            cmd.append("--execute")
            if broker == "dhan":
                cmd.append("--i-understand-live")
        with st.spinner("Running cycle..."):
            proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(Path(__file__).parent))
        out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        # Surface the planned/placed order lines from the run.
        lines = [ln for ln in out.splitlines()
                 if any(k in ln for k in ("planned", "Placed", "DRY-RUN", "BUY",
                                          "SELL", "halted", "Insufficient", "Refusing"))]
        st.code("\n".join(lines) or out[-2000:], language="text")

# ------------------------------------------------------------------ #
# Treasury - capital, withdrawable, manual money movement
# ------------------------------------------------------------------ #
with tabs[4]:
    st.subheader("Capital & profit")
    t = load_treasury(universe)
    kpi_cards([
        {"label": "Net invested", "value": f"Rs {t['net_invested']:,.0f}"},
        {"label": "Equity (MTM)", "value": f"Rs {t['equity']:,.0f}"},
        {"label": "Profit", "value": f"Rs {t['profit']:,.0f}",
         "tone": "pos" if t["profit"] >= 0 else "neg"},
        {"label": "Withdrawable", "value": f"Rs {t['withdrawable']:,.0f}",
         "tone": "accent" if t["withdrawable"] > 0 else None},
    ])

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Add funds**")
        amt_in = st.number_input("Amount to add (Rs)", min_value=0, step=10000, value=0)
        for step in ca.add_funds_steps(amt_in or None):
            st.markdown(f"- {step}")
        st.link_button("Open Dhan Money tab", ca.DHAN_FUNDS_URL)
    with c2:
        st.markdown("**Withdraw profit**")
        amt_out = st.number_input("Amount to withdraw (Rs)", min_value=0, step=1000,
                                  value=int(t["withdrawable"]))
        for step in ca.withdraw_funds_steps(amt_out or None):
            st.markdown(f"- {step}")
    st.info("Money movement is manual by SEBI/RBI rules - brokers expose no deposit "
            "or payout API. The cockpit tracks it and prints the exact steps.")

# ------------------------------------------------------------------ #
# Risk - kill switch + drawdown
# ------------------------------------------------------------------ #
with tabs[5]:
    st.subheader("Risk controls")
    base = Path(__file__).parent
    kill_path = base / "data" / "live" / universe / "KILL_SWITCH"
    engaged = kill_path.exists()

    if engaged:
        st.error("KILL SWITCH ENGAGED - all order routing is halted.")
        if st.button("Disengage kill switch"):
            try:
                kill_path.unlink()
                st.rerun()
            except Exception as e:
                st.warning(f"Could not remove kill switch: {e}")
    else:
        st.success("Kill switch clear - trading permitted (subject to other gates).")
        if st.button("Engage kill switch (halt all trading)"):
            kill_path.parent.mkdir(parents=True, exist_ok=True)
            kill_path.write_text("engaged via control center\n")
            st.rerun()

    st.caption("When engaged, the execution engine refuses to place any order until "
               "the switch is cleared. This is a hard, file-based safety stop.")

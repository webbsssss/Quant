"""
Quant Research Dashboard - strategy results, validation, and live status.

    streamlit run dashboard_app.py

Reads the artifacts produced by the CLI (run the evidence pack / survivorship /
live-update commands first), so it is fast and decoupled from heavy compute.
Dark "finance terminal" theme comes from .streamlit/config.toml.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).parent))

from src import indicators as ind
from src.dashboard_data import (
    available_symbols,
    available_universes,
    equity_frame,
    load_annual_returns,
    load_current_targets,
    load_evidence,
    load_live_equity,
    load_ohlcv,
    load_survivorship_sweep,
    load_treasury,
    performance_table,
)

ACCENT = "#f97316"
GREEN = "#22c55e"
RED = "#ef4444"
BLUE = "#38bdf8"
GREY = "#64748b"

st.set_page_config(page_title="Quant Research Dashboard",
                   layout="wide", initial_sidebar_state="expanded")


# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #
def _fmt_pct(x, d=2):
    try:
        return f"{x*100:.{d}f}%"
    except Exception:
        return "-"


def kpi_row(items):
    cols = st.columns(len(items))
    for col, (label, value, help_txt) in zip(cols, items):
        col.metric(label, value, help=help_txt)


def gauge(value, title, good_high=True, lo=0.0, hi=1.0):
    """0-1 gauge for DSR (good high) or PBO (good low)."""
    if good_high:
        steps = [{"range": [0, 0.5], "color": "#7f1d1d"},
                 {"range": [0.5, 0.8], "color": "#854d0e"},
                 {"range": [0.8, 1.0], "color": "#14532d"}]
    else:
        steps = [{"range": [0, 0.2], "color": "#14532d"},
                 {"range": [0.2, 0.5], "color": "#854d0e"},
                 {"range": [0.5, 1.0], "color": "#7f1d1d"}]
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=value, title={"text": title},
        number={"valueformat": ".0%"},
        gauge={"axis": {"range": [lo, hi], "tickformat": ".0%"},
               "bar": {"color": ACCENT}, "steps": steps}))
    fig.update_layout(height=240, margin=dict(l=20, r=20, t=50, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", font={"color": "#e2e8f0"})
    return fig


# ------------------------------------------------------------------ #
# Sidebar
# ------------------------------------------------------------------ #
st.sidebar.title("Quant Research")
universes = available_universes() or ["midsmall", "extended"]
labels = {"midsmall": "Mid/Small-cap (selection alpha)",
          "extended": "Large/Mid-cap (risk-managed)"}
universe = st.sidebar.radio("Strategy universe",
                            options=universes,
                            format_func=lambda u: labels.get(u, u))
st.sidebar.caption("Reads `data/results/evidence_<universe>.json`. Generate with:")
st.sidebar.code(f"python main.py --evidence-pack --evidence-universe {universe} "
                f"--start-date 2019-01-01 --end-date 2026-06-01", language="bash")

evidence = load_evidence(universe)
if evidence is None:
    st.title("Quant Research Dashboard")
    st.warning(f"No evidence found for **{universe}**. Run the evidence pack first:")
    st.code(f"python main.py --evidence-pack --evidence-universe {universe} "
            f"--start-date 2019-01-01 --end-date 2026-06-01", language="bash")
    st.stop()

perf = performance_table(evidence)
eq = equity_frame(evidence)
strat_name = perf["name"].iloc[0] if not perf.empty else "Strategy"
strat = perf.iloc[0].to_dict() if not perf.empty else {}
dsr = evidence.get("deflated_sharpe", {})
pbo = evidence.get("pbo", {})

st.title("Quant Research Dashboard")
st.caption(f"{labels.get(universe, universe)}  -  "
           f"{evidence.get('start_date','?')} -> {evidence.get('end_date','?')}  -  "
           f"net of {evidence.get('cost_tier','?')}-cap costs")

tabs = st.tabs(["Overview", "Performance", "Validation", "Survivorship",
                "Live & Targets", "Treasury", "Terminal"])

# ------------------------------------------------------------------ #
# Overview
# ------------------------------------------------------------------ #
with tabs[0]:
    kpi_row([
        ("CAGR", _fmt_pct(strat.get("cagr", 0)), "Compound annual growth, net of costs"),
        ("Sharpe", f"{strat.get('sharpe', 0):.2f}", "Excess return / volatility"),
        ("Max Drawdown", _fmt_pct(strat.get("max_drawdown", 0)), "Peak-to-trough"),
        ("Deflated Sharpe", _fmt_pct(dsr.get("deflated_sharpe", 0), 0),
         "Prob. true Sharpe > 0 after adjusting for trials"),
        ("PBO", _fmt_pct(pbo.get("pbo", float('nan')), 0) if pbo.get("pbo") == pbo.get("pbo") else "-",
         "Probability of backtest overfitting (lower better)"),
    ])
    if not eq.empty:
        fig = go.Figure()
        palette = {strat_name: ACCENT, "Buy&Hold NIFTY 50": BLUE,
                   "Equal-weight B&H (universe)": GREEN}
        for col in eq.columns:
            norm = eq[col] / eq[col].dropna().iloc[0]
            fig.add_trace(go.Scatter(x=norm.index, y=norm.values, name=col,
                                     line=dict(width=2.4 if col == strat_name else 1.4,
                                               color=palette.get(col, GREY))))
        fig.update_layout(title="Growth of Rs 1 (net of costs; benchmarks gross)",
                          yaxis_type="log", height=440,
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          font={"color": "#e2e8f0"}, legend=dict(orientation="h", y=-0.2),
                          margin=dict(l=10, r=10, t=50, b=10))
        fig.update_xaxes(gridcolor="#1e293b"); fig.update_yaxes(gridcolor="#1e293b")
        st.plotly_chart(fig, width="stretch")
    sv = evidence.get("survivorship", {})
    bn, be = sv.get("breakeven_nifty_pct"), sv.get("breakeven_ew_pct")
    st.info(
        f"**Honest read:** beats NIFTY risk-adjusted; survivorship breakeven vs NIFTY "
        f"**{bn:.0f}%/yr**" if bn is not None else "**Honest read:** see Survivorship tab"
    )

# ------------------------------------------------------------------ #
# Performance
# ------------------------------------------------------------------ #
with tabs[1]:
    st.subheader("Performance vs benchmarks")
    if not perf.empty:
        show = perf.copy()
        for c in ("cagr", "volatility", "max_drawdown", "positive_day_rate"):
            if c in show:
                show[c] = show[c].map(_fmt_pct)
        for c in ("sharpe", "sortino", "calmar"):
            if c in show:
                show[c] = show[c].map(lambda v: f"{v:.2f}")
        st.dataframe(show, width="stretch", hide_index=True)

    annual = load_annual_returns(universe)
    if not annual.empty:
        st.subheader("Calendar-year returns")
        fig = go.Figure(data=go.Heatmap(
            z=annual.T.values * 100,
            x=[str(y) for y in annual.index],
            y=list(annual.columns),
            colorscale="RdYlGn", zmid=0,
            text=(annual.T.values * 100).round(1), texttemplate="%{text}%",
            colorbar=dict(title="%")))
        fig.update_layout(height=240, paper_bgcolor="rgba(0,0,0,0)",
                          font={"color": "#e2e8f0"}, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")

    tearsheet = os.path.join("data", "results", evidence.get("tearsheet", ""))
    if evidence.get("tearsheet") and os.path.exists(tearsheet):
        st.subheader("Tearsheet")
        st.image(tearsheet, width="stretch")

# ------------------------------------------------------------------ #
# Validation
# ------------------------------------------------------------------ #
with tabs[2]:
    st.subheader("Overfitting diagnostics")
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(gauge(dsr.get("deflated_sharpe", 0.0),
                              "Deflated Sharpe (higher better)", good_high=True),
                        width="stretch")
    with c2:
        pv = pbo.get("pbo", float("nan"))
        st.plotly_chart(gauge(pv if pv == pv else 0.0,
                              "Prob. of Backtest Overfitting (lower better)",
                              good_high=False), width="stretch")
    st.markdown(
        f"- **Annualised Sharpe:** {dsr.get('sharpe_annual', 0):.2f}  \n"
        f"- **Trials evaluated:** {dsr.get('n_trials', 1)}  \n"
        f"- **Probabilistic Sharpe (vs 0):** {_fmt_pct(dsr.get('psr', 0), 0)}  \n"
        f"- **PBO combinations:** {pbo.get('n_combinations', 0)} over "
        f"{pbo.get('n_configs', 0)} configs  \n\n"
        "_Deflated Sharpe = probability the true Sharpe exceeds what you'd expect "
        "from luck across all trials. PBO = how often the in-sample-best config "
        "underperforms out-of-sample. Lower PBO is better (<50%, ideally <20%)._")

# ------------------------------------------------------------------ #
# Survivorship
# ------------------------------------------------------------------ #
with tabs[3]:
    st.subheader("Survivorship-bias sensitivity")
    sweep = load_survivorship_sweep()
    if sweep.empty:
        st.info("Run `python main.py --survivorship --start-date 2019-01-01 "
                "--end-date 2026-06-01` to generate the haircut sweep (midcap).")
    else:
        fig = go.Figure()
        for col, color in [("excess_vs_NIFTY", BLUE), ("excess_vs_EqualWeight", GREEN)]:
            if col in sweep:
                fig.add_trace(go.Scatter(x=sweep["haircut_pct"], y=sweep[col] * 100,
                                         name=col.replace("excess_vs_", "vs "),
                                         line=dict(color=color, width=2.2)))
        fig.add_hline(y=0, line_dash="dash", line_color=RED)
        fig.update_layout(title="Excess CAGR after annual survivorship haircut",
                          xaxis_title="Haircut (%/yr)", yaxis_title="Excess CAGR (%)",
                          height=380, paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)", font={"color": "#e2e8f0"},
                          margin=dict(l=10, r=10, t=50, b=10))
        fig.update_xaxes(gridcolor="#1e293b"); fig.update_yaxes(gridcolor="#1e293b")
        st.plotly_chart(fig, width="stretch")
        st.caption("Empirical small-cap survivorship bias is ~1-4%/yr. Where a line "
                   "crosses zero is the breakeven haircut for that benchmark.")

# ------------------------------------------------------------------ #
# Live & Targets
# ------------------------------------------------------------------ #
with tabs[4]:
    st.subheader("Current target portfolio")
    targets = load_current_targets(universe)
    if targets.empty:
        st.info(f"Run `python main.py --live-update --live-universe {universe}` to "
                "log today's target portfolio (forward out-of-sample record).")
    else:
        c1, c2 = st.columns([1, 1])
        with c1:
            st.dataframe(targets.assign(weight=targets["weight"].map(lambda w: f"{w:.4f}")),
                         width="stretch", hide_index=True, height=420)
        with c2:
            fig = go.Figure(go.Bar(x=targets["weight"], y=targets["symbol"],
                                   orientation="h", marker_color=ACCENT))
            fig.update_layout(title=f"{len(targets)} holdings (equal-weight)",
                              height=420, paper_bgcolor="rgba(0,0,0,0)",
                              plot_bgcolor="rgba(0,0,0,0)", font={"color": "#e2e8f0"},
                              margin=dict(l=10, r=10, t=50, b=10),
                              yaxis=dict(autorange="reversed"))
            fig.update_xaxes(gridcolor="#1e293b")
            st.plotly_chart(fig, width="stretch")
    live_eq = load_live_equity(universe)
    if not live_eq.empty and len(live_eq) > 2:
        st.subheader("Live forward equity (since inception)")
        st.line_chart(live_eq)
    else:
        st.caption("Forward equity curve populates as live trading days accrue after inception.")

# ------------------------------------------------------------------ #
# Treasury
# ------------------------------------------------------------------ #
with tabs[5]:
    st.subheader("Capital & profit (paper)")
    t = load_treasury(universe)
    kpi_row([
        ("Net invested", f"Rs {t['net_invested']:,.0f}", "Deposits - withdrawals"),
        ("Equity (MTM)", f"Rs {t['equity']:,.0f}", "Cash + marked positions"),
        ("Profit", f"Rs {t['profit']:,.0f}", "Equity - net invested"),
        ("Withdrawable", f"Rs {t['withdrawable']:,.0f}", "Profit above principal"),
    ])
    if t["positions"]:
        st.subheader("Open positions")
        st.dataframe(pd.DataFrame(t["positions"]), width="stretch", hide_index=True)
    st.caption("Profit withdrawal is manual by regulation (no broker payout API). "
               "Use `python main.py --profit-report --trade-universe "
               f"{universe}` for the exact steps.")
    st.warning("Paper-trading figures. Real capital is gated until the forward "
               "track record validates the strategy.")



# ------------------------------------------------------------------ #
# Terminal - single-stock technical analysis (Bloomberg/Perplexity-style)
# ------------------------------------------------------------------ #
with tabs[6]:
    st.subheader("Terminal - single-stock technical analysis")
    syms = available_symbols()
    if not syms:
        st.info("No cached price data. Run `python main.py --collect-data` first.")
    else:
        default = "RELIANCE" if "RELIANCE" in syms else syms[0]
        c1, c2, c3 = st.columns([2, 2, 4])
        sym = c1.selectbox("Ticker", syms, index=syms.index(default))
        lb = c2.selectbox("Lookback", [126, 252, 504, 756], index=2,
                          format_func=lambda d: f"{d//252}y" if d >= 252 else f"{d//21}m")
        df = load_ohlcv(sym, lookback_days=lb)

        if df.empty or len(df) < 30:
            st.warning("Not enough data for this symbol.")
        else:
            ov = ind.compute_overlays(df)
            osc = ind.compute_oscillators(df)
            summ = ind.technical_summary(df)
            last = float(df["Close"].iloc[-1])
            prev = float(df["Close"].iloc[-2])
            chg = last / prev - 1.0
            hi52, lo52 = float(df["High"].tail(252).max()), float(df["Low"].tail(252).min())
            kpi_row([
                (f"{sym} last", f"Rs {last:,.2f}", "Latest close"),
                ("1-day", f"{chg*100:+.2f}%", "Close-over-close"),
                ("52-week range", f"Rs {lo52:,.0f} - Rs {hi52:,.0f}", "Trailing 1-year"),
                ("Technical bias", summ["bias"], f"{summ['buy']} bullish / {summ['sell']} bearish signals"),
            ])

            overlays = c3.multiselect(
                "Overlays", ["SMA20", "SMA50", "SMA200", "EMA21", "Bollinger", "Supertrend", "VWAP"],
                default=["SMA50", "SMA200", "Bollinger"])
            oscs = st.multiselect("Oscillators", ["RSI", "MACD", "ADX", "Stochastic"],
                                  default=["RSI", "MACD"])

            n_osc = len(oscs)
            heights = [0.52, 0.13] + [0.35 / n_osc] * n_osc if n_osc else [0.8, 0.2]
            titles = [f"{sym} price", "Volume"] + oscs
            fig = make_subplots(rows=2 + n_osc, cols=1, shared_xaxes=True,
                                vertical_spacing=0.03, row_heights=heights,
                                subplot_titles=titles)

            fig.add_trace(go.Candlestick(x=df.index, open=df["Open"], high=df["High"],
                                         low=df["Low"], close=df["Close"], name=sym,
                                         increasing_line_color=GREEN, decreasing_line_color=RED),
                          row=1, col=1)
            line_map = {"SMA20": ("SMA20", BLUE), "SMA50": ("SMA50", ACCENT),
                        "SMA200": ("SMA200", "#a855f7"), "EMA21": ("EMA21", "#facc15"),
                        "Supertrend": ("Supertrend", GREEN), "VWAP": ("VWAP", "#f472b6")}
            for label, (col, color) in line_map.items():
                if label in overlays and col in ov and ov[col].notna().any():
                    fig.add_trace(go.Scatter(x=ov.index, y=ov[col], name=label,
                                             line=dict(color=color, width=1.2)), row=1, col=1)
            if "Bollinger" in overlays and "BB_upper" in ov:
                for col, dash in [("BB_upper", "dot"), ("BB_mid", "dash"), ("BB_lower", "dot")]:
                    fig.add_trace(go.Scatter(x=ov.index, y=ov[col], name=col,
                                             line=dict(color=GREY, width=1, dash=dash),
                                             showlegend=False), row=1, col=1)

            vol_colors = [GREEN if c >= o else RED for c, o in zip(df["Close"], df["Open"])]
            fig.add_trace(go.Bar(x=df.index, y=df["Volume"], marker_color=vol_colors,
                                 name="Volume", showlegend=False), row=2, col=1)

            r = 3
            for o in oscs:
                if o == "RSI" and "RSI" in osc:
                    fig.add_trace(go.Scatter(x=osc["RSI"].index, y=osc["RSI"]["RSI14"],
                                             name="RSI", line=dict(color=BLUE, width=1.2)), row=r, col=1)
                    fig.add_hline(y=70, line_dash="dot", line_color=RED, row=r, col=1)
                    fig.add_hline(y=30, line_dash="dot", line_color=GREEN, row=r, col=1)
                elif o == "MACD" and "MACD" in osc:
                    m = osc["MACD"]
                    fig.add_trace(go.Bar(x=m.index, y=m["Hist"], name="Hist",
                                         marker_color=GREY, showlegend=False), row=r, col=1)
                    fig.add_trace(go.Scatter(x=m.index, y=m["MACD"], name="MACD",
                                             line=dict(color=BLUE, width=1.1)), row=r, col=1)
                    fig.add_trace(go.Scatter(x=m.index, y=m["Signal"], name="Signal",
                                             line=dict(color=ACCENT, width=1.1)), row=r, col=1)
                elif o == "ADX" and "ADX" in osc:
                    a = osc["ADX"]
                    fig.add_trace(go.Scatter(x=a.index, y=a["ADX"], name="ADX",
                                             line=dict(color="#facc15", width=1.3)), row=r, col=1)
                    fig.add_trace(go.Scatter(x=a.index, y=a["+DI"], name="+DI",
                                             line=dict(color=GREEN, width=1)), row=r, col=1)
                    fig.add_trace(go.Scatter(x=a.index, y=a["-DI"], name="-DI",
                                             line=dict(color=RED, width=1)), row=r, col=1)
                elif o == "Stochastic" and "Stochastic" in osc:
                    s = osc["Stochastic"]
                    fig.add_trace(go.Scatter(x=s.index, y=s["%K"], name="%K",
                                             line=dict(color=BLUE, width=1.1)), row=r, col=1)
                    fig.add_trace(go.Scatter(x=s.index, y=s["%D"], name="%D",
                                             line=dict(color=ACCENT, width=1.1)), row=r, col=1)
                r += 1

            fig.update_layout(height=300 + 220 * (1 + n_osc), template="plotly_dark",
                              paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                              font={"color": "#e2e8f0"}, margin=dict(l=10, r=10, t=30, b=10),
                              legend=dict(orientation="h", y=1.02), xaxis_rangeslider_visible=False)
            fig.update_xaxes(gridcolor="#1e293b"); fig.update_yaxes(gridcolor="#1e293b")
            st.plotly_chart(fig, width="stretch")

            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("**Technical summary**")
                bias_color = {"Strong Buy": GREEN, "Buy": GREEN, "Neutral": GREY,
                              "Sell": RED, "Strong Sell": RED}.get(summ["bias"], GREY)
                st.markdown(f"### :{'green' if summ['score']>0 else ('red' if summ['score']<0 else 'gray')}[{summ['bias']}]")
                if summ["signals"]:
                    sg = pd.DataFrame([{"signal": k, "reading": v} for k, v in summ["signals"].items()])
                    st.dataframe(sg, width="stretch", hide_index=True, height=260)
            with col_b:
                st.markdown("**Recent candlestick patterns** (last 10 bars)")
                pats = ind.candlestick_patterns(df, lookback=10)
                if pats:
                    st.dataframe(pd.DataFrame(pats), width="stretch", hide_index=True, height=260)
                else:
                    st.caption("No notable candlestick patterns detected recently.")
            st.caption("Indicators are for discretionary analysis; the systematic strategy "
                       "uses only its small validated factor set.")

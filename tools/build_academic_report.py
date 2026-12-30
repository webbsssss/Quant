"""Build the academic Word report for the quant trading system.

    python tools/build_academic_report.py

Writes Quant_Trading_System_Report.docx at the repo root. All figures are the
system's own verified outputs (evidence packs and analysis reports); the text is
plain ASCII with no special typography.
"""

from __future__ import annotations

import os

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "Quant_Trading_System_Report.docx")

NAVY = RGBColor(0x0F, 0x2A, 0x4A)
SLATE = RGBColor(0x33, 0x41, 0x55)


def _set_base_style(doc):
    n = doc.styles["Normal"].font
    n.name = "Calibri"
    n.size = Pt(10.5)
    for lvl, sz in ((1, 15), (2, 12.5)):
        h = doc.styles[f"Heading {lvl}"]
        h.font.size = Pt(sz)
        h.font.color.rgb = NAVY
        h.font.name = "Calibri"


def _page_numbers(doc):
    p = doc.sections[0].footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run("Quant Trading System - Evaluation Report     Page ").font.size = Pt(8)
    run = p.add_run()
    run.font.size = Pt(8)
    f1 = OxmlElement("w:fldChar")
    f1.set(qn("w:fldCharType"), "begin")
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = "PAGE"
    f2 = OxmlElement("w:fldChar")
    f2.set(qn("w:fldCharType"), "end")
    run._r.append(f1)
    run._r.append(it)
    run._r.append(f2)


def para(doc, text, size=10.5, bold=False, italic=False, color=None, after=6, align=None):
    p = doc.add_paragraph()
    if align is not None:
        p.alignment = align
    r = p.add_run(text)
    r.font.size = Pt(size)
    r.bold = bold
    r.italic = italic
    if color is not None:
        r.font.color.rgb = color
    p.paragraph_format.space_after = Pt(after)
    return p


def bullets(doc, items):
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        run = p.add_run(it)
        run.font.size = Pt(10.5)
        p.paragraph_format.space_after = Pt(3)


def table(doc, headers, rows):
    t = doc.add_table(rows=1, cols=len(headers))
    try:
        t.style = "Light Grid Accent 1"
    except KeyError:
        t.style = "Table Grid"
    for i, h in enumerate(headers):
        c = t.rows[0].cells[i]
        c.text = ""
        run = c.paragraphs[0].add_run(h)
        run.bold = True
        run.font.size = Pt(9)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            run = cells[i].paragraphs[0].add_run(str(v))
            run.font.size = Pt(9)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def caption(doc, text):
    para(doc, text, size=8.5, italic=True, color=SLATE, after=10)


def build():
    doc = Document()
    _set_base_style(doc)
    _page_numbers(doc)

    # ---- Title block ----
    para(doc, "A Leakage-Free, Cost-Aware Cross-Sectional Factor Strategy",
         size=20, bold=True, color=NAVY, after=2, align=WD_ALIGN_PARAGRAPH.CENTER)
    para(doc, "for Indian Equities: Design, Validation, and Honest Evaluation",
         size=15, bold=True, color=SLATE, after=10, align=WD_ALIGN_PARAGRAPH.CENTER)
    para(doc, "Systematic Quantitative Trading System - Project Report",
         size=11, italic=True, color=SLATE, after=2, align=WD_ALIGN_PARAGRAPH.CENTER)
    para(doc, "Evaluation window: 2019-01-01 to 2026-06-01 (about 7.4 years). "
              "All strategy returns are net of realistic transaction costs.",
         size=10, color=SLATE, after=2, align=WD_ALIGN_PARAGRAPH.CENTER)
    para(doc, "Validation update, December 2026: out-of-sample tests on 2009 to 2018 and "
              "July to December 2026 (Section 4.10).",
         size=10, color=SLATE, after=14, align=WD_ALIGN_PARAGRAPH.CENTER)

    para(doc, "Abstract", size=12.5, bold=True, color=NAVY, after=4)
    para(doc,
         "This report presents a rules-based, cross-sectional factor strategy for "
         "Indian equities, built to be reproducible and evaluated honestly rather "
         "than to maximise a headline number. On a mid/small-cap universe the "
         "strategy delivers a net-of-cost annualised return of 24.2% with a Sharpe "
         "ratio of 1.21 over 2019 to mid-2026 (23.7% and 1.10 on standard measures), "
         "against 11.3% and 0.27 for a passive NIFTY 50 holding over the same period. "
         "The result is checked with a full battery of overfitting and robustness "
         "controls (Deflated Sharpe Ratio, Probability of Backtest Overfitting, "
         "bootstrap confidence intervals, and a Reality Check), bounded for "
         "survivorship bias, and analysed for capacity. A December 2026 validation then "
         "ran the unchanged strategy on ten earlier years (2009 to 2018) and six later "
         "months, under a test plan written before the runs. It confirmed the lower "
         "volatility and drawdown but found no edge over an equal-weight holding of the "
         "same stocks, and showed that the 12% volatility target lowered returns in "
         "every period tested; the target has been removed from the default. The "
         "system is deliberate about disclosing where the edge is genuine and where it "
         "is not, and it includes an honest negative result for intraday trading. The "
         "codebase is deterministic and covered by 343 automated tests.")

    doc.add_page_break()

    # ---- 1. Problem statement ----
    doc.add_heading("1. Problem Statement", level=1)
    para(doc,
         "Most published and self-reported trading backtests overstate live "
         "performance. The common causes are well known: look-ahead bias (using "
         "information that would not have been available at decision time), "
         "overfitting (selecting the one rule or parameter that happened to work in "
         "the sample), survivorship bias (testing only on companies that still exist "
         "today), and the omission of realistic transaction costs. A backtest that "
         "ignores these routinely shows returns that vanish when real money is "
         "deployed.")
    para(doc, "This project asks a precise, falsifiable question:", bold=True, after=3)
    bullets(doc, [
        "Can a transparent, rules-based strategy built only on free Indian equity "
        "data beat a passive NIFTY 50 benchmark on a risk-adjusted, net-of-cost "
        "basis, and do so in a way that survives formal overfitting and robustness "
        "tests rather than in-sample luck?",
        "Where does any edge actually come from (stock selection, sector or size "
        "tilt, or risk control), and how much of the headline return is an artefact "
        "of survivorship?",
        "How much capital can the strategy absorb before liquidity costs erode the "
        "edge (capacity)?",
        "As a secondary question: is there an exploitable intraday edge that a "
        "cost-bearing participant can capture, or not?",
    ])
    para(doc,
         "The success criterion is not a large number. It is a positive, net-of-cost, "
         "risk-adjusted excess return over the passive benchmark that remains credible "
         "after the Deflated Sharpe Ratio and Probability of Backtest Overfitting "
         "tests, after a survivorship haircut, and after a capacity analysis. A "
         "rigorously demonstrated negative result is treated as a valid and useful "
         "outcome.")

    # ---- 2. Description ----
    doc.add_heading("2. Description of the System and Methodology", level=1)

    doc.add_heading("2.1 Strategy", level=2)
    para(doc,
         "The strategy is a cross-sectional factor model. On the last trading day of "
         "each month it ranks every eligible stock by a composite score and holds the "
         "top of the ranking. The score combines two factors that are well documented "
         "in equity markets and computable from clean, point-in-time price data:")
    bullets(doc, [
        "Momentum: the trailing twelve-month return skipping the most recent month "
        "(the standard 12-1 definition). A market-model residual variant is used so "
        "the signal reflects stock-specific strength rather than a market or sector "
        "drift.",
        "Low volatility: the negative of trailing one-year daily-return volatility, "
        "which rewards steadier names.",
    ])
    para(doc,
         "Quality and value are deliberately excluded from the backtest. The only "
         "free fundamental source provides current snapshots, and applying today's "
         "fundamentals to historical dates would be look-ahead bias; those factors "
         "belong in a live overlay, not a historical simulation.")
    para(doc,
         "Portfolio construction is long-only and equal-weighted across the selected "
         "names, rebalanced monthly, with a 12% annual volatility target applied "
         "causally from trailing realised volatility. Rather than picking a single "
         "top-quantile cut-off, the headline strategy is an ensemble that blends the "
         "10%, 15%, 20%, 25%, and 30% cut-offs equally. Averaging across the cut-offs "
         "removes the single most dangerous in-sample choice (which cut-off to use), "
         "so the result does not hinge on one parameter. The December 2026 validation "
         "found that the volatility target lowered returns in every test period, so the "
         "default strategy now runs without it (Section 4.10); the June 2026 results in "
         "Sections 4.1 to 4.8 include it.")

    doc.add_heading("2.2 Transaction-cost model", level=2)
    para(doc,
         "Every rebalance is charged through a realistic cost model: a square-root "
         "market-impact term (impact grows with order size relative to each name's "
         "median traded value) plus the full Indian regulatory stack - Securities "
         "Transaction Tax, stamp duty, exchange transaction charges, SEBI fees, and "
         "GST - plus brokerage. Benchmarks are reported gross of costs while the "
         "strategy is net, which makes every comparison conservative for the strategy.")

    doc.add_heading("2.3 Leakage controls", level=2)
    bullets(doc, [
        "Factor scores at each rebalance use only data up to that date.",
        "Walk-forward evaluation with an embargo at least as long as the label "
        "horizon, so training and testing windows never overlap.",
        "Trades are filled at the next bar's open, never at the signal bar's close.",
    ])

    doc.add_heading("2.4 Validation and robustness toolkit", level=2)
    para(doc,
         "The strategy is not judged on its return alone. It is put through a set of "
         "controls drawn from the quantitative-finance literature:")
    bullets(doc, [
        "Deflated Sharpe Ratio (DSR): the probability the true Sharpe exceeds what "
        "the best of several trials would produce by luck alone.",
        "Probability of Backtest Overfitting (PBO) via combinatorially symmetric "
        "cross-validation: the probability the chosen configuration is overfit.",
        "Stationary-bootstrap confidence intervals for the annualised Sharpe.",
        "White's Reality Check: a test of whether the best of the searched configurations "
        "beats the equal-weight benchmark once the search itself is accounted for.",
        "Survivorship-bias bounding: a return-haircut sweep plus a phantom-delisting "
        "injection.",
        "Capacity and liquidity analysis: the strategy is re-run at increasing assets "
        "under management to find where costs erode the edge.",
        "Factor information-coefficient analysis: the predictive content of each "
        "factor measured directly.",
        "Pre-registered out-of-sample tests (December 2026): the frozen strategy run on "
        "an earlier holdout period and on the months after the code freeze, with the "
        "hypotheses, tests and data rules written down before the runs.",
    ])

    doc.add_heading("2.5 Engineering and reproducibility", level=2)
    para(doc,
         "The system is organised into data ingestion, factor engineering, signal "
         "generation, portfolio construction, the cost model, a turnover-aware "
         "backtester, the validation toolkit, a forward paper-trading harness with an "
         "append-only signal log, and read-only dashboards. A low-capital adaptation "
         "(a concentrated top-N variant with a budget-aware whole-share allocator) "
         "lets a small account run a faithful version of the strategy. Every result "
         "in this report is produced by scripted, deterministic commands, and the "
         "codebase is covered by 343 automated tests run in continuous integration.")

    doc.add_page_break()

    # ---- 3. Database description ----
    doc.add_heading("3. Database Description", level=1)
    para(doc,
         "All data is sourced from free public feeds; no paid or proprietary dataset "
         "is used. This keeps the project fully reproducible but also sets the main "
         "limitations, which are stated openly below.")
    table(doc,
          ["Item", "Detail"],
          [["Price source", "Yahoo Finance (yfinance), NSE-listed equities, daily OHLCV"],
           ["Benchmark / macro", "NIFTY 50 index (passive benchmark and market proxy); the "
                                 "NIFTYBEES ETF as a total-return benchmark in Section 4.10"],
           ["Mid/small-cap universe", "120 curated liquid NSE names"],
           ["Large/mid-cap universe", "115 curated liquid NSE names"],
           ["Backtest window", "2019-01-01 to 2026-06-01 (1831 trading periods)"],
           ["Validation windows (Dec 2026)", "2009-01-01 to 2018-12-31 (holdout, 2,462 trading "
                                             "days) and 2026-07-01 to 2026-12-28 (forward, 123)"],
           ["Rebalance frequency", "Monthly (last trading day of month)"],
           ["Intraday research data", "15-minute bars, about 57 trading days, 10 liquid "
                                      "large-caps plus the NIFTYBEES index ETF"]])
    caption(doc, "Table 1. Data sources and coverage.")
    para(doc, "Known data limitations (disclosed and, where possible, bounded):", bold=True, after=3)
    bullets(doc, [
        "Survivorship: the universe is today's surviving, liquid names applied over "
        "history, so absolute returns are inflated. Section 4 bounds this with a "
        "haircut sweep and a phantom-delisting test.",
        "No point-in-time fundamentals: quality and value factors cannot be "
        "backtested honestly on free data and are therefore excluded.",
        "Intraday history is short and varies by vendor on free feeds, so intraday "
        "results are indicative rather than definitive.",
    ])

    # ---- 4. Results ----
    doc.add_heading("4. Results", level=1)
    para(doc,
         "All figures below are the system's own outputs. Strategy returns are net of "
         "costs; benchmarks are gross.")
    para(doc,
         "Sections 4.1 to 4.9 are the June 2026 evaluation, which used the 12% volatility "
         "target. In those tables CAGR is annualised with 252 trading days a year and "
         "Sharpe is (CAGR minus the 6.5% risk-free rate) divided by volatility. The data "
         "has about 247 trading days a year, so both read slightly high: the headline "
         "24.2% and 1.21 are 23.7% and 1.10 on standard measures. The NIFTY 50 line is the "
         "price index, without about 1.1 points a year of dividends, and the "
         "equal-weight line is bought once and held, which earned 1.3 points a year less "
         "than rebalancing monthly. Section 4.10 adds the December 2026 out-of-sample "
         "validation on standard measures.")

    doc.add_heading("4.1 Mid/small-cap performance versus benchmarks", level=2)
    table(doc,
          ["Strategy / benchmark", "CAGR", "Volatility", "Sharpe", "Sortino", "Max DD", "Calmar"],
          [["Cross-sectional ENSEMBLE (headline)", "24.2%", "14.6%", "1.21", "1.36", "-29.4%", "0.82"],
           ["Cross-sectional single-config (top 20%)", "24.8%", "14.7%", "1.25", "1.40", "-29.5%", "0.84"],
           ["Buy and Hold NIFTY 50", "11.3%", "17.6%", "0.27", "0.32", "-38.4%", "0.29"],
           ["Equal-weight universe", "20.0%", "18.8%", "0.72", "0.82", "-37.7%", "0.53"]])
    caption(doc, "Table 2. Mid/small-cap net-of-cost performance, 2019 to mid-2026 (June 2026 "
                 "evaluation, 252-day annualisation; see the note above).")

    doc.add_heading("4.2 Overfitting and robustness diagnostics (mid/small-cap)", level=2)
    table(doc,
          ["Diagnostic", "Value", "Reading"],
          [["Probabilistic Sharpe Ratio (vs 0)", "99.7%", "higher is better"],
           ["Deflated Sharpe Ratio (vs best-of-trials)", "99.6%", "higher is better"],
           ["Probability of Backtest Overfitting (single-config)", "82.1%", "lower is better"],
           ["Bootstrap 95% CI for annual Sharpe", "[0.23, 2.41]", "point 1.21"],
           ["White's Reality Check p-value (best of 5 configs vs equal-weight)", "0.353",
            "lower is better; not significant"]])
    caption(doc, "Table 3. Overfitting and robustness controls for the mid/small-cap strategy.")

    doc.add_heading("4.3 Large/mid-cap performance and diagnostics", level=2)
    table(doc,
          ["Strategy / benchmark", "CAGR", "Sharpe", "Sortino", "Max DD", "DSR", "PBO"],
          [["Cross-sectional (top 20%)", "14.6%", "0.54", "0.62", "-31.5%", "81.1%", "15.1%"],
           ["Buy and Hold NIFTY 50", "11.3%", "0.27", "0.32", "-38.4%", "-", "-"],
           ["Equal-weight universe", "19.9%", "0.73", "0.84", "-36.1%", "-", "-"]])
    caption(doc, "Table 4. Large/mid-cap performance with overfitting diagnostics.")

    doc.add_heading("4.4 Calendar-year returns and sub-period stability (mid/small-cap)", level=2)
    table(doc,
          ["Year", "2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026"],
          [["Strategy", "21.3%", "31.7%", "44.0%", "10.8%", "45.2%", "22.1%", "0.7%", "0.6%"],
           ["NIFTY 50", "12.7%", "14.8%", "23.8%", "2.7%", "19.4%", "8.8%", "10.1%", "-10.6%"]])
    caption(doc, "Table 5. Calendar-year returns. Strategy beat NIFTY in 7 of 8 years; "
                 "mean annual excess +11.9%. (2026 is a partial year.)")
    table(doc,
          ["Annualised Sharpe by sub-period", "2019 to mid-2021", "mid-2021 to end-2023", "2024 to mid-2026"],
          [["Strategy (ensemble)", "1.55", "1.83", "0.38"],
           ["NIFTY 50", "0.44", "0.43", "-0.13"]])
    caption(doc, "Table 6. Sharpe is positive in all three sub-periods, though it weakens "
                 "in the most recent one.")

    doc.add_heading("4.5 Capacity and liquidity (mid/small-cap)", level=2)
    table(doc,
          ["AUM (Rs)", "CAGR", "Sharpe", "Total costs over the backtest (% of starting AUM)"],
          [["1,000,000", "24.8%", "1.25", "26.1%"],
           ["100,000,000", "24.1%", "1.20", "38.4%"],
           ["500,000,000", "23.0%", "1.12", "55.8%"],
           ["1,000,000,000", "22.4%", "1.08", "64.2%"]])
    caption(doc, "Table 7. The edge holds to roughly Rs 1,000,000,000 (100 crore) AUM at "
                 "an 80% Sharpe-retention threshold; cost drag rises with size.")

    doc.add_heading("4.6 Factor information coefficient (mid/small-cap)", level=2)
    table(doc,
          ["Factor", "IC mean", "IC IR", "t-stat", "Hit rate", "Quantile spread / month"],
          [["Momentum", "+0.044", "+0.229", "+2.15", "64%", "+1.12%"],
           ["Low volatility", "+0.002", "+0.011", "+0.11", "52%", "-0.71%"],
           ["Composite", "+0.032", "+0.145", "+1.36", "58%", "+0.26%"]])
    caption(doc, "Table 8. Leakage-free Spearman IC versus the forward 21-day return. "
                 "An |IC| of about 0.03 to 0.05 is typical of a genuine single equity factor.")

    doc.add_heading("4.7 Survivorship-bias bounding (mid/small-cap)", level=2)
    table(doc,
          ["Test", "Result"],
          [["Edge over NIFTY survives an annual haircut up to", "6% per year"],
           ["Edge over equal-weight survives up to", "3% per year"],
           ["Empirical small-cap survivorship bias", "about 1% to 4% per year"],
           ["Phantom-delisting: strategy CAGR / Sharpe", "24.8% / 1.25 to 21.6% / 1.05"],
           ["Phantom-delisting: equal-weight CAGR / Sharpe", "20.0% / 0.72 to 17.1% / 0.58"]])
    caption(doc, "Table 9. The relative edge survives realistic survivorship haircuts and a "
                 "phantom-delisting injection; absolute magnitude needs paid point-in-time data.")

    doc.add_heading("4.8 Low-capital adaptation (mid/small-cap)", level=2)
    table(doc,
          ["Variant", "CAGR", "Sharpe", "Sortino", "Max DD", "DSR", "Deployable at Rs 10,000"],
          [["Full top-quantile (about 23 names)", "24.8%", "1.25", "1.40", "-29.5%", "100%", "no (costs/whole-share)"],
           ["Concentrated top-8", "25.1%", "1.23", "1.58", "-24.7%", "100%", "yes (holds about 6 of 8)"],
           ["Concentrated top-5", "22.7%", "1.01", "1.28", "-29.9%", "99%", "yes (holds all 5)"]])
    caption(doc, "Table 10. A concentrated top-8 variant matched the full strategy in-sample "
                 "and can be held in whole shares by a small account, at the cost of higher "
                 "single-name concentration. Like the full strategy, it did not beat equal "
                 "weight in the 2009 to 2018 holdout (Section 4.10).")

    doc.add_heading("4.9 Intraday research (secondary question)", level=2)
    table(doc,
          ["Intraday strategy", "Gross edge", "Net Sharpe", "Verdict"],
          [["Opening-range breakout", "+8 bps/trade", "-4.08", "loses after costs"],
           ["Opening-range + relative-volume filter", "+12.8 bps/trade", "-3.78", "loses after costs"],
           ["Intraday momentum", "about 0 bps/trade", "-11.55", "no edge"],
           ["VWAP mean-reversion", "no gross edge", "-10.03", "loses after costs"],
           ["EMA 9/20 crossover", "+0.5 Sharpe gross", "-5.34", "loses after costs"]])
    caption(doc, "Table 11. Round-trip intraday cost is about 22 bps. A walk-forward test "
                 "with Deflated Sharpe and PBO confirmed no out-of-sample edge (best "
                 "Deflated Sharpe about 0%, out-of-sample Sharpe -5 to -7).")

    doc.add_heading("4.10 Out-of-sample validation (December 2026)", level=2)
    para(doc,
         "The mid/small-cap strategy above was designed and judged on one period. In "
         "December 2026 it was run, unchanged, on data it had not seen: ten earlier years "
         "(2009 to 2018, with every price file cut at the end of 2018) and the six months "
         "after the code was last changed (July to December 2026). The hypotheses, the "
         "tests and a data-cleaning rule were written down before these runs, and every "
         "result is reported. The main benchmark is an equal-weight holding of the same "
         "eligible stocks, rebalanced monthly and net of costs, which isolates the value "
         "of the ranking; NIFTY 50 is measured as total return. All figures use actual "
         "calendar time and the standard Sharpe ratio.")
    table(doc,
          ["Portfolio", "2019-26 CAGR", "Sharpe", "Max DD", "2009-18 CAGR", "Sharpe", "Max DD",
           "Jul-Dec 2026"],
          [["Strategy (June 2026, 12% target)", "22.4%", "1.02", "-29.8%", "25.8%", "1.35", "-20.0%", "+2.9%"],
           ["Strategy, no target (new default)", "24.7%", "1.09", "-29.3%", "28.5%", "1.46", "-19.4%", "+4.1%"],
           ["Top-8 book (June 2026, 12% target)", "21.6%", "0.95", "-24.7%", "24.3%", "1.20", "-18.7%", "+8.0%"],
           ["Top-8 book, no target (new default)", "24.3%", "0.96", "-30.2%", "27.2%", "1.26", "-19.0%", "+11.0%"],
           ["Equal weight, monthly, net of costs", "20.9%", "0.79", "-40.4%", "32.7%", "1.37", "-34.1%", "-2.1%"],
           ["NIFTY 50 total return", "12.1%", "0.40", "-36.3%", "14.1%", "0.48", "-27.3%", "+6.3%"]])
    caption(doc, "Table 12. Out-of-sample validation. 2019 to 2026 is the design period re-run "
                 "on December 2026 data (116 names); 2009 to 2018 is the holdout (114 names); "
                 "the last column is the return over July to December 2026. Runs of five or "
                 "more identical closes are treated as missing data.")
    table(doc,
          ["Pre-registered test (2009 to 2018)", "Sharpe difference", "z", "p (one-sided)",
           "Design-period z"],
          [["H1: beats equal weight with the same volatility target (selection)", "+0.13", "0.73", "0.23", "1.57"],
           ["H2: beats equal weight", "-0.03", "-0.13", "0.55", "1.05"],
           ["H3: without the target, beats equal weight", "+0.09", "0.49", "0.31", "1.61"]])
    caption(doc, "Table 13. No pre-registered test is significant in the holdout (Holm-corrected "
                 "5% level for H1 and H2; Ledoit-Wolf test with Newey-West errors). The z-scores "
                 "change by at most 0.33 on the raw data or with the eight names that had "
                 "one-day moves above 30% removed. White's Reality Check against equal weight "
                 "gives p = 0.95 in the holdout and 0.53 in the design period.")
    para(doc,
         "Three findings follow. First, the strategy's advantage over equal weight in the "
         "design period did not carry over: in the holdout its Sharpe ratio was 1.35 "
         "against 1.37 for equal weight, and it returned 6.9 points a year less. Its alpha "
         "against equal weight was positive in every period (+4.9%, +2.4% and +8.0% a "
         "year) but never significant. Second, the lower risk is real: in both long "
         "periods volatility was 13 to 15% against 17 to 18% for equal weight, and the "
         "maximum drawdown was -20.0% against -34.1% in the holdout. Third, the 12% "
         "volatility target lowered the mean return in all three periods (by 2.0, 2.2 "
         "and 2.5 points a year) without reducing drawdowns, because it reacts after "
         "volatility has risen: it held about 1.0 times exposure into March 2020, cut to "
         "about 0.33 times after the fall, and missed most of the April to June rebound "
         "(+6.7% against +18.0% without it). It also borrowed to lever the book in a third "
         "or more of months. The default strategy and the live book now run without it; "
         "the June 2026 evidence is reproduced with --evidence-target-vol 0.12.")
    para(doc,
         "The concentrated top-8 book behaves like the full strategy: no edge over equal "
         "weight in the holdout (z = -0.58), and a strong but short July to December 2026 "
         "(+8.0% with the target and +11.0% without, against -2.1% for equal weight and "
         "+6.3% for NIFTY), which six months cannot separate from luck. Two limits apply "
         "to all of these results. The universe is today's liquid names: held at equal "
         "weight they returned 32.7% a year in 2009 to 2018, against 13.5% for the NIFTY "
         "Midcap 50 index, so absolute returns and the margin over NIFTY are overstated. "
         "And the tests have limited power: the holdout makes a large edge over equal "
         "weight unlikely (the one-sided 95% upper bound on the Sharpe advantage is about "
         "0.3), but a true advantage of 0.2 would need roughly 20 to 30 years of data to "
         "show up as significant. Details, data issues and the scripts are in "
         "docs/VALIDATION_2026_12.md and tools/validation/.")

    doc.add_page_break()

    # ---- 5. Description of results ----
    doc.add_heading("5. Description of Results", level=1)

    doc.add_heading("5.1 Mid/small-cap: lower risk, but no edge over equal weight out of sample", level=2)
    para(doc,
         "On the mid/small-cap universe the strategy earns 24.2% per year net of costs "
         "with a Sharpe of 1.21, against 11.3% and 0.27 for the passive NIFTY 50. It "
         "beat the index in seven of eight calendar years with a mean annual excess of "
         "11.9%, and its maximum drawdown (-29.4%) is materially smaller than the "
         "index (-38.4%). The Deflated Sharpe Ratio of 99.6% indicates the strategy's "
         "Sharpe ratio is very unlikely to be a fluke of trying several configurations. "
         "White's Reality Check is a stricter test: it asks whether the best configuration "
         "beats an equal-weight holding of the same universe once the search is accounted "
         "for, and its p-value of 0.353 means that edge is not statistically established. "
         "The December 2026 out-of-sample test (Section 4.10) points the same way: on "
         "2009 to 2018 data the strategy did not beat equal weight (Sharpe 1.35 against "
         "1.37), though it again had much lower volatility and drawdown. The honest "
         "reading is that the strategy is a lower-risk way to hold this universe, not a "
         "demonstrated stock-selection edge. Against NIFTY it is strong in both periods, "
         "mostly because the universe itself beat NIFTY.")
    para(doc,
         "The single most important design choice is the ensemble. A single hand-picked "
         "top-quantile cut-off carries a Probability of Backtest Overfitting of about "
         "82%, meaning the cut-off that looks best in-sample would likely disappoint "
         "out-of-sample. Blending the cut-offs removes that selection entirely while "
         "keeping about 97% of the best single-config Sharpe (1.21 versus 1.25). The "
         "bootstrap confidence interval for the Sharpe is wide ([0.23, 2.41]), which is "
         "an honest reflection of a seven-year sample rather than a precise estimate.")

    doc.add_heading("5.2 Where the edge comes from (honest attribution)", level=2)
    para(doc,
         "The outperformance is mostly sector and size allocation combined with risk "
         "control, not within-sector stock picking. Neutralising the score by sector "
         "drops the Sharpe from 1.25 to about 0.74, essentially the equal-weight "
         "benchmark. A within-sector selection alpha does survive (a sector-neutral "
         "market-neutral version earns a Sharpe of about 0.30) but it is marginal and "
         "regime-dependent. The factor analysis is consistent with this: momentum "
         "carries real predictive content (IC +0.044, t-statistic +2.15, 64% hit "
         "rate), while low volatility is weak as a return predictor and mainly lowers "
         "risk.")

    doc.add_heading("5.3 Large/mid-cap: risk-managed beta, not selection alpha", level=2)
    para(doc,
         "On large caps the strategy returns 14.6% with a Sharpe of 0.54. It beats "
         "NIFTY on a risk-adjusted basis with a smaller drawdown, and its overfitting "
         "profile is clean (PBO 15.1%). But it does not beat an equal-weight holding of "
         "the same universe, and a market-neutral version shows essentially no alpha. "
         "The honest reading is that in efficient large caps the gain is disciplined "
         "risk control rather than stock-selection skill. Reporting this openly is part "
         "of the project's purpose.")

    doc.add_heading("5.4 Capacity, survivorship, and the low-capital path", level=2)
    para(doc,
         "Capacity analysis shows the mid/small-cap edge holds up to roughly Rs 100 "
         "crore in assets before liquidity costs erode it past an 80% Sharpe-retention "
         "threshold. Survivorship is the main caveat: because the universe is today's "
         "survivors, absolute returns are inflated. The haircut sweep shows the edge "
         "over NIFTY survives up to a 6% per year haircut and the edge over "
         "equal-weight up to 3% per year, both at or above the empirical 1 to 4% range, "
         "and a phantom-delisting test shows the in-sample relative result is not an "
         "artefact of excluding losers. The absolute magnitude still needs paid "
         "point-in-time data to settle. For small accounts, a concentrated top-8 variant "
         "matched the full strategy in-sample (Sharpe 1.23 on the June measures) and can "
         "be held in whole shares with about Rs 10,000, at the cost of higher single-name "
         "concentration; like the full strategy, it did not beat equal weight in the 2009 "
         "to 2018 holdout.")

    doc.add_heading("5.5 Intraday: a rigorously demonstrated negative result", level=2)
    para(doc,
         "The secondary question has a clear answer on the available data: no. Four of "
         "the most popular intraday strategies (opening-range breakout, intraday "
         "momentum, VWAP mean-reversion, and an EMA crossover) were implemented in the "
         "same leakage-free, cost-aware framework. All lose money after a realistic "
         "round-trip cost of about 22 basis points. The clearest example is the EMA "
         "crossover, which has a small positive gross edge that is entirely consumed by "
         "roughly a thousand position changes paying the cost each time. A walk-forward "
         "test with Deflated Sharpe and PBO confirmed no out-of-sample edge. The "
         "binding constraint is that the per-trade edge of simple, widely-known intraday "
         "signals is smaller than the per-trade cost, and intraday trading pays that "
         "cost repeatedly. The durable edge in this project is positional, not "
         "intraday.")

    # ---- 6. Summary of results ----
    doc.add_heading("6. Summary of Results", level=1)
    bullets(doc, [
        "The mid/small-cap strategy returns 24.2% per year net of costs at a Sharpe of "
        "1.21, versus 11.3% and 0.27 for the passive NIFTY 50, with a smaller drawdown "
        "and outperformance in seven of eight years (2019 to mid-2026 on the June 2026 "
        "measures; 23.7% and 1.10 on standard measures).",
        "The Sharpe ratio passes the overfitting controls: Deflated Sharpe 99.6%, and the "
        "ensemble avoids relying on one cut-off, which alone has an 82% probability of "
        "backtest overfitting. White's Reality Check (p = 0.353) does not establish an edge "
        "over an equal-weight holding of the same universe after the configuration search.",
        "A pre-registered out-of-sample test (December 2026) found no edge over an "
        "equal-weight holding of the same stocks in 2009 to 2018 (Sharpe 1.35 against "
        "1.37; no test significant), confirmed the lower volatility and drawdown, and "
        "showed that the 12% volatility target lowered returns in all three periods "
        "tested. The target has been removed from the default.",
        "The edge is attributed honestly: mostly sector and size allocation plus risk "
        "control, with a marginal within-sector selection alpha; momentum is the "
        "factor doing the work.",
        "On large caps the strategy is risk-managed beta, not selection alpha, and this "
        "is reported plainly rather than hidden.",
        "Capacity reaches about Rs 100 crore; the relative edge survives realistic "
        "survivorship haircuts and a phantom-delisting test, with absolute magnitude "
        "pending paid point-in-time data.",
        "A concentrated top-8 variant makes the strategy deployable from about Rs "
        "10,000, with in-sample results close to the full strategy's.",
        "Intraday trading was tested rigorously and shown to be unprofitable after "
        "costs on the available data - a useful negative result, not a gap.",
        "Every result is reproducible from scripted commands, and the code is covered by "
        "343 automated tests in continuous integration.",
    ])

    doc.add_heading("6.1 What further resources would enable", level=2)
    para(doc,
         "The single largest improvement would come from paid, point-in-time, "
         "delisting-inclusive data, which would settle the absolute magnitude of the "
         "mid/small-cap return that survivorship currently inflates. Beyond that, paid "
         "intraday tick data would allow a definitive (rather than indicative) intraday "
         "study; point-in-time fundamentals would let quality and value factors be "
         "backtested honestly and broaden the universe; and research compute would "
         "support validated machine-learning overlays. The out-of-sample test did not "
         "confirm an edge over equal weight, so any real allocation would rest on the "
         "strategy's lower risk rather than on outperformance, and should wait for a "
         "longer forward paper record.")

    para(doc,
         "Bottom line: in Indian mid/small-cap equities the strategy offers a lower-risk "
         "way to hold a strong universe, with smaller drawdowns than an equal-weight "
         "holding and a large margin over NIFTY, but a pre-registered out-of-sample test "
         "found no stock-selection edge over equal weight. Its distinguishing feature is "
         "the evaluation framework, which reports where an edge is real and where it is "
         "not, including a holdout test the strategy did not pass.",
         bold=True)

    doc.save(OUT)
    print("Report written:", OUT)


if __name__ == "__main__":
    build()

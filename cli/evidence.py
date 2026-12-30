"""CLI pipeline stage: trading-system command implementations."""
import json
import logging
import os

import pandas as pd

from cli import BASE_DIR
from cli.analysis import run_cross_sectional_report
from cli.common import _json_safe, _strategy_profile
from src.tearsheet import annual_returns_table, build_tearsheet, subperiod_table

logger = logging.getLogger(__name__)

def resolve_target_vol(profile_target_vol, override=None):
    """Volatility target for the evidence pack: None uses the universe profile's
    setting, 0 (or less) turns the overlay off, a positive value is used as given."""
    if override is None:
        return profile_target_vol
    return float(override) if override > 0 else None


def run_evidence_pack(start_date, end_date, universe="extended", cs_ensemble=False,
                      target_vol=None):
    """Reproducible evidence pack: runs the canonical strategy for a universe,
    then assembles a tearsheet, calendar-year + sub-period stability tables, a
    survivorship-haircut bound, and a consolidated EVIDENCE file with the exact
    reproduction command and honest, universe-specific caveats.

    target_vol: None = the universe profile's overlay setting (none for midsmall
    since the December 2026 validation); 0 = off; e.g. 0.12 reproduces the June
    2026 mid/small-cap evidence, which used a 12% target.
    """
    logger.info("=" * 60)
    logger.info(f"STEP: REPRODUCIBLE EVIDENCE PACK ({universe})")
    logger.info("=" * 60)

    _, _, prof_cfg, cost_tier = _strategy_profile(universe)
    tv = resolve_target_vol(prof_cfg.target_vol, target_vol)
    is_mid = (universe == "midsmall")
    label = "midsmall" if is_mid else "extended"
    suffix = f"_{label}"
    univ_name = "Mid/Small-cap" if is_mid else "Large/Mid-cap (extended)"
    repro_cmd = (f"python main.py --evidence-pack --evidence-universe {universe} "
                 f"--start-date {start_date} --end-date {end_date}")
    if target_vol is not None:
        repro_cmd += f" --evidence-target-vol {target_vol:g}"

    report = run_cross_sectional_report(
        start_date=start_date, end_date=end_date,
        long_short=False, target_vol=tv, top_quantile=0.20,
        residual_momentum=True, sector_neutral=prof_cfg.sector_neutral,
        universe=universe, cost_tier=cost_tier, cs_ensemble=cs_ensemble,
    )
    if report is None or not report.curves:
        logger.error("Evidence pack aborted - strategy produced no curves.")
        return None

    results_dir = os.path.join(BASE_DIR, "data", "results")
    os.makedirs(results_dir, exist_ok=True)

    curves = report.curves
    png_path = os.path.join(results_dir, f"tearsheet{suffix}.png")
    chart = build_tearsheet(curves, png_path, rf_annual=report.rf_annual,
                            title=f"{univ_name} Factor Strategy - Tearsheet")

    annual = annual_returns_table(curves)
    subper = subperiod_table(curves, rf_annual=report.rf_annual, n_periods=3)
    primary = list(curves.keys())[0]
    bench = "Buy&Hold NIFTY 50"

    from src.benchmark import _markdown_table
    from src.survivorship import breakeven_haircut, survivorship_sweep

    def _pct(df):
        d = df.copy()
        for c in d.columns:
            d[c] = (d[c] * 100).map(lambda v: f"{v:.1f}%" if pd.notna(v) else "-")
        return d

    beats = ""
    if not annual.empty and primary in annual.columns and bench in annual.columns:
        diff = (annual[primary] - annual[bench]).dropna()
        wins = int((diff > 0).sum())
        beats = (f"\nStrategy beat NIFTY in **{wins}/{len(diff)}** calendar years "
                 f"(mean annual excess **{diff.mean()*100:+.1f}%**).\n")

    # Survivorship-haircut bound from the curves already computed.
    sweep_bench = {}
    if bench in curves:
        sweep_bench["NIFTY"] = curves[bench]
    ewk = "Equal-weight B&H (universe)"
    if ewk in curves:
        sweep_bench["EqualWeight"] = curves[ewk]
    sweep = survivorship_sweep(curves[primary], sweep_bench, report.rf_annual,
                               haircuts=[0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
    be_nifty = breakeven_haircut(sweep, "excess_vs_NIFTY") if "NIFTY" in sweep_bench else float("nan")
    be_ew = breakeven_haircut(sweep, "excess_vs_EqualWeight") if "EqualWeight" in sweep_bench else float("nan")

    def _be(x):
        return f"{x:.0f}%/yr" if (x == x) else "0%/yr (does not beat at any haircut)"

    lines = [
        f"# Evidence Pack - Cross-Sectional Factor Strategy ({univ_name}, India)",
        "",
        "## How to reproduce",
        "```bash",
        repro_cmd,
        "```",
        f"Deterministic given the cached price data in `data/stocks/` and "
        f"`data/macro/nifty50_index.csv`. Strategy: residual-momentum + low-vol"
        f"{', sector-neutral' if prof_cfg.sector_neutral else ''}, long-only, "
        f"{'top-quantile ENSEMBLE (blend of 10-30%)' if cs_ensemble else 'top 20%'}, "
        f"{f'{tv:.0%} vol target' if tv else 'no volatility overlay'}, monthly rebalance; "
        f"{cost_tier}-cap cost tier. Benchmarks gross of costs; strategy net.",
        "",
        report.to_markdown("Headline performance & overfitting diagnostics").split("\n", 1)[1],
    ]
    if cs_ensemble:
        tbl = report.table()
        single = next((k for k in curves if k.endswith("[single-config]")), None)
        sr_ens = float(tbl.loc[primary, "sharpe"])
        sr_single = float(tbl.loc[single, "sharpe"]) if single else float("nan")
        pbo = report.pbo.get("pbo", float("nan"))
        lines += [
            "## Why the ensemble is the headline",
            "",
            "The headline strategy is the **top-quantile ensemble** - an equal blend "
            "of the 10/15/20/25/30% cut-offs - not a single hand-picked quantile. On "
            "this universe the *single-config* quantile choice carries a **Probability "
            f"of Backtest Overfitting of {pbo:.0%}**: the estimated chance that the "
            "cut-off that looks best in-sample ranks below the median out-of-sample. "
            "The ensemble removes that choice. Its Sharpe is "
            f"{sr_ens:.2f}, against {sr_single:.2f} for the top-20% single config, "
            "which is retained below for comparison; see the sub-period stability "
            "table for the robustness payoff.",
            "",
        ]
    lines += [
        "## Calendar-year returns",
        "",
    ]
    if not annual.empty:
        disp = _pct(annual)
        disp.index = disp.index.astype(str)
        disp.index.name = "year"
        lines += _markdown_table(disp) + ["", beats]
    if not subper.empty:
        sp = subper.round(2)
        sp.index.name = "curve"
        lines += ["## Sub-period stability (annualised Sharpe)", ""]
        lines += _markdown_table(sp.where(sp.notna(), other="-")) + [""]
    lines += [
        "## Survivorship-bias bound",
        "",
        f"- Edge over **NIFTY** survives an annual survivorship haircut up to "
        f"**{_be(be_nifty)}**.",
        f"- Edge over **equal-weight** survives up to **{_be(be_ew)}** "
        f"(empirical small-cap survivorship is ~1-4%/yr).",
        "- Full sweep + phantom-delisting test: `python main.py --survivorship`.",
        "",
    ]
    if chart:
        lines += ["## Tearsheet", "", f"![tearsheet](tearsheet{suffix}.png)", ""]

    if is_mid:
        caveats = [
            "- **The edge is mostly sector/size allocation + risk control, not "
            "within-sector stock selection.** Sector-neutralizing the scores "
            "drops the long-only Sharpe from 1.25 to ~0.74 - essentially the "
            "equal-weight benchmark (0.72) - so the outperformance comes from "
            "tilting into trending, lower-volatility sectors plus the universe's "
            "size tilt. A within-sector selection alpha survives (sector-neutral "
            "market-neutral long/short Sharpe ~0.30) but it is marginal and "
            "regime-dependent (negative in one of three sub-periods). Full "
            "attribution: `data/results/SECTOR_ATTRIBUTION.md`.",
            "- **Survivorship is the main caveat and is worse for midcaps:** the "
            "universe is current survivors, so absolute returns are inflated. The "
            "haircut bound above brackets it; the relative edge is robust "
            "(phantom-delisting test), but absolute magnitude needs paid "
            "point-in-time data to confirm.",
            "- **Capacity-constrained:** midcap liquidity limits deployable AUM.",
        ]
    else:
        caveats = [
            "- **Risk-managed beta, not selection alpha.** Beats NIFTY on a "
            "risk-adjusted basis with lower drawdown, but the market-neutral "
            "long/short shows ~zero alpha. The edge is disciplined risk control.",
            "- **Does not beat equal-weight** of the same universe on return.",
            "- **Survivorship:** current liquid set applied historically; mild "
            "for large caps (NIFTY breakeven above is well outside the 1-4% range).",
        ]
    lines += [
        "## Honest caveats (read before believing any number)",
        "",
    ] + caveats + [
        "- **No look-ahead:** walk-forward embargo >= label horizon, signals "
        "filled at next-bar open, factor scores use only data up to each rebalance.",
        "- **Costs:** market-impact + full Indian regulatory costs charged on "
        "turnover; benchmarks are gross (conservative for the strategy).",
        "",
    ]
    evidence_md = "\n".join(lines)
    with open(os.path.join(results_dir, f"EVIDENCE{suffix}.md"), "w", encoding="utf-8") as f:
        f.write(evidence_md)
    annual.to_csv(os.path.join(results_dir, f"annual_returns{suffix}.csv"))

    # Machine-readable summary for the dashboard.
    equity_curves = {name: {str(d.date()): float(v) for d, v in eq.dropna().items()}
                     for name, eq in curves.items()}
    payload = {
        **report.to_dict(),
        "universe": label,
        "cost_tier": cost_tier,
        "start_date": str(start_date),
        "end_date": str(end_date),
        "survivorship": {"breakeven_nifty_pct": (be_nifty if be_nifty == be_nifty else None),
                         "breakeven_ew_pct": (be_ew if be_ew == be_ew else None)},
        "tearsheet": f"tearsheet{suffix}.png",
        "equity_curves": equity_curves,
    }
    with open(os.path.join(results_dir, f"evidence_{label}.json"), "w") as f:
        json.dump(payload, f, indent=2, default=_json_safe)

    logger.info(f"Evidence pack written: {os.path.join(results_dir, f'EVIDENCE{suffix}.md')}")
    if chart:
        logger.info(f"Tearsheet chart: {chart}")
    logger.info(f"Survivorship breakeven vs NIFTY {_be(be_nifty)}, vs EqualWeight {_be(be_ew)}")
    logger.info(f"Reproduce with: {repro_cmd}")
    return report



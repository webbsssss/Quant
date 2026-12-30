"""
Quant trading system CLI entry point (thin dispatcher).

Pipeline stages live in the cli/ package; this module wires argparse
to them and handles one-off data-collection / UI-launch steps.
"""

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

import argparse
import logging
import subprocess
from datetime import datetime, timedelta

import pandas as pd

from cli.analysis import (
    run_capacity_analysis,
    run_cross_sectional_report,
    run_factor_ic_analysis,
    run_survivorship_analysis,
)

# CLI stage functions (defined in cli/ package)
from cli.backtest import (
    run_benchmark,
    run_ml_backtest,
    run_momentum_backtest,
    run_walk_forward_backtest,
)
from cli.evidence import run_evidence_pack
from cli.live import run_live_trade, run_live_update, run_paper_trading, run_treasury
from cli.sentiment import run_update_sentiment
from src.data_collection import IndianMarketDataCollector
from src.feature_engineering import FeatureEngineer
from src.ml_models import train_models_for_symbol

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("quant_trading.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("main")

def main():
    parser = argparse.ArgumentParser(description="Indian Stock Market Quant Trading System CLI")
    parser.add_argument("--collect-data", action="store_true", help="Fetch market and macro data from yfinance and APIs")
    parser.add_argument("--process-features", action="store_true", help="Calculate technical and macro features")
    parser.add_argument("--train-models", action="store_true", help="Train predictive models")
    parser.add_argument("--backtest", action="store_true", help="Run historical model backtest (single train/test split)")
    parser.add_argument("--walk-forward", action="store_true", help="Run walk-forward backtest (rolling re-train, the honest version)")
    parser.add_argument("--benchmark", action="store_true", help="Run walk-forward and produce a benchmark report (vs NIFTY/equal-weight/momentum) with Deflated Sharpe + PBO")
    parser.add_argument("--cross-sectional", action="store_true", help="Run the cross-sectional factor strategy (momentum + low-vol) with full benchmark + DSR/PBO report")
    parser.add_argument("--evidence-pack", action="store_true", help="Reproducible evidence pack: canonical strategy + tearsheet + annual/sub-period tables + EVIDENCE.md")
    parser.add_argument("--evidence-universe", type=str, default="extended", choices=["extended", "midsmall"], help="Universe for the evidence pack")
    parser.add_argument("--evidence-target-vol", type=float, default=None, help="Evidence-pack volatility target. Default: the universe profile's setting (off for midsmall since the Dec 2026 validation, 12%% for extended). 0.12 reproduces the June 2026 mid/small-cap evidence; 0 = off")
    parser.add_argument("--live-update", action="store_true", help="Advance the forward out-of-sample track record (refresh prices, log today's target, update live curve)")
    parser.add_argument("--live-universe", type=str, default="extended", choices=["extended", "midsmall"], help="Universe for the live forward tracker")
    parser.add_argument("--live-no-refresh", action="store_true", help="Live update without network price refresh (use cached data)")
    parser.add_argument("--live-capture-sentiment", action="store_true", help="Also capture news sentiment during the live update")
    parser.add_argument("--survivorship", action="store_true", help="Survivorship-bias sensitivity analysis on the midcap strategy (haircut sweep + phantom delistings)")
    parser.add_argument("--capacity", action="store_true", help="Capacity/liquidity analysis: sweep AUM through the impact-cost model and report where net Sharpe decays")
    parser.add_argument("--capacity-universe", type=str, default="midsmall", choices=["extended", "midsmall"], help="Universe for the capacity analysis")
    parser.add_argument("--factor-ic", action="store_true", help="Factor IC analysis: leakage-free Spearman IC of each factor vs forward returns (+ quantile spread, decay)")
    parser.add_argument("--factor-ic-universe", type=str, default="midsmall", choices=["extended", "midsmall"], help="Universe for the factor IC analysis")
    # --- Live trading workflow (paper by default; real broker gated) ---
    parser.add_argument("--live-trade", action="store_true", help="Run one execution cycle: strategy targets -> risk-checked orders (DRY-RUN unless --execute)")
    parser.add_argument("--broker", type=str, default="paper", choices=["paper", "zerodha", "dhan"], help="Execution broker (paper simulates; zerodha/dhan are real and gated)")
    parser.add_argument("--execute", action="store_true", help="Actually place orders (default is dry-run planning only)")
    parser.add_argument("--i-understand-live", action="store_true", help="Required acknowledgement to route REAL orders via a live broker")
    parser.add_argument("--trade-universe", type=str, default=None, choices=["extended", "midsmall"], help="Which strategy's targets to trade (defaults to --live-universe when not set)")
    parser.add_argument("--max-holdings", type=int, default=None, help="Cap the LIVE/paper book to the top-N names by score (low-capital concentrated variant; default top-8 for midsmall). Does not affect the evidence pack.")
    parser.add_argument("--deposit", type=float, default=None, help="Record a capital deposit (INR) into the account ledger")
    parser.add_argument("--withdraw", type=float, default=None, help="Record a manual withdrawal (INR) you performed in the broker app")
    parser.add_argument("--profit-report", action="store_true", help="Show equity vs invested capital and withdrawable profit (with manual payout steps)")
    parser.add_argument("--cs-long-short", action="store_true", help="Cross-sectional: dollar-neutral long/short instead of long-only")
    parser.add_argument("--cs-target-vol", type=float, default=0.12, help="Cross-sectional annualised volatility target (0 to disable)")
    parser.add_argument("--cs-top-quantile", type=float, default=0.20, help="Cross-sectional headline top-quantile (e.g. 0.20 = top 20%%)")
    parser.add_argument("--cs-residual-momentum", action="store_true", help="Cross-sectional: use market-model residual (idiosyncratic) momentum")
    parser.add_argument("--cs-sector-neutral", action="store_true", help="Cross-sectional: demean scores within sector before ranking")
    parser.add_argument("--cs-use-sentiment", action="store_true", help="Cross-sectional: apply the point-in-time news-sentiment soft overlay")
    parser.add_argument("--cs-sentiment-weight", type=float, default=0.5, help="Cross-sectional: weight of the sentiment overlay z-score")
    parser.add_argument("--cs-universe", type=str, default="extended", choices=["extended", "midsmall"], help="Cross-sectional universe: large/mid-cap 'extended' or 'midsmall'")
    parser.add_argument("--cs-ensemble", action="store_true", help="Cross-sectional: use the top-quantile factor-config ensemble (blends quantiles; robust to the quantile choice - recommended for midcaps where the quantile PBO is high)")
    parser.add_argument("--cs-cost-tier", type=str, default="large", choices=["large", "mid", "small"], help="Cross-sectional liquidity/cost tier for impact model")
    parser.add_argument("--update-sentiment", action="store_true", help="Fetch + score + append today's news sentiment (point-in-time store)")
    parser.add_argument("--sentiment-backend", type=str, default="lexicon", choices=["lexicon", "finbert", "llm"], help="Sentiment scoring backend (llm = validated LLM overlay, falls back to lexicon if no provider key)")
    parser.add_argument("--rebalance-freq", type=str, default="QS", help="Walk-forward rebalance frequency (pandas alias, e.g. 'QS', 'MS', '6MS')")
    parser.add_argument("--train-window-days", type=int, default=None, help="Walk-forward training window length in days (None = expanding)")
    parser.add_argument("--horizon", type=int, default=20, help="Forward-return prediction horizon in trading days")
    parser.add_argument("--tune-once", action="store_true", help="In walk-forward, tune hyperparams ONCE on first window then reuse")
    parser.add_argument("--signal-threshold", type=float, default=None, help="Override signal threshold for walk-forward")
    parser.add_argument("--grid-threshold", action="store_true", help="Grid-search signal threshold [0.50..0.65] for best Sharpe")
    parser.add_argument("--import-fii-dii-csv", type=str, default=None, metavar="PATH", help="Import a manually-downloaded FII/DII CSV from NSE into data/macro/fii_dii_history.csv")
    parser.add_argument("--run-all", action="store_true", help="Run full pipeline (collect -> features -> train -> backtest)")
    parser.add_argument("--dashboard", action="store_true", help="Launch the Streamlit RESEARCH dashboard (backtest evidence, validation, live status)")
    parser.add_argument("--cockpit", action="store_true", help="Launch the Streamlit CONTROL CENTER cockpit (live quotes, news, targets, one-click rebalance, treasury, risk)")
    parser.add_argument("--strategy", type=str, default="ml", choices=["ml", "momentum"], help="Signal strategy: ml (XGBoost) or momentum (SMA/ADX/Bollinger)")
    parser.add_argument("--pooled", action="store_true", help="Use pooled multi-stock ML model (train one model on all symbols)")
    parser.add_argument("--paper-trade", action="store_true", help="Run live paper trading loop (requires broker credentials)")
    parser.add_argument("--capital", type=float, default=500000, help="Initial capital for paper trading (INR)")
    parser.add_argument("--duration-days", type=int, default=56, help="Paper trading duration in days (min 56 = 8 weeks)")
    parser.add_argument("--symbols", type=str, default="RELIANCE,TCS,HDFCBANK,INFY,ICICIBANK", help="Comma-separated stock symbols")
    parser.add_argument("--start-date", type=str, default="2025-01-01", help="Backtest/Test start date (YYYY-MM-DD)")
    parser.add_argument("--end-date", type=str, default="2026-05-01", help="Backtest/Test end date (YYYY-MM-DD)")

    args = parser.parse_args()

    # Resolve symbols list
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]

    # The live-trade and treasury steps operate on a single account/ledger, so
    # let --live-universe drive them unless --trade-universe explicitly overrides
    # it. Without this, `--live-trade --live-universe midsmall` silently fell back
    # to the 'extended' book (different targets, capital, and data dir).
    trade_universe = args.trade_universe or args.live_universe

    if not (args.collect_data or args.process_features or args.train_models
            or args.backtest or args.walk_forward or args.benchmark or args.cross_sectional
            or args.evidence_pack or args.live_update or args.survivorship or args.capacity
            or args.factor_ic
            or args.live_trade or args.deposit or args.withdraw or args.profit_report
            or args.update_sentiment or args.paper_trade
            or args.import_fii_dii_csv or args.run_all or args.dashboard or args.cockpit):
        parser.print_help()
        return

    # STEP 0 (independent): standalone utility tasks.
    if args.import_fii_dii_csv:
        collector = IndianMarketDataCollector()
        n = collector.import_fii_dii_csv(args.import_fii_dii_csv)
        logger.info(f"Imported {n} FII/DII rows from {args.import_fii_dii_csv}.")

    # STEP 1: Data Collection
    if args.collect_data or args.run_all:
        logger.info("=" * 60)
        logger.info("STEP 1: DATA COLLECTION")
        logger.info("=" * 60)
        collector = IndianMarketDataCollector()

        # Calculate full history dates. Honour explicit --start-date/--end-date if
        # provided, otherwise default to the last 3 years of historical data.
        end_dt = pd.Timestamp(args.end_date).date() if args.end_date else datetime.now().date()
        if args.start_date:
            start_dt = pd.Timestamp(args.start_date).date()
        else:
            start_dt = end_dt - timedelta(days=365 * 3)  # Fallback: 3 years for ML training

        logger.info(f"Collecting market data for {symbols} from {start_dt} to {end_dt}")
        collector.fetch_all_stocks_data(start_dt, end_dt, symbols)

        logger.info("Collecting macroeconomic data...")
        collector.fetch_macro_data_india()

        logger.info("Fetching sector index closes...")
        collector.fetch_sector_indices(start_date=start_dt, end_date=end_dt)

        logger.info("Attempting FII/DII daily fetch (best-effort)...")
        collector.fetch_fii_dii_today()

    # STEP 2: Feature Engineering
    if args.process_features or args.run_all:
        logger.info("=" * 60)
        logger.info("STEP 2: FEATURE ENGINEERING")
        logger.info("=" * 60)
        engineer = FeatureEngineer()
        engineer.process_all_stocks(symbols)

    # STEP 3: Model Training (implicitly handled in backtest pipeline or single train)
    if args.train_models:
        logger.info("=" * 60)
        logger.info("STEP 3: TRAINING MACHINE LEARNING MODELS")
        logger.info("=" * 60)
        engineer = FeatureEngineer()
        macro_df = engineer.load_macro_data()
        for symbol in symbols:
            features_df = engineer.process_stock(symbol, macro_df)
            if features_df is not None:
                model_manager = train_models_for_symbol(features_df, symbol, horizons=[5, 10, 20])
                model_manager.save_models(symbol)
                logger.info(f"Models successfully trained and saved for {symbol}")

    # STEP 4: Run Backtest
    if args.backtest or args.run_all:
        run_ml_backtest(symbols, args.start_date, args.end_date)

    # STEP 5: Walk-forward backtest (the honest evaluation path)
    if args.walk_forward:
        if args.strategy == "momentum":
            run_momentum_backtest(symbols, args.start_date, args.end_date)
        else:
            run_walk_forward_backtest(
                symbols=symbols,
                start_date=args.start_date,
                end_date=args.end_date,
                rebalance_freq=args.rebalance_freq,
                horizon=args.horizon,
                train_window_days=args.train_window_days,
                tune_once=args.tune_once,
                signal_threshold=args.signal_threshold,
                grid_threshold=args.grid_threshold,
                pooled=args.pooled,
            )

    # STEP 5b: Benchmark report (walk-forward + DSR/PBO + benchmark comparison)
    if args.benchmark:
        run_benchmark(
            symbols=symbols,
            start_date=args.start_date,
            end_date=args.end_date,
            rebalance_freq=args.rebalance_freq,
            horizon=args.horizon,
            train_window_days=args.train_window_days,
            tune_once=args.tune_once,
            pooled=args.pooled,
        )

    # STEP 5c: Cross-sectional factor strategy + benchmark report
    if args.cross_sectional:
        run_cross_sectional_report(
            start_date=args.start_date,
            end_date=args.end_date,
            long_short=args.cs_long_short,
            target_vol=(args.cs_target_vol if args.cs_target_vol and args.cs_target_vol > 0 else None),
            top_quantile=args.cs_top_quantile,
            residual_momentum=args.cs_residual_momentum,
            sector_neutral=args.cs_sector_neutral,
            use_sentiment=args.cs_use_sentiment,
            sentiment_weight=args.cs_sentiment_weight,
            universe=args.cs_universe,
            cost_tier=args.cs_cost_tier,
            cs_ensemble=args.cs_ensemble,
        )

    # STEP 5e: Reproducible evidence pack
    if args.evidence_pack:
        run_evidence_pack(start_date=args.start_date, end_date=args.end_date,
                          universe=args.evidence_universe,
                          cs_ensemble=(args.cs_ensemble or args.evidence_universe == "midsmall"),
                          target_vol=args.evidence_target_vol)

    # STEP 5f: Forward out-of-sample live update
    if args.live_update:
        run_live_update(no_refresh=args.live_no_refresh,
                        capture_sentiment=args.live_capture_sentiment,
                        universe_label=args.live_universe,
                        sentiment_backend=args.sentiment_backend,
                        max_holdings=args.max_holdings)

    # STEP 5g: Survivorship-bias sensitivity (midcap)
    if args.survivorship:
        run_survivorship_analysis(start_date=args.start_date, end_date=args.end_date)

    if args.capacity:
        run_capacity_analysis(start_date=args.start_date, end_date=args.end_date,
                              universe=args.capacity_universe)

    if args.factor_ic:
        run_factor_ic_analysis(start_date=args.start_date, end_date=args.end_date,
                               universe=args.factor_ic_universe)

    # STEP 5h: Treasury (deposit / withdraw / profit report)
    if args.deposit or args.withdraw or args.profit_report:
        run_treasury(universe_label=trade_universe, broker=args.broker,
                     deposit=args.deposit, withdraw=args.withdraw,
                     report_flag=args.profit_report)

    # STEP 5i: Live trade cycle (paper default; real broker gated)
    if args.live_trade:
        run_live_trade(universe_label=trade_universe, broker=args.broker,
                       execute=args.execute, allow_live=args.i_understand_live,
                       max_holdings=args.max_holdings)

    # STEP 5d: Point-in-time news sentiment capture
    if args.update_sentiment:
        run_update_sentiment(symbols if symbols else None, backend=args.sentiment_backend)
    # STEP 6: Paper trading loop
    if args.paper_trade:
        run_paper_trading(symbols, args.strategy, args.capital, args.duration_days)
    # Launch Streamlit UIs
    if args.dashboard:
        logger.info("Launching Streamlit research dashboard (dashboard_app.py)...")
        try:
            subprocess.run(["streamlit", "run", "dashboard_app.py"], check=True)
        except KeyboardInterrupt:
            logger.info("Dashboard stopped.")
        except Exception as e:
            logger.error(f"Failed to launch Streamlit dashboard: {e}")
    if args.cockpit:
        logger.info("Launching Streamlit control center cockpit (control_center.py)...")
        try:
            subprocess.run(["streamlit", "run", "control_center.py"], check=True)
        except KeyboardInterrupt:
            logger.info("Cockpit stopped.")
        except Exception as e:
            logger.error(f"Failed to launch Streamlit cockpit: {e}")

if __name__ == "__main__":
    main()


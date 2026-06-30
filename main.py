"""
Main CLI entry point.
"""

import argparse
import logging
import os
import subprocess
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

# Load credentials from a local .env if present (DHAN_*, ZERODHA_* etc.).
# Never commit .env; see .env.example.
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

# Import from src package
from src.backtesting import BacktestEngine
from src.benchmark import (
    BenchmarkReport,
    buy_and_hold_equity,
    cscv_pbo,
    deflated_sharpe_ratio,
    equal_weight_equity,
    equity_to_returns,
    per_period_sharpe,
    performance_stats,
)
from src.broker_adapter import BrokerCredentials, PaperBrokerAdapter, Position
from src.cross_sectional import (
    SECTOR_MAP,
    CrossSectionalConfig,
    build_close_panel,
    build_target_weights,
    run_cross_sectional,
)
from src.data_collection import IndianMarketDataCollector
from src.execution_costs import (
    TIER_LARGE_CAP,
    TIER_MID_CAP,
    TIER_SMALL_CAP,
    Segment,
    model_for_tier,
)
from src.execution_engine import ExecutionConfig, LiveExecutionEngine
from src.feature_engineering import FeatureEngineer
from src.live_tracker import (
    append_signals_log,
    compute_live_record,
    get_inception,
    refresh_index,
    refresh_prices,
)
from src.ml_models import TradingModelManager, train_models_for_symbol
from src.news_sentiment import sentiment_scores_asof, update_sentiment_store
from src.tearsheet import annual_returns_table, build_tearsheet, subperiod_table
from src.treasury import CapitalLedger, profit_report, withdrawal_instructions
from src.walk_forward import WalkForwardBacktest, WalkForwardConfig

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("quant_trading.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("main")


def _compute_adv(price_dict):
    """Average daily traded value (INR) per symbol for the impact model.

    Uses the median of Close * Volume over the available window - a robust,
    slowly-varying liquidity proxy that the square-root impact term divides
    order size against to estimate slippage.
    """
    adv = {}
    for sym, df in price_dict.items():
        if df is None or df.empty or "Volume" not in df.columns:
            continue
        turnover = (df["Close"] * df["Volume"]).replace(0, np.nan).dropna()
        if not turnover.empty:
            adv[sym] = float(turnover.median())
    return adv


def _build_engine(price_dict, initial_capital=1_000_000, sizer=None):
    """BacktestEngine wired with a realistic large-cap market-impact cost
    model (half-spread + square-root impact) and per-symbol ADV.

    The default engine uses a flat 1 bp slippage, which materially flatters
    results. The Nifty constituents traded here are all large caps, so the
    large-cap tier (3 bp spread, 20 bp impact at full ADV participation) is
    the right default; pass real per-symbol spreads later if needed.
    """
    cost_model = model_for_tier(
        TIER_LARGE_CAP, brokerage_rate=0.0003, segment=Segment.DELIVERY
    )
    kwargs = dict(
        initial_capital=initial_capital,
        cost_model=cost_model,
        adv_data=_compute_adv(price_dict),
    )
    if sizer is not None:
        kwargs["sizer"] = sizer
    return BacktestEngine(**kwargs)

def run_ml_backtest(symbols, start_date, end_date):
    """
    Train ML models on historical data and run backtest on the specified test period.
    """
    logger.info("=" * 60)
    logger.info("STEP 4: RUNNING MACHINE LEARNING BACKTEST PIPELINE")
    logger.info("=" * 60)

    engineer = FeatureEngineer()
    model_manager = TradingModelManager()
    backtester = BacktestEngine(initial_capital=1000000)

    symbol_data = {}
    predictions = {}

    for symbol in symbols:
        # 1. Load OHLCV data for backtester
        df_ohlcv = engineer.load_stock_data(symbol)
        if df_ohlcv is None:
            logger.warning(f"No OHLCV data found for {symbol}, skipping.")
            continue

        # Filter for backtest period
        df_ohlcv_backtest = df_ohlcv.loc[start_date:end_date]
        if df_ohlcv_backtest.empty:
            logger.warning(f"No price data in backtest range {start_date} to {end_date} for {symbol}")
            continue

        symbol_data[symbol] = df_ohlcv_backtest

        # 2. Load engineered features
        feature_file = os.path.join(engineer.features_data_dir, f"{symbol}_features.csv")
        if not os.path.exists(feature_file):
            logger.warning(f"No feature file found for {symbol} at {feature_file}. Run feature engineering first.")
            continue

        features_df = pd.read_csv(feature_file, index_col=0, parse_dates=True)
        if features_df.empty:
            logger.warning(f"Feature dataset is empty for {symbol}")
            continue

        # Split features into train and test
        # Train uses data prior to start_date
        train_features = features_df.loc[:pd.to_datetime(start_date) - timedelta(days=1)]
        test_features = features_df.loc[start_date:end_date]

        if train_features.empty or len(train_features) < 100:
            logger.warning(f"Insufficient training data for {symbol} before {start_date} (len: {len(train_features)}). Training on full dataset as fallback.")
            train_features = features_df.loc[:end_date]

        if test_features.empty:
            logger.warning(f"No feature data in backtest range {start_date} to {end_date} for {symbol}")
            continue

        # 3. Train models
        horizon = 20
        X_train, y_train = model_manager.prepare_features_targets(train_features, target_type='return', horizon=horizon)

        if X_train is not None and y_train is not None:
            # Train XGBoost return model with embargo gap matching the horizon
            model = model_manager.train_return_model(
                X_train, y_train,
                model_type='xgboost', symbol=symbol, horizon=horizon,
            )
            if model is None:
                logger.warning(f"Model training skipped/failed for {symbol}; no signals generated.")
                continue

            # Predict on test set
            feature_cols = X_train.columns
            X_test = test_features[feature_cols].dropna()

            if not X_test.empty:
                preds = model.predict(X_test)

                pred_df = pd.DataFrame(index=X_test.index)
                pred_df['prediction'] = preds
                pred_df['symbol'] = symbol

                # Generate signal DataFrame with signal column (1 for Buy, -1 for Sell)
                signals_df = backtester.generate_signals(pred_df, threshold=0.002, price_df=symbol_data[symbol])
                predictions[symbol] = signals_df

    if not predictions:
        logger.error("No predictions generated for any symbol. Backtest aborted.")
        return None

    # 4. Run Backtest
    logger.info("Simulating portfolio backtest...")
    backtester = _build_engine(symbol_data, initial_capital=1000000)
    metrics = backtester.run_backtest(symbol_data, predictions)

    # Save backtest results to disk for Streamlit dashboard
    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'results')
    os.makedirs(results_dir, exist_ok=True)

    # Convert equity curve to df and save
    equity_df = metrics['equity_curve']
    equity_df.to_csv(os.path.join(results_dir, "equity_curve.csv"))

    # Save trades
    trades_df = pd.DataFrame(backtester.trades)
    if not trades_df.empty:
        trades_df.to_csv(os.path.join(results_dir, "trades.csv"), index=False)
    else:
        # Save empty trades csv with correct headers
        pd.DataFrame(columns=['date', 'symbol', 'quantity', 'price', 'execution_price', 'trade_value', 'total_cost', 'trade_type']).to_csv(os.path.join(results_dir, "trades.csv"), index=False)

    # Save metrics (excluding equity_curve DataFrame)
    metrics_summary = {
        k: float(v) if isinstance(v, (int, float, np.integer, np.floating)) else str(v)
        for k, v in metrics.items()
        if k != 'equity_curve'
    }

    import json
    with open(os.path.join(results_dir, "metrics.json"), "w") as f:
        json.dump(metrics_summary, f, indent=4)

    logger.info("=" * 60)
    logger.info("BACKTEST PERFORMANCE SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Initial Capital:          INR {metrics['initial_capital']:,.2f}")
    logger.info(f"Final Portfolio Value:    INR {metrics['final_portfolio_value']:,.2f}")
    logger.info(f"Total Return:             {metrics['total_return']:.2%}")
    logger.info(f"Annualized Return:        {metrics['annualized_return']:.2%}")
    logger.info(f"Annualized Volatility:    {metrics['volatility']:.2%}")
    logger.info(f"Sharpe Ratio:             {metrics['sharpe_ratio']:.2f}")
    logger.info(f"Max Drawdown:             {metrics['max_drawdown']:.2%}")
    logger.info(f"Win Rate:                 {metrics['win_rate']:.2%}")
    logger.info(f"Profit Factor:            {metrics['profit_factor']:.2f}")
    logger.info(f"Total Trades:             {metrics['total_trades']}")
    logger.info(f"Total Transaction Fees:   INR {metrics['total_fees']:,.2f}")
    logger.info(f"Results saved to:         {results_dir}")
    logger.info("=" * 60)

    return metrics

def run_walk_forward_backtest(symbols, start_date, end_date,
                              rebalance_freq="QS", horizon=20,
                              train_window_days=None,
                              tune_once=False,
                              signal_threshold=None,
                              grid_threshold=False,
                              pooled=False):
    """
    Walk-forward backtest: roll training+prediction quarterly (or other freq)
    across [start_date, end_date], stitch OOS predictions, and run them
    through the BacktestEngine.

    This is the honest evaluation: every prediction is genuinely out-of-time
    (the model that produced it never saw any data >= the prediction date,
    minus the embargo).
    """
    logger.info("=" * 60)
    logger.info("STEP: WALK-FORWARD BACKTEST")
    logger.info("=" * 60)

    engineer = FeatureEngineer()

    features_dict = {}
    price_dict = {}
    for symbol in symbols:
        feature_file = os.path.join(engineer.features_data_dir, f"{symbol}_features.csv")
        if not os.path.exists(feature_file):
            logger.warning(f"No features for {symbol} at {feature_file}; run --process-features first.")
            continue
        df = pd.read_csv(feature_file, index_col=0, parse_dates=True)
        if df.empty:
            continue
        features_dict[symbol] = df

        df_ohlcv = engineer.load_stock_data(symbol)
        if df_ohlcv is None:
            logger.warning(f"No OHLCV for {symbol}; cannot backtest.")
            continue
        price_dict[symbol] = df_ohlcv.loc[start_date:end_date]

    if not features_dict:
        logger.error("No symbol features available - walk-forward aborted.")
        return None

    wf_config = WalkForwardConfig(
        start_date=pd.Timestamp(start_date),
        end_date=pd.Timestamp(end_date),
        rebalance_freq=rebalance_freq,
        horizon=horizon,
        embargo=horizon,
        train_window_days=train_window_days,
        model_type="xgboost",
        tune_hyperparams_once=tune_once,
    )
    wf = WalkForwardBacktest(features_dict, wf_config)
    if pooled:
        logger.info("Using pooled multi-stock model (one model trained on all symbols)")
        result = wf.run_pooled()
    else:
        result = wf.run()

    if not result.predictions:
        logger.error("Walk-forward produced no predictions.")
        return None

    # Decide signal threshold based on prediction style.
    try:
        from src import config as cfg
        use_classification = getattr(cfg, "USE_PRECISION_CLASSIFIER", False)
        default_thresh = (
            getattr(cfg, "CLASSIFIER_SIGNAL_THRESHOLD", 0.60)
            if use_classification else 0.002
        )
    except Exception:
        use_classification = False
        default_thresh = 0.002
    if grid_threshold and use_classification:
        best_sharpe = -999
        best_thresh = default_thresh
        for thresh in [0.50, 0.52, 0.55, 0.58, 0.60, 0.62, 0.65]:
            backtester = _build_engine(price_dict, initial_capital=1_000_000)
            signals_dict = {
                sym: backtester.generate_signals(pred_df, threshold=thresh, price_df=price_dict.get(sym))
                for sym, pred_df in result.predictions.items()
            }
            m = backtester.run_backtest(price_dict, signals_dict)
            sharpe = m.get("sharpe_ratio", -999)
            logger.info(f"  thresh={thresh:.2f} -> return={m['total_return']:.2%} sharpe={sharpe:.2f}")
            if sharpe > best_sharpe:
                best_sharpe = sharpe
                best_thresh = thresh
        thresh = best_thresh
        logger.info(f"Best threshold: {thresh:.2f} (sharpe={best_sharpe:.2f})")
    else:
        thresh = signal_threshold if signal_threshold is not None else default_thresh

    backtester = _build_engine(price_dict, initial_capital=1_000_000)
    signals_dict = {
        sym: backtester.generate_signals(pred_df, threshold=thresh, price_df=price_dict.get(sym))
        for sym, pred_df in result.predictions.items()
    }
    metrics = backtester.run_backtest(price_dict, signals_dict)

    # Persist results.
    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "results")
    os.makedirs(results_dir, exist_ok=True)

    equity_df = metrics["equity_curve"]
    equity_df.to_csv(os.path.join(results_dir, "wf_equity_curve.csv"))

    trades_df = pd.DataFrame(backtester.trades)
    if not trades_df.empty:
        trades_df.to_csv(os.path.join(results_dir, "wf_trades.csv"), index=False)

    import json
    metrics_summary = {
        k: float(v) if isinstance(v, (int, float, np.integer, np.floating)) else str(v)
        for k, v in metrics.items() if k != "equity_curve"
    }
    metrics_summary["walk_forward_summary"] = result.summary()
    metrics_summary["signal_threshold"] = thresh
    metrics_summary["classification_mode"] = use_classification
    with open(os.path.join(results_dir, "wf_metrics.json"), "w") as f:
        json.dump(metrics_summary, f, indent=4)

    fold_df = pd.DataFrame(result.fold_metrics)
    if not fold_df.empty:
        fold_df.to_csv(os.path.join(results_dir, "wf_folds.csv"), index=False)

    logger.info("=" * 60)
    logger.info("WALK-FORWARD BACKTEST SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Folds completed:          {result.summary()['folds']}")
    logger.info(f"Signal threshold:         {thresh}  (classification={use_classification})")
    logger.info(f"Initial Capital:          INR {metrics['initial_capital']:,.2f}")
    logger.info(f"Final Portfolio Value:    INR {metrics['final_portfolio_value']:,.2f}")
    logger.info(f"Total Return:             {metrics['total_return']:.2%}")
    logger.info(f"Annualized Return:        {metrics['annualized_return']:.2%}")
    logger.info(f"Risk-Free Rate:           {metrics['risk_free_rate']:.2%}")
    logger.info(f"Excess Return:            {metrics['excess_return']:.2%}")
    logger.info(f"Sharpe Ratio:             {metrics['sharpe_ratio']:.2f}")
    logger.info(f"Sortino Ratio:            {metrics['sortino_ratio']:.2f}")
    logger.info(f"Max Drawdown:             {metrics['max_drawdown']:.2%}")
    logger.info(f"Win Rate:                 {metrics['win_rate']:.2%}")
    logger.info(f"Profit Factor:            {metrics['profit_factor']:.2f}")
    logger.info(f"Total Trades:             {metrics['total_trades']}")
    logger.info(f"Results saved to:         {results_dir}")
    logger.info("=" * 60)
    return metrics


def _load_nifty50(start_date, end_date):
    """NIFTY 50 index closes from the cached sector-indices file (or None)."""
    path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "data", "macro", "sector_indices.csv",
    )
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_csv(path, index_col=0, parse_dates=True)
    except Exception:
        return None
    if "NIFTY_50" not in df.columns:
        return None
    series = df["NIFTY_50"].loc[start_date:end_date].dropna()
    return series if not series.empty else None


def _json_safe(obj):
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return str(obj)


def run_benchmark(symbols, start_date, end_date, rebalance_freq="QS",
                  horizon=20, train_window_days=None, tune_once=False,
                  pooled=False):
    """Walk-forward the strategy across a threshold grid, then report it against
    passive and rule-based benchmarks with Deflated Sharpe and PBO diagnostics.
    """
    logger.info("=" * 60)
    logger.info("STEP: BENCHMARK + OVERFITTING REPORT")
    logger.info("=" * 60)

    engineer = FeatureEngineer()
    features_dict, price_dict = {}, {}
    for symbol in symbols:
        feature_file = os.path.join(engineer.features_data_dir, f"{symbol}_features.csv")
        if not os.path.exists(feature_file):
            logger.warning(f"No features for {symbol}; run --process-features first.")
            continue
        fdf = pd.read_csv(feature_file, index_col=0, parse_dates=True)
        if fdf.empty:
            continue
        features_dict[symbol] = fdf
        ohlcv = engineer.load_stock_data(symbol)
        if ohlcv is None:
            continue
        price_dict[symbol] = ohlcv.loc[start_date:end_date]

    if not features_dict or not price_dict:
        logger.error("No features/prices available - benchmark aborted.")
        return None

    wf_config = WalkForwardConfig(
        start_date=pd.Timestamp(start_date),
        end_date=pd.Timestamp(end_date),
        rebalance_freq=rebalance_freq,
        horizon=horizon,
        embargo=horizon,
        train_window_days=train_window_days,
        model_type="xgboost",
        tune_hyperparams_once=tune_once,
    )
    wf = WalkForwardBacktest(features_dict, wf_config)
    result = wf.run_pooled() if pooled else wf.run()
    if not result.predictions:
        logger.error("Walk-forward produced no predictions.")
        return None

    try:
        from src import config as cfg
        use_classification = getattr(cfg, "USE_PRECISION_CLASSIFIER", False)
        rf_annual = float(getattr(cfg, "RISK_FREE_RATE", 0.065))
    except Exception:
        use_classification, rf_annual = False, 0.065

    grid = ([0.50, 0.52, 0.55, 0.58, 0.60, 0.62, 0.65]
            if use_classification else [0.0, 0.001, 0.002, 0.005, 0.01])
    rf_pp = rf_annual / 252.0

    # One walk-forward, many thresholds: each is a candidate configuration.
    config_returns, config_equity, sr_trials = {}, {}, []
    for thresh in grid:
        eng = _build_engine(price_dict, initial_capital=1_000_000)
        signals = {
            sym: eng.generate_signals(pred, threshold=thresh, price_df=price_dict.get(sym))
            for sym, pred in result.predictions.items()
        }
        m = eng.run_backtest(price_dict, signals)
        eq = m["equity_curve"]["portfolio_value"]
        rets = equity_to_returns(eq)
        if rets.empty:
            continue
        key = f"thr_{thresh}"
        config_returns[key] = rets
        config_equity[thresh] = eq
        sr_trials.append(per_period_sharpe(rets.values, rf_pp))
        logger.info(f"  thr={thresh}: per-period Sharpe={sr_trials[-1]:.4f}")

    if not config_returns:
        logger.error("No configuration produced returns - benchmark aborted.")
        return None

    best_thresh = max(
        config_equity,
        key=lambda t: per_period_sharpe(equity_to_returns(config_equity[t]).values, rf_pp),
    )
    strat_equity = config_equity[best_thresh]
    strat_returns = equity_to_returns(strat_equity)
    returns_matrix = pd.DataFrame(config_returns).dropna(how="any")

    # Assemble the comparison.
    report = BenchmarkReport(rf_annual=rf_annual)
    report.add_curve(f"Strategy (thr={best_thresh})", strat_equity)

    nifty = _load_nifty50(start_date, end_date)
    if nifty is not None:
        report.add_curve("Buy&Hold NIFTY 50", buy_and_hold_equity(nifty, 1_000_000))
    else:
        logger.warning("NIFTY_50 series unavailable; skipping passive index benchmark.")

    ew_prices = {s: d["Close"] for s, d in price_dict.items()
                 if d is not None and not d.empty and "Close" in d.columns}
    if ew_prices:
        report.add_curve("Equal-weight B&H (universe)",
                         equal_weight_equity(ew_prices, 1_000_000))

    try:
        from src.momentum_signals import combined_momentum
        mom_signals = {}
        for sym, d in price_dict.items():
            if d is None or d.empty:
                continue
            mom_signals[sym] = combined_momentum(d).loc[start_date:end_date]
        if mom_signals:
            mom_eng = _build_engine(price_dict, initial_capital=1_000_000)
            mm = mom_eng.run_backtest(price_dict, mom_signals)
            report.add_curve("Momentum baseline", mm["equity_curve"]["portfolio_value"])
    except Exception as e:
        logger.warning(f"Momentum baseline skipped: {e}")

    report.dsr = deflated_sharpe_ratio(strat_returns, sr_trials=sr_trials, rf_annual=rf_annual)
    report.pbo = cscv_pbo(returns_matrix, n_splits=10)

    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "results")
    os.makedirs(results_dir, exist_ok=True)
    md = report.to_markdown("Quant Strategy Benchmark Report")
    with open(os.path.join(results_dir, "benchmark_report.md"), "w", encoding="utf-8") as f:
        f.write(md)
    import json
    with open(os.path.join(results_dir, "benchmark_report.json"), "w") as f:
        json.dump(report.to_dict(), f, indent=2, default=_json_safe)

    logger.info("\n" + report.table().to_string(float_format=lambda v: f"{v:.4f}"))
    logger.info(
        f"\nDeflated Sharpe: {report.dsr.get('deflated_sharpe', 0):.1%}  "
        f"PSR: {report.dsr.get('psr', 0):.1%}  "
        f"PBO: {report.pbo.get('pbo', float('nan')):.1%}  "
        f"(best threshold={best_thresh})"
    )
    logger.info(f"Report written to {os.path.join(results_dir, 'benchmark_report.md')}")
    return report


def _load_nifty50_long(start_date, end_date):
    """NIFTY 50 closes, preferring the long history file, else sector indices."""
    long_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "data", "macro", "nifty50_index.csv",
    )
    if os.path.exists(long_path):
        try:
            df = pd.read_csv(long_path, index_col=0, parse_dates=True)
            if "Close" in df.columns:
                s = df["Close"].loc[start_date:end_date].dropna()
                if not s.empty:
                    return s
        except Exception:
            pass
    return _load_nifty50(start_date, end_date)


# Live/paper concentrated variant: cap the live book to the top-N names by
# score so a small account can hold the basket in whole shares. None = the full
# validated strategy. This affects ONLY the live tracker / paper trading - the
# evidence pack always runs the full strategy.
LIVE_MAX_HOLDINGS = {"midsmall": 8}


def _live_max_holdings(universe_label, override=None):
    """Resolve the live top-N cap: an explicit override wins, else the
    configured per-universe default, else None (the full strategy)."""
    if override is not None:
        return int(override)
    return LIVE_MAX_HOLDINGS.get(universe_label)


def _strategy_profile(universe_label, max_holdings=None):
    """Canonical (universe -> symbols, cost model, config, tier) for the live
    tracker and evidence pack. Large caps use sector-neutral scoring; mid/small
    caps skip it (no sector map) and use the mid-cap cost tier.

    max_holdings (top-N cap) is applied only when passed - by the live/paper
    paths for a low-capital concentrated book. The evidence pack calls this
    without it, so the headline evidence always reflects the full strategy.
    """
    from src import config as cfg_mod
    if universe_label == "midsmall":
        syms = getattr(cfg_mod, "STOCK_UNIVERSE_MIDSMALL", [])
        tier, cost_tier, sector_neutral = TIER_MID_CAP, "mid", False
    else:
        syms = getattr(cfg_mod, "STOCK_UNIVERSE_EXTENDED", cfg_mod.STOCK_UNIVERSE)
        tier, cost_tier, sector_neutral = TIER_LARGE_CAP, "large", True
    mh = int(max_holdings) if max_holdings else None
    cfg = CrossSectionalConfig(
        w_momentum=1.0, w_lowvol=1.0, w_reversal=0.0, top_quantile=0.20,
        long_short=False, target_vol=0.12, use_residual_momentum=True,
        sector_neutral=sector_neutral, max_holdings=mh,
        max_weight=(max(0.10, 1.0 / mh + 1e-9) if mh else 0.10),
    )
    cost_model = model_for_tier(tier, brokerage_rate=0.0003, segment=Segment.DELIVERY)
    return syms, cost_model, cfg, cost_tier


def run_evidence_pack(start_date, end_date, universe="extended", cs_ensemble=False):
    """Reproducible evidence pack: runs the canonical strategy for a universe,
    then assembles a tearsheet, calendar-year + sub-period stability tables, a
    survivorship-haircut bound, and a consolidated EVIDENCE file with the exact
    reproduction command and honest, universe-specific caveats.
    """
    logger.info("=" * 60)
    logger.info(f"STEP: REPRODUCIBLE EVIDENCE PACK ({universe})")
    logger.info("=" * 60)

    _, _, prof_cfg, cost_tier = _strategy_profile(universe)
    is_mid = (universe == "midsmall")
    label = "midsmall" if is_mid else "extended"
    suffix = f"_{label}"
    univ_name = "Mid/Small-cap" if is_mid else "Large/Mid-cap (extended)"
    repro_cmd = (f"python main.py --evidence-pack --evidence-universe {universe} "
                 f"--start-date {start_date} --end-date {end_date}")

    report = run_cross_sectional_report(
        start_date=start_date, end_date=end_date,
        long_short=False, target_vol=0.12, top_quantile=0.20,
        residual_momentum=True, sector_neutral=prof_cfg.sector_neutral,
        universe=universe, cost_tier=cost_tier, cs_ensemble=cs_ensemble,
    )
    if report is None or not report.curves:
        logger.error("Evidence pack aborted - strategy produced no curves.")
        return None

    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "results")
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
        f"12% vol target, monthly rebalance; {cost_tier}-cap cost tier. "
        f"Benchmarks gross of costs; strategy net.",
        "",
        report.to_markdown("Headline performance & overfitting diagnostics").split("\n", 1)[1],
    ]
    if cs_ensemble:
        lines += [
            "## Why the ensemble is the headline",
            "",
            "The headline strategy is the **top-quantile ensemble** - an equal blend "
            "of the 10/15/20/25/30% cut-offs - not a single hand-picked quantile. On "
            "this universe the *single-config* quantile choice carries a **Probability "
            "of Backtest Overfitting of ~82%**: the cut-off that looks best in-sample "
            "very likely disappoints out-of-sample. The ensemble removes that selection "
            "entirely - it captures ~97% of the best single config's Sharpe (1.21 vs "
            "1.25) at slightly lower turnover, with no fragile hyperparameter to pick. "
            "The single-config curve is retained below for comparison; see the "
            "sub-period stability table for the robustness payoff.",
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
    import json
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


def run_live_update(no_refresh=False, capture_sentiment=False, universe_label="extended",
                    sentiment_backend="lexicon", max_holdings=None):
    """Advance the forward out-of-sample track record by one step.

    Refreshes prices, generates today's point-in-time target weights, appends
    them to the immutable signal log (provenance), recomputes the live equity
    curve since inception, and writes a track-record report.
    """
    logger.info("=" * 60)
    logger.info(f"STEP: FORWARD OUT-OF-SAMPLE LIVE UPDATE ({universe_label})")
    logger.info("=" * 60)

    from src import config as cfg_mod
    mh = _live_max_holdings(universe_label, max_holdings)
    universe, cost_model, cfg, cost_tier = _strategy_profile(universe_label, max_holdings=mh)
    rf_annual = float(getattr(cfg_mod, "RISK_FREE_RATE", 0.065))
    base = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base, "data")
    live_dir = os.path.join(data_dir, "live", universe_label)

    engineer = FeatureEngineer()
    if no_refresh:
        price_dict = {s: engineer.load_stock_data(s) for s in universe}
        price_dict = {s: d for s, d in price_dict.items() if d is not None and not d.empty}
        market_close = None
        mpath = os.path.join(data_dir, "macro", "nifty50_index.csv")
        if os.path.exists(mpath):
            market_close = pd.read_csv(mpath, index_col=0, parse_dates=True)["Close"]
    else:
        logger.info(f"Refreshing prices for {len(universe)} symbols (incremental)...")
        price_dict = refresh_prices(universe, data_dir)
        market_close = refresh_index(data_dir)
    if len(price_dict) < 20:
        logger.error("Need >= 20 symbols. Run --collect-data first.")
        return None

    if capture_sentiment:
        run_update_sentiment(universe, backend=sentiment_backend)

    close = build_close_panel(price_dict)
    asof = pd.Timestamp(close.index.max())
    inception = get_inception(live_dir, asof)
    logger.info(f"As of {asof.date()}; tracking since inception {inception.date()}.")

    res = None
    try:
        res, latest_weights, latest_date = compute_live_record(
            price_dict, inception, asof, cfg, market_close=market_close,
            rf_annual=rf_annual, cost_model=cost_model)
    except ValueError as e:
        # First run / not enough live history yet: still emit today's target.
        logger.info(f"Live curve pending ({e}). Generating today's target only.")
        market_rets = (market_close.reindex(close.index).ffill().pct_change()
                       if market_close is not None else close.pct_change().mean(axis=1))
        tw = build_target_weights(close, [asof], cfg, market_rets=market_rets,
                                  sector_map=(SECTOR_MAP if cfg.sector_neutral else None))
        latest_weights = (tw.loc[asof][tw.loc[asof].abs() > 1e-9]
                          if not tw.empty else pd.Series(dtype=float))
        latest_date = asof

    run_ts = pd.Timestamp.now()
    append_signals_log(live_dir, run_ts, latest_date, latest_weights)

    os.makedirs(live_dir, exist_ok=True)
    sig_path = os.path.join(live_dir, "signals_log.csv")
    lines = [
        f"# Forward Out-of-Sample Track Record - {universe_label}",
        "",
        f"- Inception: **{inception.date()}**  |  As of: **{asof.date()}**  |  "
        f"Updated: {run_ts.isoformat(timespec='seconds')}",
        f"- Strategy: residual-momentum + low-vol"
        f"{', sector-neutral' if cfg.sector_neutral else ''}, long-only, "
        f"{('top-%d (concentrated)' % cfg.max_holdings) if cfg.max_holdings else 'top 20%'}, "
        f"12% vol target; monthly rebalance; {cost_tier}-cap costs; net of costs.",
        f"- Provenance: every target below is appended to `{sig_path}` at "
        "generation time and never rewritten - this is the out-of-sample proof.",
        "",
    ]

    if res is not None and len(res.equity.dropna()) > 2:
        eq = res.equity
        strat = performance_stats(equity_to_returns(eq), rf_annual)
        eq.to_csv(os.path.join(live_dir, "equity.csv"))
        nifty_line = ""
        if market_close is not None:
            nb = buy_and_hold_equity(market_close.loc[inception:asof], 1_000_000)
            if len(nb.dropna()) > 2:
                ns = performance_stats(equity_to_returns(nb), rf_annual)
                nifty_line = (f"| NIFTY 50 (B&H) | {nb.iloc[-1]/nb.iloc[0]-1:+.2%} | "
                              f"{ns['sharpe']:.2f} | {ns['max_drawdown']:.2%} |\n")
        days_live = len(eq.dropna())
        lines += [
            f"- **Days live: {days_live}**  (track record is still young; "
            f"significance grows with time)",
            "",
            "| Series | Return since inception | Sharpe | Max DD |",
            "| --- | --- | --- | --- |",
            f"| Strategy (live) | {eq.iloc[-1]/eq.iloc[0]-1:+.2%} | "
            f"{strat['sharpe']:.2f} | {strat['max_drawdown']:.2%} |",
            nifty_line.rstrip("\n") if nifty_line else "",
            "",
        ]
        logger.info(f"Live record: {days_live} days, "
                    f"return {eq.iloc[-1]/eq.iloc[0]-1:+.2%}, Sharpe {strat['sharpe']:.2f}")
    else:
        lines += [
            "- **Curve pending** - tracking has just started; the live equity "
            "curve populates as trading days accrue after inception.",
            "",
        ]

    lines += ["## Current target portfolio", "",
              "| Symbol | Weight |", "| --- | --- |"]
    for sym, w in latest_weights.sort_values(ascending=False).items():
        lines.append(f"| {sym} | {w:.4f} |")
    lines.append("")

    with open(os.path.join(live_dir, "LIVE_TRACK_RECORD.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    logger.info(f"Logged {len(latest_weights)} target holdings to {os.path.join(live_dir, 'signals_log.csv')}")
    logger.info(f"Track record written to {os.path.join(live_dir, 'LIVE_TRACK_RECORD.md')}")
    logger.info("Run this daily/monthly (e.g. via cron/Task Scheduler) to grow the record.")
    return latest_weights


def run_factor_ic_analysis(start_date, end_date, universe="midsmall"):
    """Factor information-coefficient analysis: how well each factor's score
    predicts forward returns (leakage-free Spearman IC). Writes FACTOR_IC_<label>.md.
    """
    logger.info("=" * 60)
    logger.info(f"STEP: FACTOR IC ANALYSIS ({universe})")
    logger.info("=" * 60)
    from dataclasses import replace

    from src.cross_sectional import composite_score, rebalance_dates
    from src.factor_ic import ic_decay, information_coefficient, quantile_spread

    syms, cost_model, cfg, cost_tier = _strategy_profile(universe)
    base = os.path.dirname(os.path.abspath(__file__))

    engineer = FeatureEngineer()
    price_dict = {}
    for s in syms:
        df = engineer.load_stock_data(s)
        if df is not None and not df.empty:
            price_dict[s] = df
    if len(price_dict) < 20:
        logger.error("Need >= 20 symbols for factor IC analysis. Run --collect-data first.")
        return None

    close = build_close_panel(price_dict)
    rebals = [pd.Timestamp(d) for d in rebalance_dates(close.loc[start_date:end_date].index, "ME")]

    market_rets = None
    if cfg.use_residual_momentum:
        mc = None
        mpath = os.path.join(base, "data", "macro", "nifty50_index.csv")
        if os.path.exists(mpath):
            try:
                mc = pd.read_csv(mpath, index_col=0, parse_dates=True)["Close"].dropna()
            except Exception:
                mc = None
        market_rets = (mc.reindex(close.index).ffill().pct_change() if mc is not None
                       else close.pct_change().mean(axis=1))
    sec_map = None
    if cfg.sector_neutral:
        import json
        sec_map = dict(SECTOR_MAP)
        mid_path = os.path.join(base, "data", "universe", "sector_map_midsmall.json")
        if os.path.exists(mid_path):
            try:
                sec_map.update(json.load(open(mid_path)))
            except Exception:
                pass

    factors = {
        "momentum": replace(cfg, w_momentum=1.0, w_lowvol=0.0, w_reversal=0.0),
        "low_vol": replace(cfg, w_momentum=0.0, w_lowvol=1.0, w_reversal=0.0),
        "composite": replace(cfg, w_momentum=1.0, w_lowvol=1.0, w_reversal=0.0),
    }

    def make_score_fn(fcfg):
        return lambda asof: composite_score(close, asof, fcfg,
                                            market_rets=market_rets, sector_map=sec_map)

    def _f(x):
        return f"{x:+.3f}" if x == x else "-"

    rows = []
    for name, fcfg in factors.items():
        sfn = make_score_fn(fcfg)
        ic = information_coefficient(close, rebals, sfn, horizon_days=21)
        qs = quantile_spread(close, rebals, sfn, horizon_days=21, top_q=cfg.top_quantile)
        dec = ic_decay(close, rebals, sfn, horizons=(21, 63, 126, 252))
        rows.append((name, ic, qs, dec))
        logger.info(f"  {name:>10}: IC {ic['ic_mean']:+.3f}  IR {ic['ic_ir']:+.2f}  "
                    f"t {ic['t_stat']:+.2f}  hit {ic['hit_rate'] * 100:.0f}%  n {ic['n']}  "
                    f"Qspread/mo {qs['mean_spread'] * 100:+.2f}%")

    results_dir = os.path.join(base, "data", "results")
    os.makedirs(results_dir, exist_ok=True)
    label = "midsmall" if universe == "midsmall" else "extended"
    lines = [
        f"# Factor IC Analysis - {label}", "",
        f"Leakage-free Spearman rank IC of each factor score (as-of date) vs the forward "
        f"21-trading-day return; window {start_date} -> {end_date}; {len(price_dict)} names; "
        f"monthly rebalances. Residual momentum {'on' if cfg.use_residual_momentum else 'off'}, "
        f"sector-neutral {'on' if cfg.sector_neutral else 'off'}.", "",
        "| Factor | IC mean | IC IR | t-stat | hit rate | Q-spread/mo | n |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, ic, qs, _dec in rows:
        lines.append(f"| {name} | {_f(ic['ic_mean'])} | {_f(ic['ic_ir'])} | {_f(ic['t_stat'])} | "
                     f"{ic['hit_rate'] * 100:.0f}% | {qs['mean_spread'] * 100:+.2f}% | {ic['n']} |")
    lines += ["", "## IC decay (mean IC by forward horizon, trading days)", "",
              "| Factor | 21d | 63d | 126d | 252d |", "| --- | --- | --- | --- | --- |"]
    for name, _ic, _qs, dec in rows:
        lines.append(f"| {name} | {_f(dec.get(21, float('nan')))} | {_f(dec.get(63, float('nan')))} "
                     f"| {_f(dec.get(126, float('nan')))} | {_f(dec.get(252, float('nan')))} |")
    lines += ["", "_IC > 0 means the factor ranks winners above losers; |IC| ~ 0.03-0.05 is "
              "typical for a genuine single equity factor. IR and t-stat gauge consistency._"]
    path = os.path.join(results_dir, f"FACTOR_IC_{label}.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    logger.info(f"Factor IC report written: {path}")
    return rows


def run_capacity_analysis(start_date, end_date, universe="midsmall"):
    """Capacity / liquidity analysis: sweep AUM through the impact-cost model and
    report the book size at which net Sharpe decays. Writes CAPACITY_<label>.md.
    """
    logger.info("=" * 60)
    logger.info(f"STEP: CAPACITY / LIQUIDITY ANALYSIS ({universe})")
    logger.info("=" * 60)
    from src import config as cfg_mod
    from src.capacity import DEFAULT_AUM_LEVELS, capacity_estimate, capacity_sweep

    syms, cost_model, cfg, cost_tier = _strategy_profile(universe)
    rf_annual = float(getattr(cfg_mod, "RISK_FREE_RATE", 0.065))
    base = os.path.dirname(os.path.abspath(__file__))

    engineer = FeatureEngineer()
    price_dict = {}
    for s in syms:
        df = engineer.load_stock_data(s)
        if df is not None and not df.empty:
            price_dict[s] = df
    if len(price_dict) < 20:
        logger.error("Need >= 20 symbols for capacity analysis. Run --collect-data first.")
        return None

    market_close = None
    if cfg.use_residual_momentum:
        mpath = os.path.join(base, "data", "macro", "nifty50_index.csv")
        if os.path.exists(mpath):
            try:
                market_close = pd.read_csv(mpath, index_col=0, parse_dates=True)["Close"].dropna()
            except Exception:
                market_close = None
    sec_map = None
    if cfg.sector_neutral:
        import json
        sec_map = dict(SECTOR_MAP)
        mid_path = os.path.join(base, "data", "universe", "sector_map_midsmall.json")
        if os.path.exists(mid_path):
            try:
                sec_map.update(json.load(open(mid_path)))
            except Exception:
                pass

    sweep = capacity_sweep(price_dict, start_date, end_date, cfg=cfg,
                           aum_levels=DEFAULT_AUM_LEVELS, rf_annual=rf_annual,
                           market_close=market_close, sector_map=sec_map, cost_model=cost_model)
    est = capacity_estimate(sweep, sharpe_retention=0.8)

    logger.info("AUM sweep (net of market-impact + regulatory costs):")
    for _, row in sweep.iterrows():
        logger.info(f"  AUM Rs {row['aum']:>15,.0f}: CAGR {row['cagr'] * 100:6.1f}%  "
                    f"Sharpe {row['sharpe']:5.2f}  cost_drag {row['cost_drag_pct_of_aum'] * 100:5.2f}%  "
                    f"turnover {row['avg_turnover']:.2f}")
    if est:
        logger.info(f"Capacity (>= {est['sharpe_retention']:.0%} of base Sharpe "
                    f"{est['base_sharpe']:.2f}): ~ Rs {est['capacity_aum']:,.0f}")

    results_dir = os.path.join(base, "data", "results")
    os.makedirs(results_dir, exist_ok=True)
    label = "midsmall" if universe == "midsmall" else "extended"
    lines = [
        f"# Capacity / Liquidity Analysis - {label}", "",
        f"Strategy run at increasing AUM through the square-root market-impact + "
        f"Indian regulatory cost model ({cost_tier}-cap tier). Net of all costs; "
        f"window {start_date} -> {end_date}.", "",
        "| AUM (INR) | CAGR | Sharpe | MaxDD | Turnover | Cost drag (% of AUM) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for _, row in sweep.iterrows():
        lines.append(f"| {row['aum']:,.0f} | {row['cagr'] * 100:.1f}% | {row['sharpe']:.2f} | "
                     f"{row['max_drawdown'] * 100:.1f}% | {row['avg_turnover']:.2f} | "
                     f"{row['cost_drag_pct_of_aum'] * 100:.2f}% |")
    if est:
        lines += [
            "",
            f"**Capacity estimate:** at the {est['sharpe_retention']:.0%} Sharpe-retention "
            f"threshold (base Sharpe {est['base_sharpe']:.2f}), the book holds its edge up to "
            f"**~ Rs {est['capacity_aum']:,.0f}** AUM.", "",
            "_Capacity is set by liquidity: impact cost grows with order size relative to each "
            "name's median traded value (ADV), so net Sharpe decays as AUM rises._",
        ]
    path = os.path.join(results_dir, f"CAPACITY_{label}.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    logger.info(f"Capacity report written: {path}")
    return sweep


def run_survivorship_analysis(start_date, end_date):
    """Bound how much of the midcap edge is survivorship bias: a return-haircut
    sweep plus a phantom-delisting injection. Writes SURVIVORSHIP.md.
    """
    logger.info("=" * 60)
    logger.info("STEP: SURVIVORSHIP-BIAS SENSITIVITY (midcap)")
    logger.info("=" * 60)

    from src import config as cfg_mod
    from src.execution_costs import TIER_MID_CAP, model_for_tier
    from src.survivorship import (
        breakeven_haircut,
        phantom_delisting_panel,
        survivorship_sweep,
    )

    universe = getattr(cfg_mod, "STOCK_UNIVERSE_MIDSMALL", [])
    rf_annual = float(getattr(cfg_mod, "RISK_FREE_RATE", 0.065))
    base = os.path.dirname(os.path.abspath(__file__))
    engineer = FeatureEngineer()
    price_dict = {s: engineer.load_stock_data(s) for s in universe}
    price_dict = {s: d for s, d in price_dict.items() if d is not None and not d.empty}
    if len(price_dict) < 20:
        logger.error("Need the midcap universe collected first (--collect-data).")
        return None

    mpath = os.path.join(base, "data", "macro", "nifty50_index.csv")
    market_close = (pd.read_csv(mpath, index_col=0, parse_dates=True)["Close"]
                    if os.path.exists(mpath) else None)
    cm = model_for_tier(TIER_MID_CAP, brokerage_rate=0.0003, segment=Segment.DELIVERY)

    def _run(pdict, long_short, tv):
        cfg = CrossSectionalConfig(use_residual_momentum=True, sector_neutral=False,
                                   long_short=long_short, target_vol=tv, top_quantile=0.20)
        return run_cross_sectional(pdict, start_date, end_date, cfg, rf_annual=rf_annual,
                                   market_close=market_close, cost_model=cm).equity

    def _stats(eq):
        return performance_stats(equity_to_returns(eq), rf_annual)

    # Baseline equities.
    lo = _run(price_dict, False, 0.12)
    ls = _run(price_dict, True, 0.10)
    ew_px = {s: d["Close"].loc[start_date:end_date] for s, d in price_dict.items()}
    ew_px = {s: p for s, p in ew_px.items() if not p.empty}
    ew = equal_weight_equity(ew_px, 1_000_000)
    nifty = (buy_and_hold_equity(market_close.loc[start_date:end_date], 1_000_000)
             if market_close is not None else None)

    # 1) Haircut sweep on the long-only strategy.
    benchmarks = {"NIFTY": nifty, "EqualWeight": ew} if nifty is not None else {"EqualWeight": ew}
    sweep = survivorship_sweep(lo, benchmarks, rf_annual,
                               haircuts=[0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
    be_nifty = breakeven_haircut(sweep, "excess_vs_NIFTY") if nifty is not None else float("nan")
    be_ew = breakeven_haircut(sweep, "excess_vs_EqualWeight")

    # 2) Phantom-delisting injection (~20% of universe as would-be delistings).
    close = build_close_panel(price_dict)
    n_phantom = max(5, int(0.20 * len(price_dict)))
    phantoms = phantom_delisting_panel(close.index, n_phantom, seed=7)
    pd_aug = {**price_dict, **phantoms}
    lo_p = _run(pd_aug, False, 0.12)
    ls_p = _run(pd_aug, True, 0.10)
    ew_px_p = {s: d["Close"].loc[start_date:end_date] for s, d in pd_aug.items()}
    ew_px_p = {s: p for s, p in ew_px_p.items() if not p.empty}
    ew_p = equal_weight_equity(ew_px_p, 1_000_000)

    from src.benchmark import _markdown_table

    def _row(label, eq):
        s = _stats(eq)
        return f"| {label} | {s['cagr']:+.2%} | {s['sharpe']:.2f} | {s['max_drawdown']:.2%} |"

    sw = sweep.copy()
    for c in sw.columns:
        if c == "haircut_pct":
            sw[c] = sw[c].map(lambda v: f"{v:.0f}%")
        elif c == "sharpe":
            sw[c] = sw[c].map(lambda v: f"{v:.2f}")
        else:
            sw[c] = sw[c].map(lambda v: f"{v:+.2%}")
    sw.index = [""] * len(sw)
    sw.index.name = "#"

    lines = [
        "# Survivorship-Bias Sensitivity - Midcap Strategy",
        "",
        f"Window {start_date} -> {end_date}; {len(price_dict)} surviving midcaps; "
        "residual momentum, mid-cap costs, net of costs.",
        "",
        "## 1) Return-haircut sweep (long-only strategy)",
        "",
        "Each row subtracts an annual survivorship 'premium' from the strategy "
        "only (benchmarks unchanged - the conservative direction).",
        "",
    ] + _markdown_table(sw) + [
        "",
        f"- Breakeven vs **NIFTY**: edge survives a haircut up to **{be_nifty:.0f}%/yr**.",
        f"- Breakeven vs **Equal-weight**: edge survives up to **{be_ew:.0f}%/yr**.",
        "- Empirical small-cap survivorship bias is ~1-4%/yr; compare against the "
        "breakevens above.",
        "",
        "## 2) Phantom-delisting injection",
        "",
        f"Added {n_phantom} synthetic declining 'would-be-delisted' names to the "
        "universe and re-ran. A momentum strategy should avoid them (long-only) "
        "or short them (long/short); equal-weight must hold them. If the edge were "
        "a survivorship artefact, adding losers would erase it.",
        "",
        "| Portfolio | CAGR | Sharpe | Max DD |",
        "| --- | --- | --- | --- |",
        _row("Long-only - survivors only", lo),
        _row("Long-only - with phantoms", lo_p),
        _row("Long/short - survivors only", ls),
        _row("Long/short - with phantoms", ls_p),
        _row("Equal-weight - survivors only", ew),
        _row("Equal-weight - with phantoms", ew_p),
        "",
        "## Honest reading",
        "",
        "- **Absolute returns are inflated by survivorship** - the haircut sweep "
        "shows how much cushion exists before the edge over each benchmark "
        "disappears.",
        "- **The relative selection edge is robust:** injecting would-be "
        "delistings hurts equal-weight at least as much as the strategy (the "
        "strategy avoids or shorts the losers), so the strategy-minus-benchmark "
        "spread does not depend on excluding losers.",
        "- The phantom long/short Sharpe is **directional, not literal** - "
        "synthetic decliners are cleaner to short than real delistings, so read "
        "it as 'survivorship helps long/short' rather than a forecast.",
        "- **Cannot be fully removed for free** - a true point-in-time, "
        "delisting-inclusive universe (paid data) is required to settle the "
        "absolute magnitude. This sweep brackets the plausible range.",
        "",
    ]
    results_dir = os.path.join(base, "data", "results")
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "SURVIVORSHIP.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    sweep.to_csv(os.path.join(results_dir, "survivorship_sweep.csv"), index=False)

    logger.info(f"Breakeven haircut vs NIFTY: {be_nifty:.0f}%/yr; vs EqualWeight: {be_ew:.0f}%/yr")
    logger.info(f"Phantom injection: LO Sharpe {_stats(lo)['sharpe']:.2f} -> {_stats(lo_p)['sharpe']:.2f}; "
                f"EW Sharpe {_stats(ew)['sharpe']:.2f} -> {_stats(ew_p)['sharpe']:.2f}; "
                f"L/S Sharpe {_stats(ls)['sharpe']:.2f} -> {_stats(ls_p)['sharpe']:.2f}")
    logger.info(f"Report written: {os.path.join(results_dir, 'SURVIVORSHIP.md')}")
    return sweep


def _paper_state_path(live_dir):
    return os.path.join(live_dir, "paper_state.json")


def _load_paper(live_dir, initial_balance):
    """Load a persisted PaperBrokerAdapter (so positions survive between runs)."""
    adapter = PaperBrokerAdapter(initial_balance=initial_balance)
    path = _paper_state_path(live_dir)
    if os.path.exists(path):
        import json
        with open(path) as f:
            d = json.load(f)
        adapter.balance = d.get("balance", initial_balance)
        adapter.used_margin = d.get("used_margin", 0.0)
        adapter.order_counter = d.get("order_counter", 0)
        adapter.trade_history = d.get("trade_history", [])
        adapter.positions = {k: Position(**v) for k, v in d.get("positions", {}).items()}
    return adapter


def _save_paper(adapter, live_dir):
    import json
    os.makedirs(live_dir, exist_ok=True)
    d = {
        "balance": adapter.balance,
        "used_margin": adapter.used_margin,
        "order_counter": adapter.order_counter,
        "trade_history": adapter.trade_history,
        "positions": {k: vars(p) for k, p in adapter.positions.items()},
    }
    with open(_paper_state_path(live_dir), "w") as f:
        json.dump(d, f, indent=2)


def _paper_equity(adapter):
    return float(adapter.balance + sum(p.quantity * (p.last_price or p.average_price)
                                       for p in adapter.positions.values()))


def _mark_paper_to_market(adapter):
    """Refresh each open position's last_price from the latest cached close.

    The paper adapter only stamps last_price at fill time, so between trades the
    equity would be measured at cost. Re-mark against the most recent cached bar
    before any equity/profit calculation so MTM reflects actual price moves.
    Falls back to the entry price for any symbol with no cached data.
    """
    engineer = FeatureEngineer()
    for pos in adapter.positions.values():
        df = engineer.load_stock_data(pos.symbol)
        if df is None or df.empty or "Close" not in df.columns:
            continue
        last = float(df["Close"].iloc[-1])
        pos.last_price = last
        pos.pnl = (last - pos.average_price) * pos.quantity
        pos.mtm = last * pos.quantity
    return adapter


def _latest_target_weights(universe_label, max_holdings=None):
    """Point-in-time target weights as of the latest cached data, plus a price map."""
    syms, _, cfg, _ = _strategy_profile(universe_label, max_holdings=max_holdings)
    engineer = FeatureEngineer()
    price_dict = {s: engineer.load_stock_data(s) for s in syms}
    price_dict = {s: d for s, d in price_dict.items() if d is not None and not d.empty}
    if len(price_dict) < 20:
        return None, None, None
    close = build_close_panel(price_dict)
    asof = pd.Timestamp(close.index.max())
    base = os.path.dirname(os.path.abspath(__file__))
    mpath = os.path.join(base, "data", "macro", "nifty50_index.csv")
    market_close = (pd.read_csv(mpath, index_col=0, parse_dates=True)["Close"]
                    if os.path.exists(mpath) else None)
    market_rets = (market_close.reindex(close.index).ffill().pct_change()
                   if (cfg.use_residual_momentum and market_close is not None)
                   else (close.pct_change().mean(axis=1) if cfg.use_residual_momentum else None))
    tw = build_target_weights(close, [asof], cfg, market_rets=market_rets,
                              sector_map=(SECTOR_MAP if cfg.sector_neutral else None))
    if tw.empty:
        return None, None, asof
    weights = tw.loc[asof][tw.loc[asof].abs() > 1e-9]
    price_map = {s: float(close[s].loc[:asof].iloc[-1]) for s in close.columns}
    return weights, price_map, asof


def run_live_trade(universe_label="extended", broker="paper", execute=False,
                   allow_live=False, max_holdings=None):
    """One execution cycle: strategy targets -> risk-checked orders. Paper by
    default; dry-run unless --execute; real broker gated behind confirmation.
    """
    logger.info("=" * 60)
    logger.info(f"STEP: LIVE TRADE CYCLE ({broker}, {universe_label})")
    logger.info("=" * 60)

    base = os.path.dirname(os.path.abspath(__file__))
    live_dir = os.path.join(base, "data", "live", universe_label)
    os.makedirs(live_dir, exist_ok=True)
    ledger = CapitalLedger(os.path.join(live_dir, "ledger.json"))

    weights, price_map, asof = _latest_target_weights(
        universe_label, max_holdings=_live_max_holdings(universe_label, max_holdings))
    if weights is None or weights.empty:
        logger.error("No target weights available (collect data / check universe).")
        return None
    logger.info(f"Target: {len(weights)} holdings as of {asof.date()}.")

    if broker in ("zerodha", "dhan"):
        if not allow_live:
            logger.error("Refusing live order routing without --i-understand-live. "
                         "Run in --broker paper first, and only go live after the "
                         "forward track record validates the strategy.")
            return None
        from src.broker_adapter import get_broker_adapter
        if broker == "zerodha":
            api_key = os.environ.get("ZERODHA_API_KEY")
            access_token = os.environ.get("ZERODHA_ACCESS_TOKEN")
            if not api_key:
                logger.error("Set ZERODHA_API_KEY env var for live trading.")
                return None
            if not access_token:
                logger.error("Set ZERODHA_ACCESS_TOKEN (pre-generated via the Kite "
                             "login flow) for live Zerodha trading; the interactive "
                             "login is not automated. See ZERODHA_SETUP.md.")
                return None
            adapter = get_broker_adapter("zerodha")
            creds = BrokerCredentials(api_key=api_key,
                                      api_secret=os.environ.get("ZERODHA_API_SECRET", ""),
                                      access_token=access_token,
                                      totp_secret=os.environ.get("ZERODHA_TOTP"),
                                      environment="live")
        else:  # dhan
            client_id = os.environ.get("DHAN_CLIENT_ID")
            access_token = os.environ.get("DHAN_ACCESS_TOKEN")
            if not (client_id and access_token):
                logger.error("Set DHAN_CLIENT_ID / DHAN_ACCESS_TOKEN env vars for live trading. "
                             "Generate the token at web.dhan.co -> Profile -> DhanHQ Trading APIs.")
                return None
            adapter = get_broker_adapter("dhan")
            creds = BrokerCredentials(api_key=access_token, api_secret="",
                                      client_id=client_id, environment="live")
        token = adapter.authenticate(creds)
        market_hours_only = True
        paper = None
    else:
        initial = ledger.net_invested()
        if initial <= 0:
            initial = 1_000_000.0
            logger.info("No deposits recorded; using Rs 10,00,000 paper capital. "
                        "Use --deposit to set real capital.")
        paper = _load_paper(live_dir, initial)
        adapter = paper
        creds = BrokerCredentials(api_key="paper", api_secret="paper", environment="paper")
        token = adapter.authenticate(creds)
        market_hours_only = False  # paper can be run anytime for testing

    cfg = ExecutionConfig(dry_run=not execute, market_hours_only=market_hours_only)
    engine = LiveExecutionEngine(adapter, creds, token, config=cfg,
                                 kill_switch_path=os.path.join(live_dir, "KILL_SWITCH"))
    report = engine.execute(weights, price_map=price_map)

    if report.halted_reason:
        logger.warning(f"Cycle halted: {report.halted_reason}")
    else:
        logger.info(f"{'DRY-RUN - ' if cfg.dry_run else ''}planned {len(report.planned)} orders "
                    f"(capital Rs {report.capital:,.0f}).")
        for p in report.planned[:10]:
            logger.info(f"  {p.order.side.value:<4} {p.order.quantity:>6} {p.order.symbol:<12} "
                        f"~Rs {p.value:,.0f}  [{p.reason}]")
        if report.placed:
            ok = sum(1 for r in report.placed if r["success"])
            logger.info(f"Placed {ok}/{len(report.placed)} orders.")
        if report.reconciliation is not None:
            rec = report.reconciliation
            if rec["matched"]:
                logger.info("Reconciliation: broker positions match the target.")
            else:
                logger.warning(f"Reconciliation: {rec['n_mismatched']} name(s) off target "
                               f"(total drift Rs {rec['total_abs_drift_value']:,.0f}):")
                mismatches = [x for x in rec["rows"] if x["drift_qty"] != 0]
                for r in mismatches[:10]:
                    logger.warning(f"  {r['symbol']:<12} intended {r['intended_qty']:>7} "
                                   f"actual {r['actual_qty']:>7} drift {r['drift_qty']:>+7} "
                                   f"(Rs {r['drift_value']:,.0f})")
        if report.reconciliation is not None:
            rec = report.reconciliation
            if rec["matched"]:
                logger.info("Reconciliation: broker positions match the target.")
            else:
                logger.warning(f"Reconciliation: {rec['n_mismatched']} name(s) off target "
                               f"(total drift Rs {rec['total_abs_drift_value']:,.0f}):")
                mismatches = [x for x in rec["rows"] if x["drift_qty"] != 0]
                for r in mismatches[:10]:
                    logger.warning(f"  {r['symbol']:<12} intended {r['intended_qty']:>7} "
                                   f"actual {r['actual_qty']:>7} drift {r['drift_qty']:>+7} "
                                   f"(Rs {r['drift_value']:,.0f})")

    if paper is not None and not cfg.dry_run and report.placed:
        _save_paper(paper, live_dir)
        logger.info(f"Paper equity now Rs {_paper_equity(paper):,.0f} (state saved).")

    # Append an execution record for the audit trail.
    if report.planned:
        import csv
        recpath = os.path.join(live_dir, "executions.csv")
        newf = not os.path.exists(recpath)
        with open(recpath, "a", newline="") as f:
            w = csv.writer(f)
            if newf:
                w.writerow(["timestamp", "broker", "symbol", "side", "quantity", "value", "dry_run", "placed"])
            ts = pd.Timestamp.now().isoformat(timespec="seconds")
            placed_syms = {r["symbol"] for r in report.placed if r["success"]}
            for p in report.planned:
                w.writerow([ts, broker, p.order.symbol, p.order.side.value, p.order.quantity,
                            round(p.value, 2), cfg.dry_run, p.order.symbol in placed_syms])
    logger.info(f"Audit trail: {os.path.join(live_dir, 'executions.csv')}")
    return report


def run_treasury(universe_label="extended", broker="paper", deposit=None,
                 withdraw=None, report_flag=False):
    """Capital ledger + profit accounting. Brokers cannot auto-transfer to a
    bank, so this records deposits/withdrawals and prints manual payout steps.
    """
    logger.info("=" * 60)
    logger.info(f"STEP: TREASURY ({universe_label})")
    logger.info("=" * 60)
    base = os.path.dirname(os.path.abspath(__file__))
    live_dir = os.path.join(base, "data", "live", universe_label)
    os.makedirs(live_dir, exist_ok=True)
    ledger = CapitalLedger(os.path.join(live_dir, "ledger.json"))

    if deposit:
        ledger.deposit(deposit)
        logger.info(f"Recorded deposit Rs {deposit:,.2f}. Net invested Rs {ledger.net_invested():,.2f}.")
        if broker == "paper" and os.path.exists(_paper_state_path(live_dir)):
            paper = _load_paper(live_dir, ledger.net_invested())
            paper.balance += deposit
            _save_paper(paper, live_dir)
    if withdraw:
        ledger.withdraw(withdraw)
        logger.info(f"Recorded withdrawal Rs {withdraw:,.2f}. Net invested Rs {ledger.net_invested():,.2f}.")
        if broker == "paper" and os.path.exists(_paper_state_path(live_dir)):
            paper = _load_paper(live_dir, ledger.net_invested())
            paper.balance = max(0.0, paper.balance - withdraw)
            _save_paper(paper, live_dir)

    if report_flag or not (deposit or withdraw):
        if broker == "paper":
            if os.path.exists(_paper_state_path(live_dir)):
                paper = _load_paper(live_dir, ledger.net_invested())
                _mark_paper_to_market(paper)
                _save_paper(paper, live_dir)
                equity = _paper_equity(paper)
            else:
                equity = ledger.net_invested()
        else:
            equity = ledger.net_invested()  # live equity requires an authenticated broker call
        rep = profit_report(equity, ledger)
        logger.info("Treasury report:")
        logger.info(f"  Net invested:  Rs {rep['net_invested']:,.2f}")
        logger.info(f"  Equity (MTM):  Rs {rep['equity']:,.2f}")
        logger.info(f"  Profit:        Rs {rep['profit']:,.2f}  ({rep['return_pct']:+.2%})")
        logger.info(f"  Withdrawable:  Rs {rep['withdrawable']:,.2f}")
        for line in withdrawal_instructions(rep["withdrawable"]):
            logger.info(f"  {line}")
        return rep
    return None


def run_update_sentiment(symbols, backend="lexicon"):
    """Fetch + score + append today's news sentiment for the universe, then
    print a point-in-time cross-sectional snapshot.
    """
    logger.info("=" * 60)
    logger.info("STEP: NEWS SENTIMENT UPDATE (point-in-time capture)")
    logger.info("=" * 60)

    from src import config as cfg_mod
    universe = symbols or getattr(cfg_mod, "STOCK_UNIVERSE_EXTENDED", cfg_mod.STOCK_UNIVERSE)
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

    captured = update_sentiment_store(universe, data_dir, backend=backend)
    if not captured:
        logger.warning("No sentiment captured.")
        return None

    today = pd.Timestamp.today().normalize()
    snap = sentiment_scores_asof(data_dir, universe, today + pd.Timedelta(days=1)).dropna()
    snap = snap.sort_values(ascending=False)
    logger.info(f"Captured sentiment for {len(captured)} symbols using '{backend}' backend.")
    if not snap.empty:
        logger.info("Top positive sentiment:")
        for s, v in snap.head(8).items():
            logger.info(f"  {s:<12} {v:+.3f}")
        logger.info("Top negative sentiment:")
        for s, v in snap.tail(5).items():
            logger.info(f"  {s:<12} {v:+.3f}")
    logger.info("Sentiment appended to data/sentiment/<symbol>.csv (append-only PIT store).")
    return captured


def run_cross_sectional_report(start_date, end_date, long_short=False,
                               target_vol=0.12, top_quantile=0.20,
                               residual_momentum=False, sector_neutral=False,
                               use_sentiment=False, sentiment_weight=0.5,
                               universe="extended", cost_tier="large",
                               cs_ensemble=False):
    """Cross-sectional factor strategy (momentum + low-vol), benchmarked against
    NIFTY / equal-weight with Deflated Sharpe + PBO over a top-quantile grid.
    """
    logger.info("=" * 60)
    logger.info("STEP: CROSS-SECTIONAL FACTOR STRATEGY + BENCHMARK")
    logger.info("=" * 60)

    from src import config as cfg_mod
    if universe == "midsmall":
        universe = getattr(cfg_mod, "STOCK_UNIVERSE_MIDSMALL", [])
    else:
        universe = getattr(cfg_mod, "STOCK_UNIVERSE_EXTENDED", cfg_mod.STOCK_UNIVERSE)
    rf_annual = float(getattr(cfg_mod, "RISK_FREE_RATE", 0.065))
    tier = {"large": TIER_LARGE_CAP, "mid": TIER_MID_CAP, "small": TIER_SMALL_CAP}.get(
        cost_tier, TIER_LARGE_CAP)
    cost_model = model_for_tier(tier, brokerage_rate=0.0003, segment=Segment.DELIVERY)
    logger.info(f"Universe: {len(universe)} names | cost tier: {cost_tier}")
    sentiment_dir = (os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
                     if use_sentiment else None)

    engineer = FeatureEngineer()
    price_dict = {}
    for sym in universe:
        df = engineer.load_stock_data(sym)
        if df is not None and not df.empty:
            price_dict[sym] = df
    logger.info(f"Loaded {len(price_dict)}/{len(universe)} symbols for cross-section.")
    if len(price_dict) < 20:
        logger.error("Need >= 20 symbols for a cross-sectional strategy. Run --collect-data first.")
        return None

    # Full market history (NIFTY 50) for the residual-momentum market model.
    market_close = None
    if residual_momentum:
        mpath = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "data", "macro", "nifty50_index.csv")
        if os.path.exists(mpath):
            try:
                mdf = pd.read_csv(mpath, index_col=0, parse_dates=True)
                if "Close" in mdf.columns:
                    market_close = mdf["Close"].dropna()
            except Exception:
                market_close = None
    sec_map = None
    if sector_neutral:
        import json
        sec_map = dict(SECTOR_MAP)  # large-cap map
        mid_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "data", "universe", "sector_map_midsmall.json")
        if os.path.exists(mid_path):
            try:
                sec_map.update(json.load(open(mid_path)))  # add midcap GICS sectors
            except Exception:
                pass

    # Each top-quantile is a candidate configuration; the grid feeds DSR/PBO.
    grid = sorted({0.10, 0.15, 0.20, 0.25, 0.30, round(top_quantile, 2)})
    config_returns, config_equity, sr_trials = {}, {}, []
    primary_equity, primary_diag = None, None
    rf_pp = rf_annual / 252.0

    for q in grid:
        cfg = CrossSectionalConfig(
            w_momentum=1.0, w_lowvol=1.0, w_reversal=0.0,
            top_quantile=q, long_short=long_short, target_vol=target_vol,
            use_residual_momentum=residual_momentum, sector_neutral=sector_neutral,
            w_sentiment=(sentiment_weight if use_sentiment else 0.0),
        )
        try:
            res = run_cross_sectional(price_dict, start_date, end_date, cfg,
                                      rf_annual=rf_annual, market_close=market_close,
                                      sector_map=sec_map, sentiment_dir=sentiment_dir,
                                      cost_model=cost_model)
        except Exception as e:
            logger.warning(f"  q={q}: skipped ({e})")
            continue
        rets = equity_to_returns(res.equity)
        if rets.empty:
            continue
        config_returns[f"q_{q}"] = rets
        config_equity[q] = res.equity
        sr_trials.append(per_period_sharpe(rets.values, rf_pp))
        logger.info(f"  q={q}: per-period Sharpe={sr_trials[-1]:.4f} "
                    f"avg_turnover={res.avg_turnover:.2f} avg_holdings={res.avg_holdings:.0f}")
        if abs(q - round(top_quantile, 2)) < 1e-9:
            primary_equity, primary_diag = res.equity, res

    if not config_returns or primary_equity is None:
        logger.error("Cross-sectional strategy produced no usable results.")
        return None

    curve_label = f"Cross-sectional (top {int(top_quantile*100)}%)"
    single_equity, single_label = primary_equity, curve_label
    if cs_ensemble:
        from src.cross_sectional import run_cross_sectional_ensemble
        base_cfg = CrossSectionalConfig(
            w_momentum=1.0, w_lowvol=1.0, w_reversal=0.0, top_quantile=top_quantile,
            long_short=long_short, target_vol=target_vol,
            use_residual_momentum=residual_momentum, sector_neutral=sector_neutral,
            w_sentiment=(sentiment_weight if use_sentiment else 0.0),
        )
        try:
            ens = run_cross_sectional_ensemble(
                price_dict, start_date, end_date, base_cfg=base_cfg,
                rf_annual=rf_annual, market_close=market_close, sector_map=sec_map,
                sentiment_dir=sentiment_dir, cost_model=cost_model,
            )
            primary_equity, primary_diag = ens.equity, ens
            curve_label = "Cross-sectional ENSEMBLE (top-quantile blend)"
            logger.info(f"Ensemble blend: avg_turnover={ens.avg_turnover:.2f} "
                        f"avg_holdings={ens.avg_holdings:.0f}")
        except Exception as e:
            logger.warning(f"Ensemble failed ({e}); falling back to single config.")
            cs_ensemble = False

    strat_returns = equity_to_returns(primary_equity)
    returns_matrix = pd.DataFrame(config_returns).dropna(how="any")

    report = BenchmarkReport(rf_annual=rf_annual)
    report.add_curve(curve_label, primary_equity)
    if cs_ensemble:
        # Keep the single-config curve visible for an honest side-by-side.
        report.add_curve(f"{single_label} [single-config]", single_equity)

    nifty = _load_nifty50_long(start_date, end_date)
    if nifty is not None:
        report.add_curve("Buy&Hold NIFTY 50", buy_and_hold_equity(nifty, 1_000_000))
    else:
        logger.warning("NIFTY 50 series unavailable; skipping passive benchmark.")

    ew_prices = {s: d["Close"].loc[start_date:end_date] for s, d in price_dict.items()
                 if d is not None and not d.empty and "Close" in d.columns}
    ew_prices = {s: px for s, px in ew_prices.items() if not px.empty}
    if ew_prices:
        report.add_curve("Equal-weight B&H (universe)",
                         equal_weight_equity(ew_prices, 1_000_000))

    report.dsr = deflated_sharpe_ratio(strat_returns, sr_trials=sr_trials, rf_annual=rf_annual)
    report.pbo = cscv_pbo(returns_matrix, n_splits=10)

    # Statistical robustness: stationary-bootstrap CI on the headline Sharpe, and
    # White's Reality Check over the searched grid vs the equal-weight benchmark.
    from src.robustness import ann_sharpe, bootstrap_metric_ci, reality_check
    report.bootstrap = bootstrap_metric_ci(
        strat_returns, lambda r: ann_sharpe(r, rf_annual=rf_annual), n_boot=1000)
    if ew_prices:
        ew_ret = equity_to_returns(equal_weight_equity(ew_prices, 1_000_000))
        excess = pd.DataFrame(config_returns).sub(ew_ret, axis=0).dropna(how="any")
        if not excess.empty:
            report.reality_check = reality_check(excess, n_boot=1000)

    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "results")
    os.makedirs(results_dir, exist_ok=True)
    md = report.to_markdown("Cross-Sectional Factor Strategy - Benchmark Report")
    extra = (
        f"\n\n## Strategy detail\n\n"
        f"- Universe: {len(price_dict)} liquid NSE names; monthly rebalance; "
        f"long{'/short' if long_short else '-only'}; vol target "
        f"{target_vol if target_vol else 'off'}.\n"
        f"- Factors: {'residual (market-model) ' if residual_momentum else '12-1 '}momentum "
        f"+ low-volatility (price-based, point-in-time clean)"
        f"{'; sector-neutral scoring' if sector_neutral else ''}.\n"
        f"- Avg turnover/rebalance: {primary_diag.avg_turnover:.2f}; "
        f"avg holdings: {primary_diag.avg_holdings:.0f}; "
        f"total costs: INR {primary_diag.total_cost_inr:,.0f}.\n"
        f"- Caveats: current-constituent universe applied historically "
        f"(mild survivorship); quality/value excluded from backtest (no free "
        f"point-in-time fundamentals).\n"
    )
    with open(os.path.join(results_dir, "cross_sectional_report.md"), "w", encoding="utf-8") as f:
        f.write(md + extra)
    import json
    with open(os.path.join(results_dir, "cross_sectional_report.json"), "w") as f:
        json.dump(report.to_dict(), f, indent=2, default=_json_safe)
    primary_equity.to_csv(os.path.join(results_dir, "cross_sectional_equity.csv"))

    logger.info("\n" + report.table().to_string(float_format=lambda v: f"{v:.4f}"))
    logger.info(
        f"\nDeflated Sharpe: {report.dsr.get('deflated_sharpe', 0):.1%}  "
        f"PSR: {report.dsr.get('psr', 0):.1%}  "
        f"PBO: {report.pbo.get('pbo', float('nan')):.1%}"
    )
    logger.info(f"Report written to {os.path.join(results_dir, 'cross_sectional_report.md')}")
    return report


def run_momentum_backtest(symbols, start_date, end_date):
    """
    Backtest using momentum signals (SMA/ADX/Bollinger/ATR ensemble).
    No ML training required - signals are rule-based.
    """
    from src.feature_engineering import FeatureEngineer
    from src.momentum_signals import combined_momentum
    from src.position_sizing import EqualWeightSizer

    logger.info("=" * 60)
    logger.info("STEP: MOMENTUM BACKTEST")
    logger.info("=" * 60)

    engineer = FeatureEngineer()
    # Use 50% max weight per position for momentum (higher conviction = more capital)
    sizer = EqualWeightSizer(max_weight=0.50, max_portfolio_exposure=1.0)
    price_dict = {}
    signals_dict = {}

    for symbol in symbols:
        df = engineer.load_stock_data(symbol)
        if df is None:
            continue
        df = df.loc[start_date:end_date]
        if df.empty:
            continue
        price_dict[symbol] = df

        sig = combined_momentum(df)
        sig = sig.loc[start_date:end_date]
        signals_dict[symbol] = sig
        n_long = (sig["signal"] == 1).sum()
        n_short = (sig["signal"] == -1).sum()
        logger.info(f"{symbol}: {n_long} long, {n_short} short signals")

    if not signals_dict:
        logger.error("No momentum signals generated.")
        return None

    backtester = _build_engine(price_dict, initial_capital=1_000_000, sizer=sizer)
    metrics = backtester.run_backtest(price_dict, signals_dict)

    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "results")
    os.makedirs(results_dir, exist_ok=True)

    equity_df = metrics["equity_curve"]
    equity_df.to_csv(os.path.join(results_dir, "momentum_equity_curve.csv"))

    trades_df = pd.DataFrame(backtester.trades)
    if not trades_df.empty:
        trades_df.to_csv(os.path.join(results_dir, "momentum_trades.csv"), index=False)

    logger.info("=" * 60)
    logger.info("MOMENTUM BACKTEST SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Initial Capital:          INR {metrics['initial_capital']:,.2f}")
    logger.info(f"Final Portfolio Value:    INR {metrics['final_portfolio_value']:,.2f}")
    logger.info(f"Total Return:             {metrics['total_return']:.2%}")
    logger.info(f"Sharpe Ratio:             {metrics['sharpe_ratio']:.2f}")
    logger.info(f"Max Drawdown:             {metrics['max_drawdown']:.2%}")
    logger.info(f"Win Rate:                 {metrics['win_rate']:.2%}")
    logger.info(f"Total Trades:             {metrics['total_trades']}")
    logger.info("=" * 60)
    return metrics



def run_paper_trading(symbols, strategy, capital, duration_days):
    """
    Live paper trading loop. Fetches prices, generates signals,
    routes orders through PaperBrokerAdapter, sleeps, repeats.
    """
    logger.info("=" * 60)
    logger.info("PAPER TRADING LOOP")
    logger.info("=" * 60)
    logger.info(f"Symbols: {symbols}")
    logger.info(f"Strategy: {strategy}")
    logger.info(f"Capital: INR {capital:,.2f}")
    logger.info(f"Duration: {duration_days} days")
    logger.info("=" * 60)

    import datetime
    import time

    import yfinance as yf

    from src.broker_adapter import (
        BrokerCredentials,
        Exchange,
        Order,
        OrderSide,
        PaperBrokerAdapter,
        ProductType,
    )
    from src.feature_engineering import FeatureEngineer
    from src.momentum_signals import combined_momentum

    # Setup
    broker = PaperBrokerAdapter(initial_balance=capital)
    creds = BrokerCredentials(api_key="paper", api_secret="paper", environment="paper")
    token = broker.authenticate(creds)

    # Load enough historical data for signal calculation (300 days for SMA 100 + ADX 14)
    engineer = FeatureEngineer()
    hist_data = {}
    for sym in symbols:
        df = engineer.load_stock_data(sym)
        if df is not None and not df.empty:
            hist_data[sym] = df
            logger.info(f"Loaded {len(df)} days of history for {sym}")
        else:
            # Fallback: fetch from yfinance
            try:
                ticker = yf.Ticker(f"{sym}.NS")
                df = ticker.history(period="2y")
                if not df.empty:
                    df = df.rename(columns={
                        'Open': 'Open', 'High': 'High', 'Low': 'Low',
                        'Close': 'Close', 'Volume': 'Volume'
                    })
                    df.index = df.index.tz_localize(None)
                    hist_data[sym] = df
                    logger.info(f"Fetched {len(df)} days of history for {sym} from yfinance")
            except Exception as e:
                logger.error(f"Failed to load data for {sym}: {e}")

    if not hist_data:
        logger.error("No historical data available. Cannot start paper trading.")
        return

    # Track current positions (symbol -> quantity)
    current_positions = {sym: 0 for sym in symbols}
    entry_prices = {sym: 0.0 for sym in symbols}

    end_time = datetime.datetime.now() + datetime.timedelta(days=duration_days)
    iteration = 0

    logger.info(f"Paper trading started at {datetime.datetime.now()}")
    logger.info(f"Will run until {end_time}")
    logger.info("Press Ctrl+C to stop early.")
    logger.info("-" * 60)

    try:
        while datetime.datetime.now() < end_time:
            iteration += 1
            now = datetime.datetime.now()

            # Only trade during market hours (9:15 AM - 3:30 PM IST, Mon-Fri)
            # For simulation, we check every 30 minutes during market hours
            if now.weekday() >= 5:  # Saturday=5, Sunday=6
                logger.info(f"[{now}] Weekend - skipping")
                time.sleep(3600)
                continue

            # For paper trading, we run once per day at market open (or simulation)
            # In a real deployment, this would connect to websocket tick data
            logger.info(f"\n[{now}] Paper Trading Iteration #{iteration}")
            logger.info("-" * 40)

            for sym in symbols:
                if sym not in hist_data:
                    continue

                # Get latest price
                try:
                    ticker = yf.Ticker(f"{sym}.NS")
                    hist = ticker.history(period="5d")
                    if hist.empty:
                        logger.warning(f"No price data for {sym}")
                        continue
                    latest_price = float(hist["Close"].iloc[-1])
                    latest_date = hist.index[-1]
                except Exception as e:
                    logger.warning(f"Price fetch failed for {sym}: {e}")
                    continue

                # Update historical data with latest price
                df = hist_data[sym].copy()
                if latest_date not in df.index:
                    # Append latest data point
                    new_row = pd.DataFrame({
                        'Open': hist['Open'].iloc[-1],
                        'High': hist['High'].iloc[-1],
                        'Low': hist['Low'].iloc[-1],
                        'Close': latest_price,
                        'Volume': hist['Volume'].iloc[-1],
                    }, index=[latest_date])
                    df = pd.concat([df, new_row])
                    df = df[~df.index.duplicated(keep='last')]
                    hist_data[sym] = df

                # Generate signal based on strategy
                sig = combined_momentum(df)
                latest_signal = int(sig['signal'].iloc[-1])

                current_qty = current_positions[sym]
                current_direction = 1 if current_qty > 0 else (-1 if current_qty < 0 else 0)

                logger.info(f"  {sym}: price={latest_price:.2f}, signal={latest_signal:+d}, position={current_qty}")

                # Check if we need to trade
                if latest_signal != 0 and latest_signal != current_direction:
                    # Close existing position if any
                    if current_qty != 0:
                        side = OrderSide.Sell if current_qty > 0 else OrderSide.Buy
                        order = Order(
                            symbol=sym,
                            quantity=abs(current_qty),
                            side=side,
                            order_type='MARKET',
                            product_type=ProductType.Delivery,
                            exchange=Exchange.NSE,
                        )
                        result = broker.place_order(creds, token, order)
                        if result.success:
                            logger.info(f"    CLOSED {sym}: {current_qty} @ {latest_price:.2f}")
                            pnl = (latest_price - entry_prices[sym]) * current_qty if current_qty > 0 else (entry_prices[sym] - latest_price) * abs(current_qty)
                            logger.info(f"    Trade P&L: Rs {pnl:,.2f}")
                        else:
                            logger.error(f"    Close failed: {result.message}")
                        current_positions[sym] = 0

                    # Open new position
                    if latest_signal != 0:
                        # Calculate position size: 50% of capital
                        portfolio_value = broker.balance + sum(
                            pos.quantity * latest_price for pos in broker.positions.values()
                        )
                        target_value = portfolio_value * 0.50
                        qty = int(target_value / latest_price)
                        if qty < 1:
                            qty = 1

                        side = OrderSide.Buy if latest_signal > 0 else OrderSide.Sell
                        order = Order(
                            symbol=sym,
                            quantity=qty,
                            side=side,
                            order_type='MARKET',
                            product_type=ProductType.Delivery,
                            exchange=Exchange.NSE,
                        )
                        result = broker.place_order(creds, token, order)
                        if result.success:
                            current_positions[sym] = qty if latest_signal > 0 else -qty
                            entry_prices[sym] = latest_price
                            logger.info(f"    OPENED {sym}: {current_positions[sym]} @ {latest_price:.2f}")
                        else:
                            logger.error(f"    Open failed: {result.message}")

                # Check stop-loss / take-profit for existing positions
                elif current_qty != 0 and entry_prices[sym] > 0:
                    entry = entry_prices[sym]
                    sl = entry * 0.97 if current_qty > 0 else entry * 1.03
                    tp = entry * 1.06 if current_qty > 0 else entry * 0.94

                    if current_qty > 0:
                        if latest_price <= sl or latest_price >= tp:
                            reason = "SL" if latest_price <= sl else "TP"
                            order = Order(
                                symbol=sym, quantity=current_qty, side=OrderSide.Sell,
                                order_type='MARKET', product_type=ProductType.Delivery,
                                exchange=Exchange.NSE,
                            )
                            result = broker.place_order(creds, token, order)
                            if result.success:
                                pnl = (latest_price - entry) * current_qty
                                logger.info(f"    EXIT {sym} ({reason}): {current_qty} @ {latest_price:.2f}, P&L: Rs {pnl:,.2f}")
                                current_positions[sym] = 0
                    else:
                        if latest_price >= sl or latest_price <= tp:
                            reason = "SL" if latest_price >= sl else "TP"
                            order = Order(
                                symbol=sym, quantity=abs(current_qty), side=OrderSide.Buy,
                                order_type='MARKET', product_type=ProductType.Delivery,
                                exchange=Exchange.NSE,
                            )
                            result = broker.place_order(creds, token, order)
                            if result.success:
                                pnl = (entry - latest_price) * abs(current_qty)
                                logger.info(f"    EXIT {sym} ({reason}): {current_qty} @ {latest_price:.2f}, P&L: Rs {pnl:,.2f}")
                                current_positions[sym] = 0

            # Portfolio summary
            total_value = broker.balance
            for sym in symbols:
                if sym in hist_data:
                    try:
                        ticker = yf.Ticker(f"{sym}.NS")
                        hist = ticker.history(period="1d")
                        if not hist.empty:
                            price = float(hist["Close"].iloc[-1])
                            qty = current_positions.get(sym, 0)
                            total_value += qty * price
                    except:
                        pass

            logger.info(f"\n  Portfolio: Cash=Rs {broker.balance:,.2f}, Total=Rs {total_value:,.2f}")
            logger.info(f"  Return: {(total_value / capital - 1)*100:.2f}%")
            logger.info("-" * 60)

            # Save state
            state = {
                'timestamp': now.isoformat(),
                'cash': broker.balance,
                'total_value': total_value,
                'positions': {sym: current_positions[sym] for sym in symbols},
                'entry_prices': {sym: float(entry_prices[sym]) for sym in symbols},
                'trades': len(broker.trade_history),
            }
            state_file = os.path.join('data', 'paper_trading_state.json')
            os.makedirs('data', exist_ok=True)
            import json
            with open(state_file, 'w') as f:
                json.dump(state, f, indent=2)

            # Sleep until next check (once per day for momentum strategy)
            logger.info("Sleeping 24 hours until next check...")
            time.sleep(86400)

    except KeyboardInterrupt:
        logger.info("\nPaper trading stopped by user.")

    # Final summary
    logger.info("=" * 60)
    logger.info("PAPER TRADING COMPLETE")
    logger.info("=" * 60)
    final_value = broker.balance
    for sym in symbols:
        qty = current_positions.get(sym, 0)
        if qty != 0 and sym in hist_data:
            try:
                ticker = yf.Ticker(f"{sym}.NS")
                hist = ticker.history(period="1d")
                if not hist.empty:
                    price = float(hist["Close"].iloc[-1])
                    final_value += qty * price
            except:
                pass

    logger.info(f"Final Portfolio Value: Rs {final_value:,.2f}")
    logger.info(f"Total Return: {(final_value / capital - 1)*100:.2f}%")
    logger.info(f"Total Trades: {len(broker.trade_history)}")
    logger.info(f"Orders Placed: {len(broker.orders)}")
    logger.info("=" * 60)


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

        # Calculate full history dates
        end_dt = datetime.now().date()
        start_dt = end_dt - timedelta(days=365 * 3) # Fetch 3 years of historical data for ML training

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
                          cs_ensemble=(args.cs_ensemble or args.evidence_universe == "midsmall"))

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

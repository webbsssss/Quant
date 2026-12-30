"""CLI pipeline stage: trading-system command implementations."""
import json
import logging
import os
from datetime import timedelta

import numpy as np
import pandas as pd

from cli import BASE_DIR
from cli.common import _build_engine, _json_safe, _load_nifty50
from src.backtesting import BacktestEngine
from src.benchmark import (
    BenchmarkReport,
    buy_and_hold_equity,
    cscv_pbo,
    deflated_sharpe_ratio,
    equal_weight_equity,
    equity_to_returns,
    per_period_sharpe,
)
from src.feature_engineering import FeatureEngineer
from src.ml_models import TradingModelManager
from src.walk_forward import WalkForwardBacktest, WalkForwardConfig

logger = logging.getLogger(__name__)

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
            logger.warning(
                f"Insufficient training data for {symbol} before {start_date} "
                f"(len: {len(train_features)}). Skipping to avoid look-ahead leakage "
                f"(training through the test period)."
            )
            continue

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
    results_dir = os.path.join(BASE_DIR, 'data', 'results')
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
    results_dir = os.path.join(BASE_DIR, "data", "results")
    os.makedirs(results_dir, exist_ok=True)

    equity_df = metrics["equity_curve"]
    equity_df.to_csv(os.path.join(results_dir, "wf_equity_curve.csv"))

    trades_df = pd.DataFrame(backtester.trades)
    if not trades_df.empty:
        trades_df.to_csv(os.path.join(results_dir, "wf_trades.csv"), index=False)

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
        logger.info(f"  thr={thresh}: per-period Sharpe={per_period_sharpe(rets.values, rf_pp):.4f}")

    if not config_returns:
        logger.error("No configuration produced returns - benchmark aborted.")
        return None

    # Honest threshold selection: pick the best threshold on an in-sample
    # *selection* window, then evaluate DSR/PBO on the held-out remainder.
    # This avoids optimising the headline metric on the same data used to
    # report validation statistics.
    n_periods = next(iter(config_returns.values())).shape[0]
    sel_split = max(1, int(n_periods * 0.6))
    _sel_window = slice(None, sel_split)
    _oos_window = slice(sel_split, None)

    def _pp_sharpe(equity):
        return per_period_sharpe(equity_to_returns(equity.iloc[_sel_window]).values, rf_pp)

    best_thresh = max(config_equity, key=_pp_sharpe)
    # Trials used by the Deflated Sharpe Ratio are the in-sample Sharpe ratios
    # of every grid configuration (the set the selection optimised over).
    sr_trials = [
        per_period_sharpe(equity_to_returns(config_equity[t].iloc[_sel_window]).values, rf_pp)
        for t in config_equity
    ]
    # Out-of-sample evaluation window only.
    strat_equity = config_equity[best_thresh].iloc[_oos_window]
    strat_returns = equity_to_returns(strat_equity)
    returns_matrix = pd.DataFrame(config_returns).iloc[_oos_window].dropna(how="any")

    logger.info(
        f"Threshold {best_thresh} selected in-sample (first {sel_split}/{n_periods} "
        f"periods); DSR/PBO reported on the held-out out-of-sample window."
    )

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

    results_dir = os.path.join(BASE_DIR, "data", "results")
    os.makedirs(results_dir, exist_ok=True)
    md = report.to_markdown("Quant Strategy Benchmark Report")
    with open(os.path.join(results_dir, "benchmark_report.md"), "w", encoding="utf-8") as f:
        f.write(md)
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

    results_dir = os.path.join(BASE_DIR, "data", "results")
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




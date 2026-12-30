"""CLI pipeline stage: trading-system command implementations."""
import json
import logging
import os
import time

import pandas as pd

from cli import BASE_DIR
from cli.common import (
    _latest_target_weights,
    _live_max_holdings,
    _load_paper,
    _mark_paper_to_market,
    _paper_equity,
    _paper_state_path,
    _save_paper,
    _strategy_profile,
)
from cli.sentiment import run_update_sentiment
from src.benchmark import buy_and_hold_equity, equity_to_returns, performance_stats
from src.broker_adapter import BrokerCredentials, PaperBrokerAdapter
from src.cross_sectional import SECTOR_MAP, build_close_panel, build_target_weights
from src.execution_engine import ExecutionConfig, LiveExecutionEngine
from src.feature_engineering import FeatureEngineer
from src.live_tracker import (
    append_signals_log,
    compute_live_record,
    get_inception,
    refresh_index,
    refresh_prices,
)
from src.treasury import CapitalLedger, profit_report, withdrawal_instructions

logger = logging.getLogger(__name__)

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
    base = BASE_DIR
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
        f"{('top-' + str(cfg.max_holdings) + ' (concentrated)') if cfg.max_holdings else 'top 20%'}, "
        f"{f'{cfg.target_vol:.0%} vol target' if cfg.target_vol else 'no volatility overlay'}; "
        f"monthly rebalance; {cost_tier}-cap costs; net of costs.",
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



def run_live_trade(universe_label="extended", broker="paper", execute=False,
                   allow_live=False, max_holdings=None):
    """One execution cycle: strategy targets -> risk-checked orders. Paper by
    default; dry-run unless --execute; real broker gated behind confirmation.
    """
    logger.info("=" * 60)
    logger.info(f"STEP: LIVE TRADE CYCLE ({broker}, {universe_label})")
    logger.info("=" * 60)

    base = BASE_DIR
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
    base = BASE_DIR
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

    import yfinance as yf

    from src.broker_adapter import (
        BrokerCredentials,
        Exchange,
        Order,
        OrderSide,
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
    current_positions = dict.fromkeys(symbols, 0)
    entry_prices = dict.fromkeys(symbols, 0.0)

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
                    except Exception:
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
            except Exception:
                pass

    logger.info(f"Final Portfolio Value: Rs {final_value:,.2f}")
    logger.info(f"Total Return: {(final_value / capital - 1)*100:.2f}%")
    logger.info(f"Total Trades: {len(broker.trade_history)}")
    logger.info(f"Orders Placed: {len(broker.orders)}")
    logger.info("=" * 60)



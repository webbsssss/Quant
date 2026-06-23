"""
Backtesting framework.
"""

import pandas as pd
import numpy as np
import logging
from datetime import datetime
from typing import Dict, Optional

from .execution_costs import MarketImpactModel, regulatory_cost_breakdown
from .position_sizing import (
    BaseSizer, EqualWeightSizer, PositionRequest
)
from .risk_overlay import (
    RiskOverlay, RiskContext
)

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class BacktestEngine:
    def __init__(
        self,
        initial_capital: float = 1_000_000,
        commission: float = 0.0005,
        slippage: float = 0.0001,
        stop_loss_pct: float = 0.03,
        take_profit_pct: float = 0.06,
        # --- Phase 3: pluggable cost / sizing / risk ---
        cost_model: Optional[MarketImpactModel] = None,
        sizer: Optional[BaseSizer] = None,
        risk_overlay: Optional[RiskOverlay] = None,
        adv_data: Optional[Dict[str, float]] = None,
        vol_data: Optional[Dict[str, float]] = None,
        atr_data: Optional[Dict[str, float]] = None,
    ):
        """
        Initialize backtesting engine.

        Parameters:
        - initial_capital: Starting capital in INR
        - commission: Commission rate as fraction of trade value (0.0005 = 0.05%)
        - slippage: Slippage rate as fraction of trade value (0.0001 = 0.01%)
        - stop_loss_pct: Default stop-loss percentage (0.03 = 3%)
        - take_profit_pct: Default take-profit percentage (0.06 = 6%)

        Phase 3 (opt-in):
        - cost_model: MarketImpactModel for realistic spread + impact costs.
        - sizer:      position sizing algorithm (Kelly, vol-target, ATR, etc.).
        - risk_overlay: portfolio-level guards (sector limit, circuit breaker,
                        drawdown deleveraging).
        - adv_data:   symbol -> average daily traded value (INR) for impact calc.
        - vol_data:   symbol -> annualised volatility (for vol-target sizer).
        - atr_data:   symbol -> current ATR (for ATR sizer and stop-loss).
        """
        self.initial_capital = initial_capital

        # Load from config if available
        try:
            from . import config
            self.commission = getattr(config, "COMMISSION_RATE", commission)
            self.slippage = getattr(config, "SLIPPAGE_RATE", slippage)
            self.stt_rate = getattr(config, "STT_RATE", 0.001)
            self.exchange_txn_rate = getattr(config, "EXCHANGE_TXN_RATE", 0.0000345)
            self.sebi_turnover_rate = getattr(config, "SEBI_TURNOVER_RATE", 0.000001)
            self.gst_rate = getattr(config, "GST_RATE", 0.18)
            self.max_position_size = getattr(config, "MAX_POSITION_SIZE", 0.10)
            self.max_portfolio_exposure = getattr(config, "MAX_PORTFOLIO_EXPOSURE", 0.95)
            # Annual risk-free rate used in Sharpe / Sortino calculations.
            # India 10Y govt bond yield ~6.5% is a reasonable default.
            self.risk_free_rate = getattr(config, "RISK_FREE_RATE", 0.065)
        except Exception:
            self.commission = commission
            self.slippage = slippage
            self.stt_rate = 0.001
            self.exchange_txn_rate = 0.0000345
            self.sebi_turnover_rate = 0.000001
            self.gst_rate = 0.18
            self.max_position_size = 0.10
            self.max_portfolio_exposure = 0.95
            self.risk_free_rate = 0.065

        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct

        # --- Phase 3: pluggable modules ---
        self.cost_model = cost_model
        self.sizer = sizer if sizer is not None else EqualWeightSizer(
            max_weight=self.max_position_size,
            max_portfolio_exposure=self.max_portfolio_exposure,
        )
        self.risk_overlay = risk_overlay
        self.adv_data = adv_data or {}
        self.vol_data = vol_data or {}
        self.atr_data = atr_data or {}

        # Portfolio tracking
        self.capital = initial_capital
        self.positions = {}       # symbol -> quantity
        self.active_sl = {}       # symbol -> stop-loss price
        self.active_tp = {}       # symbol -> take-profit price
        self.entry_prices = {}    # symbol -> entry price
        self.round_trip_friction_pct = {} # symbol -> friction pct
        self.portfolio_value = []
        self.trades = []          # List of executed trades
        self.equity_curve = []    # Daily portfolio value
        self.peak_value = initial_capital      # for drawdown deleveraging
        self.day_start_value = initial_capital # for circuit breaker

    def reset(self):
        """Reset the backtest engine to initial state."""
        self.capital = self.initial_capital
        self.positions = {}
        self.active_sl = {}
        self.active_tp = {}
        self.entry_prices = {}
        self.round_trip_friction_pct = {}
        self.portfolio_value = []
        self.trades = []
        self.equity_curve = []
        self.peak_value = self.initial_capital
        self.day_start_value = self.initial_capital

    def generate_signals(self, predictions_df, threshold=0.0, price_df=None):
        """
        Generate trading signals from model predictions.

        Parameters:
        - predictions_df: DataFrame with columns ['symbol', 'date', 'prediction', ...]
        - threshold: Minimum prediction magnitude to generate a signal
        - price_df: Optional OHLCV DataFrame with 'RSI' column for confirmation filter

        Returns:
        - signals_df: DataFrame with signals for each symbol/date
        """
        signals = predictions_df.copy()

        # For return predictions: positive = long, negative = short
        signals['signal'] = 0
        signals.loc[signals['prediction'] > threshold, 'signal'] = 1   # Long
        signals.loc[signals['prediction'] < -threshold, 'signal'] = -1  # Short

        # RSI confirmation filter: only long when RSI < 50 (below neutral),
        # only short when RSI > 50 (above neutral). Relaxed to allow more setups.
        if price_df is not None and 'RSI' in price_df.columns:
            idx = signals.index
            rsi = price_df['RSI'].reindex(idx)
            long_mask = (signals['signal'] == 1) & (rsi >= 50)
            signals.loc[long_mask, 'signal'] = 0
            short_mask = (signals['signal'] == -1) & (rsi <= 50)
            signals.loc[short_mask, 'signal'] = 0

        return signals

    def calculate_indian_transaction_costs(self, quantity, price):
        """
        Calculate realistic Indian stock market transaction costs:
        - Brokerage (commission rate)
        - STT (Securities Transaction Tax) - 0.1% for delivery trades
        - Exchange Transaction Charges - 0.00345%
        - Stamp Duty - 0.015% on BUY side only
        - SEBI Turnover Fee - 0.0001%
        - GST - 18% on (Brokerage + Exchange Txn charges + SEBI turnover fee)
        """
        trade_value = abs(quantity) * price
        is_buy = quantity > 0
        
        brokerage = trade_value * self.commission
        stt = trade_value * self.stt_rate
        exchange_txn = trade_value * self.exchange_txn_rate
        sebi_turnover = trade_value * self.sebi_turnover_rate
        
        # Stamp duty is 0.015% on BUY only for delivery
        stamp_duty = trade_value * 0.00015 if is_buy else 0.0
        
        # GST is 18% on (brokerage + exchange_txn + sebi_turnover)
        gst = self.gst_rate * (brokerage + exchange_txn + sebi_turnover)
        
        total_costs = brokerage + stt + exchange_txn + sebi_turnover + stamp_duty + gst
        
        return {
            'brokerage': brokerage,
            'stt': stt,
            'exchange_txn': exchange_txn,
            'sebi_turnover': sebi_turnover,
            'stamp_duty': stamp_duty,
            'gst': gst,
            'total_cost': total_costs
        }

    def execute_trade(self, symbol, quantity, price, date, trade_type='OPEN', sl=None, tp=None):
        """
        Execute a trade and record it.

        If `self.cost_model` is set (Phase 3), uses spread + market-impact
        slippage instead of flat `self.slippage`. Regulatory costs come from
        `self.cost_model.segment` rather than hard-coded delivery rates.
        """
        if quantity == 0:
            return

        # Calculate trade value (at theoretical price)
        trade_value = abs(quantity) * price
        is_buy = quantity > 0

        # --- Phase 3 cost model path ---
        if self.cost_model is not None:
            adv = self.adv_data.get(symbol, 0.0)
            impact_bps = self.cost_model.estimate_cost_bps(trade_value, adv)
            slippage_pct = impact_bps / 10_000.0
            slippage_cost = trade_value * slippage_pct
            # Regulatory costs via the segment-aware helper, itemised so the
            # per-component fee totals in the metrics stay accurate.
            breakdown = regulatory_cost_breakdown(
                trade_value,
                self.cost_model.brokerage_rate,
                is_buy,
                self.cost_model.segment,
            )
            total_fee_cost = breakdown['total']
            costs = {
                'brokerage': breakdown['brokerage'],
                'stt': breakdown['stt'],
                'exchange_txn': breakdown['exchange_txn'],
                'sebi_turnover': breakdown['sebi_fee'],
                'stamp_duty': breakdown['stamp_duty'],
                'gst': breakdown['gst'],
                'total_cost': total_fee_cost,
            }
        else:
            # --- Legacy flat-rate path ---
            costs = self.calculate_indian_transaction_costs(quantity, price)
            total_fee_cost = costs['total_cost']
            slippage_pct = self.slippage
            slippage_cost = trade_value * slippage_pct

        # Total transaction cost (fees + slippage)
        total_cost = total_fee_cost + slippage_cost

        # Actual execution price (affected by slippage)
        if quantity > 0:  # Buying
            execution_price = price * (1 + slippage_pct)
        else:  # Selling
            execution_price = price * (1 - slippage_pct)

        # Calculate actual trade value with execution price
        actual_trade_value = abs(quantity) * execution_price

        # Update capital
        if quantity > 0:  # Buying: outflow of actual trade value + fees
            self.capital -= (actual_trade_value + total_fee_cost)
        else:  # Selling: inflow of actual trade value - fees
            self.capital += (actual_trade_value - total_fee_cost)

        # Update position
        if symbol not in self.positions:
            self.positions[symbol] = 0
        self.positions[symbol] += quantity

        # Update active SL/TP
        if trade_type.startswith('OPEN'):
            self.active_sl[symbol] = sl
            self.active_tp[symbol] = tp
            self.entry_prices[symbol] = price
            # Estimate round-trip friction
            single_way_cost_pct = total_cost / actual_trade_value if actual_trade_value > 0 else 0.002
            self.round_trip_friction_pct[symbol] = max(0.005, 2 * single_way_cost_pct)
        elif self.positions[symbol] == 0:
            self.active_sl[symbol] = None
            self.active_tp[symbol] = None
            self.entry_prices[symbol] = None
            self.round_trip_friction_pct[symbol] = None

        # Record trade
        trade_record = {
            'date': date,
            'symbol': symbol,
            'quantity': quantity,
            'price': price,
            'execution_price': execution_price,
            'trade_value': actual_trade_value,
            'commission': costs['brokerage'],
            'stt': costs['stt'],
            'exchange_txn': costs['exchange_txn'],
            'sebi_turnover': costs['sebi_turnover'],
            'stamp_duty': costs['stamp_duty'],
            'gst': costs['gst'],
            'slippage': slippage_cost,
            'total_cost': total_cost,
            'trade_type': trade_type,
            'capital_after': self.capital,
            'stop_loss': sl,
            'target_price': tp
        }

        self.trades.append(trade_record)
        logger.debug(f"Executed trade: {trade_record}")

    def calculate_portfolio_value(self, current_prices):
        """
        Calculate current portfolio value.
        """
        positions_value = 0
        for symbol, quantity in self.positions.items():
            if symbol in current_prices:
                positions_value += quantity * current_prices[symbol]
        return self.capital + positions_value

    def run_backtest(self, data_dict, signals_dict, initial_weights=None):
        """
        Run portfolio backtest with SL/TP and rebalancing.
        """
        logger.info("Starting upgraded backtest...")
        self.reset()

        # Get all unique dates across all symbols
        all_dates = set()
        for df in data_dict.values():
            all_dates.update(df.index)
        all_dates = sorted(list(all_dates))

        # Signals are derived from a bar's close (technical indicators and
        # model predictions both read Close[t]). We therefore cannot also
        # trade on bar t's close - that would be acting on information that
        # only exists after the bar has finished. Lag every signal frame by
        # one bar so a decision formed at the close of t-1 is executed at the
        # open of t, and fill those trades at the open below.
        lagged_signals = {}
        for sym, sdf in signals_dict.items():
            shifted = sdf.shift(1)
            if 'signal' in shifted.columns:
                shifted['signal'] = shifted['signal'].fillna(0)
            lagged_signals[sym] = shifted
        signals_dict = lagged_signals

        # Initialize portfolio if weights provided
        if initial_weights:
            for symbol, weight in initial_weights.items():
                if symbol in data_dict and len(data_dict[symbol]) > 0:
                    first_date = data_dict[symbol].index[0]
                    first_price = data_dict[symbol].loc[first_date, 'Close']
                    target_value = self.capital * weight
                    quantity = int(target_value / first_price)
                    if quantity != 0:
                        # Calculate default SL/TP
                        sl = first_price * (1 - self.stop_loss_pct)
                        tp = first_price * (1 + self.take_profit_pct)
                        self.execute_trade(symbol, quantity, first_price, first_date, 'OPEN', sl=sl, tp=tp)

        # Iterate through each date
        for date in all_dates:
            # 1. Get current prices for all available symbols
            current_prices = {}
            for symbol, df in data_dict.items():
                if date in df.index:
                    current_prices[symbol] = df.loc[date, 'Close']

            # Execution prices for signal-driven entries/exits. Signals were
            # formed at the previous close and are filled at this bar's open.
            # Fall back to the close only if an open is unavailable.
            exec_prices = {}
            for symbol, df in data_dict.items():
                if date in df.index:
                    bar = df.loc[date]
                    exec_prices[symbol] = bar['Open'] if 'Open' in df.columns else bar['Close']

            # 2. Check Stop-Loss & Take-Profit Exits FIRST
            for symbol in list(self.positions.keys()):
                quantity = self.positions[symbol]
                if quantity == 0:
                    continue

                if symbol in data_dict and date in data_dict[symbol].index:
                    bar = data_dict[symbol].loc[date]
                    open_price = bar['Open']
                    high_price = bar['High']
                    low_price = bar['Low']

                    sl = self.active_sl.get(symbol, None)
                    tp = self.active_tp.get(symbol, None)
                    entry_p = self.entry_prices.get(symbol, None)
                    rt_friction = self.round_trip_friction_pct.get(symbol, 0.005)

                    # Update trailing stop to breakeven if price moves in our favor by 2 * friction
                    if quantity > 0 and entry_p is not None:
                        if high_price >= entry_p * (1 + 2 * rt_friction):
                            breakeven_sl = entry_p * (1 + rt_friction)
                            if sl is None or sl < breakeven_sl:
                                self.active_sl[symbol] = breakeven_sl
                                sl = breakeven_sl
                                logger.info(f"[{date}] Trailing stop-loss moved to breakeven ({sl:.2f}) for {symbol} (entry: {entry_p:.2f})")

                    sl_hit = False
                    tp_hit = False
                    sl_exit_price = sl
                    tp_exit_price = tp
                    
                    if quantity > 0:  # Long position
                        if sl is not None and low_price <= sl:
                            sl_hit = True
                            if open_price < sl:
                                sl_exit_price = open_price
                        if tp is not None and high_price >= tp:
                            tp_hit = True
                            if open_price > tp:
                                tp_exit_price = open_price
                                
                        if sl_hit and tp_hit:
                            # Conservative: assume SL hit first
                            self.execute_trade(symbol, -quantity, sl_exit_price, date, 'CLOSE_SL')
                        elif sl_hit:
                            self.execute_trade(symbol, -quantity, sl_exit_price, date, 'CLOSE_SL')
                        elif tp_hit:
                            self.execute_trade(symbol, -quantity, tp_exit_price, date, 'CLOSE_TP')
                            
                    elif quantity < 0:  # Short position
                        if sl is not None and high_price >= sl:
                            sl_hit = True
                            if open_price > sl:
                                sl_exit_price = open_price
                        if tp is not None and low_price <= tp:
                            tp_hit = True
                            if open_price < tp:
                                tp_exit_price = open_price
                                
                        if sl_hit and tp_hit:
                            # Conservative: assume SL hit first
                            self.execute_trade(symbol, -quantity, sl_exit_price, date, 'CLOSE_SL')
                        elif sl_hit:
                            self.execute_trade(symbol, -quantity, sl_exit_price, date, 'CLOSE_SL')
                        elif tp_hit:
                            self.execute_trade(symbol, -quantity, tp_exit_price, date, 'CLOSE_TP')

            # Update prices after exits
            current_prices = {}
            for symbol, df in data_dict.items():
                if date in df.index:
                    current_prices[symbol] = df.loc[date, 'Close']

            # Calculate and record portfolio value
            portfolio_value = self.calculate_portfolio_value(current_prices)
            self.equity_curve.append({
                'date': date,
                'portfolio_value': portfolio_value,
                'cash': self.capital,
                'positions_value': portfolio_value - self.capital
            })

            # --- Phase 3: track peak & day-start for risk overlay ---
            if portfolio_value > self.peak_value:
                self.peak_value = portfolio_value
            # Simple day-start tracking: set once at beginning of each bar.
            # (In a real intraday engine this would be updated at market open.)
            if len(self.equity_curve) == 1 or (
                len(self.equity_curve) > 1 and
                self.equity_curve[-2]['date'] != date
            ):
                self.day_start_value = portfolio_value

            # 3. Process Signals & Rebalance Portfolio
            # Only trade when the signal CHANGES (0->1, 1->0, 1->-1, etc.)
            # to avoid daily rebalancing friction.
            active_signals = {}
            for symbol, signals_df in signals_dict.items():
                if date in signals_df.index and symbol in current_prices:
                    sig = signals_df.loc[date].get('signal', 0)
                    prev_date_idx = signals_df.index.get_loc(date) - 1
                    if prev_date_idx >= 0:
                        prev_sig = signals_df.iloc[prev_date_idx].get('signal', 0)
                    else:
                        prev_sig = 0
                    if sig != prev_sig:
                        active_signals[symbol] = sig

            # Close any position that has a reverse signal
            for symbol in list(self.positions.keys()):
                quantity = self.positions[symbol]
                if quantity == 0:
                    continue
                if symbol in active_signals:
                    sig = active_signals[symbol]
                    if np.sign(quantity) != np.sign(sig):
                        # Reverse signal: Close current position first
                        self.execute_trade(symbol, -quantity, exec_prices.get(symbol, current_prices[symbol]), date, 'CLOSE')

            # Re-fetch positions after closures
            active_positions = {sym: qty for sym, qty in self.positions.items() if qty != 0}

            # Determine desired portfolio candidates
            desired_symbols = set(active_positions.keys()).union(set(active_signals.keys()))
            # Remove symbols where signals are 0 or explicitly closed
            desired_symbols = {sym for sym in desired_symbols if sym in current_prices}

            N_active = len(desired_symbols)
            if N_active > 0:
                # Compute existing exposure (sum of abs position values).
                existing_exposure = sum(
                    abs(self.positions.get(s, 0) * current_prices.get(s, 0))
                    for s in self.positions
                ) / portfolio_value if portfolio_value > 0 else 0.0

                for symbol in desired_symbols:
                    current_price = exec_prices.get(symbol, current_prices[symbol])
                    current_position = self.positions.get(symbol, 0)

                    # Determine signal/direction
                    if symbol in active_signals:
                        direction = np.sign(active_signals[symbol])
                    else:
                        direction = np.sign(current_position)

                    # --- Phase 3: use pluggable sizer ---
                    req = PositionRequest(
                        symbol=symbol,
                        price=current_price,
                        signal_strength=1.0,  # binary signal for now
                        volatility_ann=self.vol_data.get(symbol, 0.25),
                        atr=self.atr_data.get(symbol, current_price * 0.02),
                        adv_value=self.adv_data.get(symbol, 0.0),
                    )
                    target_weight = self.sizer.size(
                        req, portfolio_value, existing_exposure, n_active=N_active
                    ) if hasattr(self.sizer.size, '__code__') and 'n_active' in self.sizer.size.__code__.co_varnames else self.sizer.size(req, portfolio_value, existing_exposure)

                    target_value = portfolio_value * target_weight
                    target_qty = int(target_value / current_price) * int(direction)

                    trade_quantity = target_qty - current_position

                    if trade_quantity != 0:
                        if current_position == 0:
                            # Opening a new position - apply risk overlay checks.
                            if self.risk_overlay is not None:
                                pos_values = {
                                    s: self.positions.get(s, 0) * current_prices.get(s, 0)
                                    for s in self.positions if self.positions.get(s, 0) != 0
                                }
                                ctx = RiskContext(
                                    portfolio_value=portfolio_value,
                                    peak_portfolio_value=self.peak_value,
                                    day_start_value=self.day_start_value,
                                    cash=self.capital,
                                    positions=pos_values,
                                    symbol=symbol,
                                    proposed_trade_value=abs(trade_quantity * current_price),
                                    is_opening=True,
                                )
                                result = self.risk_overlay.check(ctx, current_date=date)
                                if not result.allowed:
                                    logger.debug(
                                        f"[{date}] Risk overlay blocked {symbol}: {result.reason}"
                                    )
                                    continue
                                # Apply drawdown deleveraging multiplier if present.
                                if result.adjusted_weight is not None and result.adjusted_weight < 1.0:
                                    target_weight *= result.adjusted_weight
                                    target_value = portfolio_value * target_weight
                                    target_qty = int(target_value / current_price) * int(direction)
                                    trade_quantity = target_qty - current_position
                                    if trade_quantity == 0:
                                        continue

                            # Check if signal has SL/TP, else calculate from percentages
                            sig_row = signals_dict[symbol].loc[date]
                            sl = sig_row.get('stop_loss', None)
                            tp = sig_row.get('target_price', None)

                            if pd.isna(sl) or sl is None:
                                sl = current_price * (1 - self.stop_loss_pct) if direction > 0 else current_price * (1 + self.stop_loss_pct)
                            if pd.isna(tp) or tp is None:
                                tp = current_price * (1 + self.take_profit_pct) if direction > 0 else current_price * (1 - self.take_profit_pct)

                            self.execute_trade(symbol, trade_quantity, current_price, date, 'OPEN', sl=sl, tp=tp)
                        else:
                            # Adjusting position size
                            self.execute_trade(symbol, trade_quantity, current_price, date, 'RESIZE')

        # Close all remaining positions at the end of the backtest
        final_date = all_dates[-1] if all_dates else datetime.now().date()
        for symbol, quantity in list(self.positions.items()):
            if quantity != 0 and symbol in data_dict and final_date in data_dict[symbol].index:
                final_price = data_dict[symbol].loc[final_date, 'Close']
                self.execute_trade(symbol, -quantity, final_price, final_date, 'CLOSE')

        logger.info("Backtest completed.")
        return self.calculate_performance_metrics()

    def calculate_performance_metrics(self):
        """
        Calculate performance metrics from backtest results.
        """
        if len(self.equity_curve) == 0:
            logger.warning("No equity curve data available")
            return {}

        equity_df = pd.DataFrame(self.equity_curve)
        equity_df.set_index('date', inplace=True)

        equity_df['returns'] = equity_df['portfolio_value'].pct_change()
        returns = equity_df['returns'].dropna()

        if len(returns) == 0:
            logger.warning("No returns data available")
            return {}

        total_return = (equity_df['portfolio_value'].iloc[-1] / self.initial_capital) - 1
        annualized_return = (1 + total_return) ** (252 / len(returns)) - 1 if len(returns) > 0 else 0

        volatility = returns.std() * np.sqrt(252)

        # Sharpe / Sortino must use EXCESS return over the risk-free rate.
        # India 10Y govt yield ~6.5% - a "Sharpe 1.0" strategy returning 10%
        # actually has true Sharpe ~0.3 once you subtract the risk-free rate.
        excess_return = annualized_return - self.risk_free_rate
        sharpe_ratio = excess_return / volatility if volatility > 0 else 0.0

        downside_returns = returns[returns < 0]
        downside_deviation = downside_returns.std() * np.sqrt(252) if len(downside_returns) > 0 else 0
        sortino_ratio = excess_return / downside_deviation if downside_deviation > 0 else 0.0

        rolling_max = equity_df['portfolio_value'].expanding().max()
        drawdown = (equity_df['portfolio_value'] - rolling_max) / rolling_max
        max_drawdown = drawdown.min()

        calmar_ratio = annualized_return / abs(max_drawdown) if max_drawdown != 0 else 0

        round_trips = self._pair_round_trip_trades()
        if round_trips:
            gross_profits = sum(rt['pnl'] for rt in round_trips if rt['pnl'] > 0)
            gross_losses = abs(sum(rt['pnl'] for rt in round_trips if rt['pnl'] < 0))
            winning_count = sum(1 for rt in round_trips if rt['pnl'] > 0)
            win_rate = winning_count / len(round_trips)
            profit_factor = gross_profits / gross_losses if gross_losses > 0 else float('inf')
        else:
            win_rate = 0.0
            profit_factor = 0.0

        avg_win = np.mean([rt['pnl'] for rt in round_trips if rt['pnl'] > 0]) if round_trips and any(rt['pnl'] > 0 for rt in round_trips) else 0
        avg_loss = abs(np.mean([rt['pnl'] for rt in round_trips if rt['pnl'] < 0])) if round_trips and any(rt['pnl'] < 0 for rt in round_trips) else 0
        expectancy = (win_rate * avg_win) - ((1 - win_rate) * avg_loss) if round_trips else 0

        # Total transaction costs paid
        total_brokerage = sum(t.get('commission', 0) for t in self.trades)
        total_stt = sum(t.get('stt', 0) for t in self.trades)
        total_gst = sum(t.get('gst', 0) for t in self.trades)
        total_exchange_txn = sum(t.get('exchange_txn', 0) for t in self.trades)
        total_stamp_duty = sum(t.get('stamp_duty', 0) for t in self.trades)
        total_slippage = sum(t.get('slippage', 0) for t in self.trades)
        # Total fees = every per-trade cost except slippage. Derived from
        # total_cost so it stays correct regardless of which cost path
        # (flat-rate vs market-impact) populated the per-component fields.
        total_fees = sum(
            t.get('total_cost', 0) - t.get('slippage', 0) for t in self.trades
        )

        metrics = {
            'initial_capital': self.initial_capital,
            'final_portfolio_value': equity_df['portfolio_value'].iloc[-1],
            'total_return': total_return,
            'annualized_return': annualized_return,
            'volatility': volatility,
            'risk_free_rate': self.risk_free_rate,
            'excess_return': excess_return,
            'sharpe_ratio': sharpe_ratio,
            'sortino_ratio': sortino_ratio,
            'max_drawdown': max_drawdown,
            'calmar_ratio': calmar_ratio,
            'win_rate': win_rate,
            'profit_factor': profit_factor,
            'expectancy': expectancy,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'total_trades': len(self.trades),
            'round_trips': len(round_trips),
            'total_brokerage': total_brokerage,
            'total_stt': total_stt,
            'total_gst': total_gst,
            'total_exchange_txn': total_exchange_txn,
            'total_stamp_duty': total_stamp_duty,
            'total_slippage': total_slippage,
            'total_fees': total_fees,
            'equity_curve': equity_df
        }

        return metrics

    def _pair_round_trip_trades(self):
        """Pair OPEN/CLOSE trades into round trips and calculate per-trade P&L."""
        if not self.trades:
            return []

        open_positions = {}
        round_trips = []

        for trade in self.trades:
            symbol = trade['symbol']
            qty = trade['quantity']
            price = trade['execution_price']

            if symbol not in open_positions:
                open_positions[symbol] = []

            if trade['trade_type'].startswith('OPEN'):
                open_positions[symbol].append({
                    'quantity': qty,
                    'price': price,
                    'date': trade['date'],
                    'cost': trade['total_cost']
                })
            elif trade['trade_type'].startswith('CLOSE') and open_positions[symbol]:
                remaining_close = abs(qty)
                close_price = price
                close_cost = trade['total_cost']

                while remaining_close > 0 and open_positions[symbol]:
                    opener = open_positions[symbol][0]
                    matched = min(remaining_close, abs(opener['quantity']))

                    if opener['quantity'] > 0:  # was a long
                        pnl = (close_price - opener['price']) * matched
                    else:  # was a short
                        pnl = (opener['price'] - close_price) * matched

                    # allocate costs proportionally
                    proportional_open_cost = opener['cost'] * (matched / abs(opener['quantity']))
                    proportional_close_cost = close_cost * (matched / abs(qty))
                    pnl -= (proportional_open_cost + proportional_close_cost)

                    round_trips.append({
                        'symbol': symbol,
                        'entry_date': opener['date'],
                        'exit_date': trade['date'],
                        'entry_price': opener['price'],
                        'exit_price': close_price,
                        'quantity': matched,
                        'direction': 'LONG' if opener['quantity'] > 0 else 'SHORT',
                        'pnl': pnl,
                        'return_pct': pnl / (opener['price'] * matched) if opener['price'] * matched != 0 else 0
                    })

                    remaining_close -= matched
                    opener_remaining = abs(opener['quantity']) - matched
                    if opener_remaining <= 0:
                        open_positions[symbol].pop(0)
                    else:
                        opener['quantity'] = opener_remaining * np.sign(opener['quantity'])

        return round_trips

    def plot_results(self, save_path=None):
        """
        Plot backtest results (requires matplotlib).
        """
        try:
            import matplotlib.pyplot as plt

            if len(self.equity_curve) == 0:
                logger.warning("No equity curve data to plot")
                return

            equity_df = pd.DataFrame(self.equity_curve)
            equity_df.set_index('date', inplace=True)

            fig, axes = plt.subplots(2, 2, figsize=(15, 10))

            # Portfolio value over time
            axes[0, 0].plot(equity_df.index, equity_df['portfolio_value'])
            axes[0, 0].set_title('Portfolio Value Over Time')
            axes[0, 0].set_ylabel('Portfolio Value (INR)')
            axes[0, 0].grid(True)

            # Daily returns
            equity_df['returns'] = equity_df['portfolio_value'].pct_change()
            axes[0, 1].plot(equity_df.index, equity_df['returns'])
            axes[0, 1].set_title('Daily Returns')
            axes[0, 1].set_ylabel('Daily Return')
            axes[0, 1].grid(True)

            # Drawdown
            rolling_max = equity_df['portfolio_value'].expanding().max()
            drawdown = (equity_df['portfolio_value'] - rolling_max) / rolling_max
            axes[1, 0].fill_between(equity_df.index, drawdown, 0, alpha=0.3, color='red')
            axes[1, 0].set_title('Drawdown')
            axes[1, 0].set_ylabel('Drawdown')
            axes[1, 0].grid(True)

            # Portfolio composition
            axes[1, 1].plot(equity_df.index, equity_df['cash'], label='Cash')
            axes[1, 1].plot(equity_df.index, equity_df['positions_value'], label='Positions')
            axes[1, 1].set_title('Portfolio Composition')
            axes[1, 1].set_ylabel('Value (INR)')
            axes[1, 1].legend()
            axes[1, 1].grid(True)

            plt.tight_layout()

            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Plot saved to {save_path}")
            else:
                plt.show()

        except ImportError:
            logger.warning("Matplotlib not available for plotting")

def run_simple_backtest(symbol_data, predictions, initial_capital=1000000):
    """
     to run a simple backtest.
    """
    engine = BacktestEngine(initial_capital=initial_capital)

    signals_dict = {}
    for symbol, pred_df in predictions.items():
        if symbol in symbol_data:
            signals_df = engine.generate_signals(pred_df)
            signals_dict[symbol] = signals_df

    metrics = engine.run_backtest(symbol_data, signals_dict)
    return metrics, engine

if __name__ == "__main__":
    logger.info("Backtesting framework ready for use.")

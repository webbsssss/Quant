# Indian Stock Market Quantitative Trading System

A systematic, cross-sectional equity strategy for the Indian market built on free
data, with a strong emphasis on **leakage-free evaluation** (walk-forward with
embargo, next-bar-open fills, realistic costs) and **honest reporting** (Deflated
Sharpe, Probability of Backtest Overfitting, survivorship-bias bounding) rather
than headline returns.

> For a one-page architecture overview, headline results, definitions, and the
> reproduction commands, see **[`docs/PROJECT_OVERVIEW.md`](docs/PROJECT_OVERVIEW.md)**.

> **Out-of-sample validation (December 2026):** on 2009-2018 and July-December 2026 data the
> mid/small-cap strategy kept its lower volatility and drawdown but did not beat an
> equal-weight holding of the same stocks, and its 12% volatility target lowered returns, so
> that target is now off by default for mid/small caps. See
> **[`docs/VALIDATION_2026_12.md`](docs/VALIDATION_2026_12.md)**.

## Quick Start - set up and reproduce

```bash
# 1. Environment
python -m venv venv && . venv/Scripts/activate    # (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt

# 2. Collect free data (yfinance) for the universes in src/config.py
python main.py --collect-data --symbols RELIANCE,TCS,HDFCBANK,INFY,ICICIBANK
#   (the extended/midcap universes are collected via the helper in the docs)

# 3. Run the test suite (acts as a self-check)
python -m pytest tests/ -q

# 4. Reproduce the headline evidence (writes data/results/EVIDENCE_*.md + tearsheet).
#    Mid/small caps run without the volatility overlay since Dec 2026; add
#    --evidence-target-vol 0.12 to reproduce the committed June 2026 files.
python main.py --evidence-pack --evidence-universe midsmall --start-date 2019-01-01 --end-date 2026-06-01

# 5. Bound the survivorship bias on the midcap result
python main.py --survivorship --start-date 2019-01-01 --end-date 2026-06-01

# 5b. Validation/research diagnostics (in-house, leakage-free)
python main.py --capacity  --capacity-universe  midsmall --start-date 2019-01-01 --end-date 2026-06-01
python main.py --factor-ic --factor-ic-universe midsmall --start-date 2019-01-01 --end-date 2026-06-01

# 6. Paper trading workflow (dry-run by default; real broker is gated)
python main.py --deposit 500000 --live-trade --trade-universe midsmall
python main.py --live-trade --trade-universe midsmall --execute
python main.py --profit-report --trade-universe midsmall

# 7. Launch a UI: research dashboard (reads the artifacts above) or the live cockpit
python main.py --dashboard                 # research: evidence, validation, live status
python main.py --cockpit                   # cockpit: quotes, targets, rebalance, treasury, risk
```

All evaluation is deterministic given the cached price data in `data/`. Results,
charts, and the forward signal log land in `data/results/` and `data/live/`.

## Overview

This project implements a complete quantitative trading workflow for Indian equities, including:
- Data collection from NSE/BSE and macro-economic sources
- Feature engineering with technical indicators and macro-economic features
- Machine learning models for return prediction and market regime classification
- Backtesting framework for strategy evaluation
- Performance metrics focused on win rate maximization

The system is designed for research and experimentation, with foundations for live deployment.

## Project Structure

```
quant_trading_system/
├── data/                 # Collected and processed data (gitignored caches)
│   ├── stocks/           # Individual stock OHLCV
│   ├── macro/            # Macro indicators, NIFTY index, sector indices, FII/DII
│   ├── features/         # Engineered features
│   ├── fundamentals/     # Fundamental snapshots
│   ├── sentiment/        # Point-in-time news sentiment store
│   ├── universe/         # Constituent history + sector maps
│   ├── results/          # Evidence packs, tearsheets, benchmark reports
│   └── live/             # Forward signal log, paper state, ledger per universe
├── models/               # Trained ML models and scalers
├── src/
│   ├── backtesting.py          # Backtest engine, next-open fills, metrics
│   ├── benchmark.py            # Benchmarks, Deflated Sharpe, PBO (CSCV)
│   ├── broker_adapter.py       # Broker interface (paper + Zerodha + Dhan)
│   ├── config.py               # Universes and global constants
│   ├── cross_sectional.py      # Cross-sectional factor strategy
│   ├── dashboard_data.py       # Data access layer for the dashboard
│   ├── data_collection.py      # yfinance / macro fetchers
│   ├── execution_costs.py      # Market-impact + Indian regulatory costs
│   ├── execution_engine.py     # Order generation with safety gates
│   ├── factors.py              # Factor exposures and residual returns
│   ├── feature_engineering.py  # Technical + macro feature engineering
│   ├── fundamentals.py         # Fundamental fetching and scoring
│   ├── indicators.py           # Indicator primitives
│   ├── live_tracker.py         # Forward out-of-sample signal log
│   ├── ml_models.py            # Model training and prediction
│   ├── momentum_signals.py     # Rule-based momentum signals
│   ├── news_sentiment.py       # News fetch + sentiment scoring (lexicon/finbert/llm)
│   ├── ai_provider.py          # Multi-provider LLM routing with fallback (REST)
│   ├── claim_validator.py      # Cross-checks LLM claims vs computed values
│   ├── position_sizing.py      # Kelly / vol-target / ATR sizers
│   ├── risk_overlay.py         # Kill-switch, circuit breakers, drawdown mgmt
│   ├── survivorship.py         # Survivorship-bias bounding
│   ├── robustness.py           # Bootstrap CIs + White's Reality Check
│   ├── capacity.py             # AUM/liquidity capacity sweep (--capacity)
│   ├── factor_ic.py            # Factor IC / IR / quantile-spread / decay (--factor-ic)
│   ├── pit_universe.py         # Point-in-time index membership (survivorship)
│   ├── meta_labeling.py        # Walk-forward meta-labeling sizing overlay
│   ├── triple_barrier.py       # Triple-barrier labels (pt/sl/time, vol-scaled)
│   ├── tearsheet.py            # Charts and stability tables
│   ├── trade_logger.py         # Trade audit logging
│   ├── treasury.py             # Capital ledger and profit accounting
│   └── walk_forward.py         # Walk-forward cross-validation engine
├── tests/                # Unit tests
├── docs/PROJECT_OVERVIEW.md    # Architecture, results, definitions
├── main.py               # CLI entry point for the full pipeline
├── dashboard_app.py      # Streamlit research dashboard (entry point)
├── control_center.py     # Streamlit live cockpit (entry point)
├── dashboard.py          # Back-compat shim -> runs dashboard_app.py
├── requirements.txt
└── README.md
```

## Key Features

### 1. Data Foundation
- **Macro-Economic Indicators**: 70+ indicators including GDP, CPI, Repo Rate, etc.
- **Market Data**: OHLCV for NSE 500/BSE 500 constituents
- **Alternative Data**: FII/DII institutional flows, news sentiment hooks

### 2. Feature Engineering
- **Technical Indicators**: RSI, MACD, Bollinger Bands, ATR, OBV, etc. (using TA-Lib)
- **Macro Features**: YoY/QoQ changes, Z-scores, lagged features
- **Regime Detection**: Hodrick-Prescott filter for market state classification

### 3. Machine Learning Models
- **Return Prediction**: XGBoost, RandomForest, Decision Tree (Wright Research approach)
- **Regime Classification**: XGBoost, RandomForest, Logistic Regression
- **Walk-Forward Validation**: Rolling retrain with embargo to prevent lookahead bias

### 4. Risk Management
- Volatility-based position sizing
- Regime-based exposure adjustments
- Portfolio-level risk controls (max drawdown, VaR)

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd quant_trading_system
   ```

2. Create and activate virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Install TA-Lib system dependency (required for technical indicators):
   - **Ubuntu/Debian**: `sudo apt-get install libta-lib0 libta-lib-dev`
   - **Windows**: Download pre-built wheels from https://www.lfd.uci.edu/~gohlke/pythonlibs/#ta-lib
   - **macOS**: `brew install ta-lib`

## Usage

### Data Collection
```python
from src.data_collection import IndianMarketDataCollector

collector = IndianMarketDataCollector()
# Collect NSE data for last 2 years
end_date = datetime.now().date()
start_date = end_date - timedelta(days=2*365)
collector.fetch_all_stocks_data(start_date, end_date)  # For all Nifty 50 stocks
collector.fetch_macro_data_india()  # Macro-economic indicators
```

### Feature Engineering
```python
from src.feature_engineering import FeatureEngineer

engineer = FeatureEngineer()
# Process a single stock
features_df = engineer.process_stock("RELIANCE", macro_df)
engineer.save_features(features_df, "RELIANCE")

# Process multiple stocks
engineer.process_all_stocks(["RELIANCE", "TCS", "HDFCBANK"])
```

### Two UIs - research dashboard & live cockpit

The project ships **two** Streamlit views that share a data layer (`dashboard_data`)
and a theme (`src/ui_theme.py`):

**1. Research dashboard** - backtest evidence, validation, live status (read-only):
```bash
python main.py --dashboard            # or: streamlit run dashboard_app.py
```
Tabs:
- **Overview**: headline metrics, DSR/PBO gauges, equity curve vs benchmarks
- **Performance**: calendar-year returns, drawdowns, sub-period stability
- **Validation**: walk-forward folds, overfitting diagnostics
- **Survivorship**: haircut sweep and break-even bounds
- **Live & Targets**: forward track record and current target portfolio
- **Treasury**: invested capital, MTM equity, withdrawable profit
- **Terminal**: single-stock candlesticks with SMA/RSI

**2. Control center (cockpit)** - day-to-day live operations:
```bash
python main.py --cockpit              # or: streamlit run control_center.py
```
Tabs: **Markets** (live watchlist + chart), **News** (+ per-stock sentiment),
**Signals & Targets**, **Portfolio** (one-click rebalance cycle, gated & dry-run
by default), **Treasury** (capital, withdrawable, manual money-movement steps),
**Risk** (kill switch). Orders route through the same gated CLI path, so the
cockpit never bypasses the execution safety checks.

### Broker Adapter (paper + Zerodha + Dhan)
```python
from src import get_broker_adapter, Order, OrderSide

# Paper trading with Rs 5L virtual capital
broker = get_broker_adapter("paper", initial_balance=500000)
result = broker.place_order(creds, token, Order(symbol="RELIANCE", quantity=10, side=OrderSide.Buy))

# Live brokers are gated behind explicit confirmation (see the setup docs):
#   Zerodha Kite Connect -> pip install kiteconnect   (see ZERODHA_SETUP.md)
#   Dhan DhanHQ v2        -> pip install dhanhq        (see DHAN_SETUP.md)
broker = get_broker_adapter("dhan")
```

### Risk Overlay & Kill Switch
```python
from src import RiskOverlay, RiskContext

overlay = RiskOverlay()  # Includes kill-switch, circuit breaker, sector limits, drawdown deleverager
result = overlay.check(ctx)
# If kill-switch triggers, ALL trading HALTS until manual reset
```

### Model Training
```python
from src.ml_models import train_models_for_symbol
import pandas as pd

# Load engineered features
features_df = pd.read_csv("../data/features/RELIANCE_features.csv", index_col=0, parse_dates=True)

# Train models for different horizons
model_manager = train_models_for_symbol(features_df, "RELIANCE", horizons=[5, 10, 20])
model_manager.save_models("RELIANCE")
```

### Backtesting
```python
from src.backtesting import BacktestEngine
import pandas as pd

# Load data and predictions (example)
data_dict = {"RELIANCE": pd.read_csv("../data/stocks/RELIANCE.csv", index_col=0, parse_dates=True)}
predictions_dict = {"RELIANCE": pd.read_csv("../models/RELIANCE_predictions.csv", index_col=0, parse_dates=True)}

# Run backtest
engine = BacktestEngine(initial_capital=1000000)
metrics, engine = run_simple_backtest(data_dict, predictions_dict)

print(f"Annualized Return: {metrics['annualized_return']:.2%}")
print(f"Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
print(f"Max Drawdown: {metrics['max_drawdown']:.2%}")
```

## Performance Metrics

The system focuses on these key metrics for evaluating trading strategies:

1. **Win Rate**: Percentage of profitable trades (target: >55-60%)
2. **Profit Factor**: Gross profit / gross loss (target: >1.5)
3. **Sharpe Ratio**: Risk-adjusted return (target: >1.5)
4. **Sortino Ratio**: Downside risk-adjusted return (target: >2.0)
5. **Maximum Drawdown**: Peak-to-trough decline (target: <20%)
6. **Calmar Ratio**: Annual return / max drawdown (target: >0.5)

## Research Foundations

This system incorporates insights from:

1. **Wright Research Blog**: Emphasis on macro-economic drivers over technical indicators
2. **ProjectQuant Repository**: Reinforcement learning for execution and portfolio management
3. **Indian Stock Market GitHub Topics**: Community-driven resources and implementations

## Roadmap

The evaluation, cross-sectional strategy, walk-forward validation, cost model,
survivorship bounding, paper execution, and forward signal log are in place.
What remains:

- **Point-in-time / delisting-inclusive data** to remove survivorship bias from
  absolute returns (needs a paid data source).
- **Additional broker integrations** beyond the current paper, Zerodha, and Dhan
  adapters (and hardening the live order/reconciliation path before real capital).
- **Live capital deployment** once the forward track record accrues enough
  history to justify it.
- **Fundamentals and news-sentiment alpha**, which currently accrue forward
  rather than being backtestable on free data.

## Disclaimer

This project is for educational and research purposes only. Past performance is not indicative of future results. Trading involves risk, including the possible loss of principal. Users should conduct their own research and consider seeking advice from financial professionals before making investment decisions.


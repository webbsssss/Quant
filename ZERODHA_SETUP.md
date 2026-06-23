# Zerodha Paper Trading Setup

## Step 1: Create a Zerodha Account
1. Go to https://zerodha.com/open-account
2. Complete KYC (PAN, Aadhaar, bank details)
3. Account activation takes 24-48 hours

## Step 2: Enable Kite Connect API
1. Login to https://kite.zerodha.com
2. Go to **Console** -> **Apps** -> **Create New App**
3. Select **Kite Connect**
4. Pay Rs 2000/month API fee (required for live trading)
   - For paper testing, you can use the free delayed data first
5. You will receive:
   - `API Key`
   - `API Secret`

## Step 3: Set Up Credentials File

Create a file named `.env` in your project root:

```bash
# .env - NEVER commit this file to git
ZERODHA_API_KEY=your_api_key_here
ZERODHA_API_SECRET=your_api_secret_here
ZERODHA_TOTP_SECRET=your_totp_secret_here  # Optional: for auto-login
```

Or create a JSON config file:

```powershell
# config/broker_credentials.json
{
    "api_key": "your_api_key",
    "api_secret": "your_api_secret",
    "environment": "paper"
}
```

## Step 4: Install Kite Connect SDK

```powershell
pip install kiteconnect
```

## Step 5: Test Authentication

Run the test script:

```powershell
$env:PYTHONPATH="c:\Users\nuts\quant_trading_system"
python -c "
from src.broker_adapter import ZerodhaBrokerAdapter, BrokerCredentials

creds = BrokerCredentials(
    api_key='your_api_key',
    api_secret='your_api_secret',
    environment='paper'
)

broker = ZerodhaBrokerAdapter()
token = broker.authenticate(creds)
print(f'Token: {token[:20]}...')

funds = broker.get_funds(creds, token)
print(f'Available: INR {funds.available_cash:,.2f}')
"
```

## Step 6: Run Paper Trading

The system already supports paper trading via `PaperBrokerAdapter`.

### Option A: Dashboard Mode (Recommended)

```powershell
streamlit run dashboard.py
```

In the sidebar:
- Select **"Paper Trading"** mode
- Set capital to Rs 500,000 (default)
- Toggle **"Auto-trade signals"** ON
- The dashboard will:
  1. Fetch live prices every 5 minutes
  2. Generate momentum or ML signals
  3. Route orders through `PaperBrokerAdapter`
  4. Log all trades to `data/trading_log.db`

### Option B: Headless Mode

```powershell
$env:PYTHONPATH="c:\Users\nuts\quant_trading_system"
python main.py --paper-trade --symbols RELIANCE,TCS,HDFCBANK `
    --strategy momentum --capital 500000 `
    --duration-days 56  # 8 weeks minimum
```

## Step 7: Monitor and Measure

Key metrics to track during paper trading:

| Metric | Target | How to Check |
|--------|--------|-------------|
| Simulation gap vs backtest | < 5% | Compare paper P&L with walk-forward |
| Slippage per trade | < 0.1% | Compare fill vs signal price |
| Signal latency | < 30 sec | Check timestamp diffs in DB |
| Max drawdown | < 10% | Dashboard risk panel |
| Win rate | > 45% | Trade logger summary |

After 8 weeks, run:

```powershell
python -c "
from src.trade_logger import TradeLogger
tlog = TradeLogger()
summary = tlog.get_trade_summary(days=56)
print(summary)
"
```

## Important Notes

- **Paper mode uses delayed prices** (15-min delay for free tier). For true latency testing, upgrade to Kite Connect paid tier.
- **Do NOT commit `.env` or credentials** to git. Add to `.gitignore`.
- **Kill switch is active**: If drawdown exceeds 5%, paper trading halts automatically. Reset manually in dashboard.
- **Trade only 1-2 symbols** during the first 2 weeks to debug execution logic before scaling to all 5.

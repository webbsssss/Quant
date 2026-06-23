# Zerodha (Kite Connect) Setup

This wires the **Zerodha** live broker into the gated execution path. For research,
backtesting, and paper trading you do **not** need any of this — the paper adapter
simulates fills against real prices. Set this up only when you intend to route real
orders, and only after the forward track record justifies it.

> Looking for the simpler long-lived-token path? See **[`DHAN_SETUP.md`](DHAN_SETUP.md)**.

## 1. Account + API access

1. Open a Zerodha account: https://zerodha.com/open-account (KYC: PAN, Aadhaar, bank).
2. Create a Kite Connect app: https://kite.trade -> **Create new app** -> **Kite Connect**.
3. Kite Connect carries a monthly API fee. You receive an **API Key** and **API Secret**.

## 2. Install the SDK

```powershell
pip install kiteconnect
```

The SDK is lazy-imported: the project runs fine without it until you actually route
a live Zerodha order.

## 3. Provide credentials (environment variables)

The CLI reads these from the environment (store them in a `.env` file, which is
already git-ignored — never commit secrets):

```bash
ZERODHA_API_KEY=your_api_key
ZERODHA_API_SECRET=your_api_secret
ZERODHA_ACCESS_TOKEN=your_access_token   # REQUIRED for live; pre-generated (see 3b)
ZERODHA_TOTP=your_totp_secret            # optional
```

### 3b. Generate the access token (one-time per session)

Kite issues a **session access token** via an interactive login that cannot be
automated headlessly, so you generate it once and pass it in (the long-lived-token
model, like Dhan). With `kiteconnect` installed:

```python
from kiteconnect import KiteConnect
kite = KiteConnect(api_key="your_api_key")
print(kite.login_url())                      # 1) open this URL, log in, copy request_token
data = kite.generate_session("REQUEST_TOKEN", api_secret="your_api_secret")
print(data["access_token"])                  # 2) set this as ZERODHA_ACCESS_TOKEN
```

The adapter uses this token directly. If `ZERODHA_ACCESS_TOKEN` is absent, both the
adapter and the CLI **refuse with a clear error** rather than returning a
placeholder that would fail at order time.

## 4. Smoke-test the wiring (no real credentials needed)

The `paper` environment short-circuits authentication, so you can verify the
adapter resolves before going live:

```powershell
$env:PYTHONPATH="."
python -c "from src.broker_adapter import get_broker_adapter, BrokerCredentials; b=get_broker_adapter('zerodha'); print(b.authenticate(BrokerCredentials(api_key='x', api_secret='y', environment='paper')))"
# -> paper_token
```

## 5. Run an execution cycle

Orders always go through the same gated engine. It is **dry-run by default**;
routing real orders requires **both** `--execute` and `--i-understand-live`:

```powershell
# Dry-run plan against the midcap targets (no orders placed)
python main.py --live-trade --broker zerodha --trade-universe midsmall

# Place real orders (gated)
python main.py --live-trade --broker zerodha --trade-universe midsmall --execute --i-understand-live
```

Capital and profit accounting (manual money movement is required by regulation):

```powershell
python main.py --deposit 500000 --trade-universe midsmall
python main.py --profit-report --trade-universe midsmall
```

## 6. Interactive cockpit

```powershell
streamlit run control_center.py     # day-to-day cockpit (quotes, targets, rebalance, risk)
streamlit run dashboard_app.py      # research view (backtest evidence + validation)
```

## Honest status / caveats

- **Access-token exchange is manual (by Kite's design), but now wired.** Kite
  issues the session token via an interactive `request_token -> access_token`
  login that cannot be automated headlessly. The adapter uses a **pre-generated**
  token (`ZERODHA_ACCESS_TOKEN`, step 3b), so live routing works end-to-end - the
  same long-lived-token model as Dhan. If the token is missing, the adapter and
  CLI refuse loudly instead of returning a placeholder.
- **Post-trade reconciliation:** after a live cycle the engine re-reads broker
  positions and compares them to the intended target, logging any per-name drift
  (unfilled / partial / stale) so fills that didn't match intent are caught.
- **Safety gates always apply:** dry-run default, file-based kill switch, and order
  caps in the execution engine. Money in/out is manual (brokers expose no payout API).
- **Never commit `.env` or any credential file.** `.env`, `*.key`, and
  `zerodha_token.json` are already git-ignored.

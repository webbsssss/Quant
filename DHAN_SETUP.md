# Dhan (DhanHQ v2) Setup

Dhan is the project's primary **live** broker path: it uses a long-lived
client-id + access-token pair (no per-session interactive login), so it wires
end-to-end more cleanly than the Zerodha adapter.

For research, backtesting, and paper trading you do **not** need any of this —
the paper adapter simulates fills against real prices. Set this up only when you
intend to route real orders, and only after the forward track record justifies it.

## 1. Account + API token

1. Open a Dhan account: https://dhan.co (KYC: PAN, Aadhaar, bank).
2. Generate API credentials at **https://web.dhan.co -> Profile -> DhanHQ Trading APIs**.
3. You receive a **Client ID** and a long-lived **Access Token**.

## 2. Install the SDK

```powershell
pip install dhanhq
```

The SDK is lazy-imported: the project runs fine without it until you actually
route a live Dhan order.

## 3. Provide credentials (environment variables)

The CLI and the cockpit read these from the environment (store them in a `.env`
file, which is already git-ignored — never commit secrets):

```bash
DHAN_CLIENT_ID=your_client_id
DHAN_ACCESS_TOKEN=your_access_token
```

Credential mapping note: internally these populate `BrokerCredentials` as
`client_id=DHAN_CLIENT_ID` and `api_key=DHAN_ACCESS_TOKEN` (Dhan has no separate
API secret).

## 4. Smoke-test the wiring (no real credentials needed)

The `paper` environment short-circuits authentication, so you can verify the
adapter resolves before going live:

```powershell
$env:PYTHONPATH="."
python -c "from src.broker_adapter import get_broker_adapter, BrokerCredentials; b=get_broker_adapter('dhan'); print(b.authenticate(BrokerCredentials(api_key='x', api_secret='', client_id='c', environment='paper')))"
# -> paper_token
```

## 5. Run an execution cycle

Orders always go through the same gated engine. It is **dry-run by default**;
routing real orders requires **both** `--execute` and `--i-understand-live`:

```powershell
# Dry-run plan against the midcap targets (no orders placed)
python main.py --live-trade --broker dhan --trade-universe midsmall

# Place real orders (gated)
python main.py --live-trade --broker dhan --trade-universe midsmall --execute --i-understand-live
```

When `DHAN_CLIENT_ID` / `DHAN_ACCESS_TOKEN` are set, the cockpit
(`streamlit run control_center.py`) detects them and shows **Dhan (live)** in the
sidebar; otherwise it stays in **Paper** mode.

## 6. Capital + profit accounting

Money in/out is **manual by SEBI/RBI rules** — brokers expose no deposit/payout
API. Add funds in the Dhan app, then record movements in the ledger:

```powershell
python main.py --deposit 500000 --trade-universe midsmall    # record a deposit
python main.py --profit-report --trade-universe midsmall     # equity vs invested + withdrawable
python main.py --withdraw 10000 --trade-universe midsmall     # record a manual withdrawal
```

## Safety / caveats

- **Safety gates always apply:** dry-run default, file-based kill switch, and order
  caps in the execution engine. Live routing is refused without `--i-understand-live`.
- **Post-trade reconciliation:** after a live cycle the engine re-reads broker
  positions and compares them to the intended target, logging any per-name drift
  (unfilled / partial / stale) so you can verify fills matched intent.
- **Symbol -> security_id mapping:** Dhan orders are placed by `security_id`, resolved
  via the Dhan scrip master. A symbol with no mapping is skipped with a clear message.
- **Never commit `.env` or any credential file.** `.env` and `*.key` are git-ignored.

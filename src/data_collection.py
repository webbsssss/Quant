"""
Data collection.
"""

import json
import logging
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

# nsepy is optional - its NSE API has been broken since the 2023 NSE site
# refactor. it as a soft import for environments that still rely on it.
try:
    from nsepy import get_history as _nsepy_get_history  # type: ignore
    _HAS_NSEPY = True
except Exception:  # pragma: no cover - environment-dependent
    _nsepy_get_history = None
    _HAS_NSEPY = False

# pandas_datareader provides a thin client for FRED, World Bank, etc. Optional.
try:
    import pandas_datareader.data as pdr  # type: ignore
    _HAS_PDR = True
except Exception:  # pragma: no cover
    pdr = None
    _HAS_PDR = False

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class IndianMarketDataCollector:
    def __init__(self, data_dir="data"):
        self.data_dir = data_dir
        self.stocks_data_dir = os.path.join(data_dir, "stocks")
        self.macro_data_dir = os.path.join(data_dir, "macro")
        self.universe_data_dir = os.path.join(data_dir, "universe")
        os.makedirs(self.stocks_data_dir, exist_ok=True)
        os.makedirs(self.macro_data_dir, exist_ok=True)
        os.makedirs(self.universe_data_dir, exist_ok=True)

        # Nifty 50 stock symbols (as of 2024, update periodically)
        self.nifty_50_symbols = [
            "RELIANCE", "TCS", "HDFCBANK", "INFY", "HINDUNILVR", "HDFC", "ICICIBANK",
            "KOTAKBANK", "SBIN", "BHARTIARTL", "ASIANPAINT", "LT", "HCLTECH",
            "AXISBANK", "MARUTI", "TITAN", "SUNPHARMA", "TATAMOTORS", "ULTRACEMCO",
            "NTPC", "POWERGRID", "NESTLEIND", "JSWSTEEL", "ADANIPORTS", "INDUSINDBK",
            "HINDALCO", "DRREDDY", "CIPLA", "DIVISLAB", "BRITANNIA", "APOLLOHOSP",
            "GRASIM", "EICHERMOT", "BPCL", "COALINDIA", "ONGC", "SHREECEM",
            "HEROMOTOCO", "BAJFINANCE", "BAJAJFINSV", "TATACONSUM", "WIPRO",
            "TECHM", "HDFCLIFE", "SBILIFE", "IOC", "TATASTEEL", "VEDL",
            "UPL", "M&M", "SBICARD", "CUB", "FEDERALBNK", "IDEA", "PNB",
            "CANBK", "INDIGO", "GAIL","MCDOWELL-N","PIDILITIND"
        ]

    def fetch_stock_data(self, symbol, start_date, end_date):
        """
        Fetch historical stock data for a given symbol.

        Primary source: yfinance (`<SYMBOL>.NS`).
        Optional fallback: nsepy - only attempted if the `nsepy` package is
        installed AND functional. nsepy has been broken against the
        current NSE site since ~2023, so do not rely on it.
        """
        try:
            logger.info(f"Fetching data for {symbol} from yfinance")
            yf_symbol = f"{symbol}.NS"
            ticker = yf.Ticker(yf_symbol)
            data = ticker.history(start=start_date, end=end_date)
            if data.empty:
                raise ValueError("No data returned from yfinance")
            return data
        except Exception as e:
            if _HAS_NSEPY:
                logger.warning(
                    f"yfinance failed for {symbol}: {e}. Trying nsepy "
                    f"(legacy fallback, may not work)..."
                )
                try:
                    data = _nsepy_get_history(
                        symbol=symbol, start=start_date, end=end_date
                    )
                    if data.empty:
                        raise ValueError("No data returned from nsepy")
                    return data
                except Exception as e2:
                    logger.error(f"Both yfinance and nsepy failed for {symbol}: {e2}")
                    return None
            else:
                logger.error(
                    f"yfinance failed for {symbol}: {e}. "
                    f"nsepy not available - no fallback source."
                )
                return None

    def fetch_all_stocks_data(self, start_date, end_date, symbols=None):
        """
        Fetch data for all stocks in parallel and save to CSV files.
        """
        import concurrent.futures

        target_symbols = symbols if symbols is not None else self.nifty_50_symbols
        logger.info(f"Fetching data for {len(target_symbols)} stocks in parallel...")

        def process_symbol(symbol):
            try:
                data = self.fetch_stock_data(symbol, start_date, end_date)
                if data is not None and not data.empty:
                    file_path = os.path.join(self.stocks_data_dir, f"{symbol}.csv")
                    data.to_csv(file_path)
                    logger.info(f"Saved data for {symbol} to {file_path}")
                    return symbol, True
                else:
                    logger.error(f"Failed to fetch data for {symbol}")
                    return symbol, False
            except Exception as e:
                logger.error(f"Error processing {symbol}: {e}")
                return symbol, False

        # Use ThreadPoolExecutor to fetch data in parallel (up to 10 workers)
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
            results = list(executor.map(process_symbol, target_symbols))

        success_count = sum(1 for _, success in results if success)
        logger.info(f"Data collection complete. Successfully fetched {success_count}/{len(target_symbols)} stocks.")

    # ------------------------------------------------------------------ #
    # Macro data - real sources with explicit fallback tagging.
    # ------------------------------------------------------------------ #

    # Historical RBI repo rate decisions. This is a public, well-documented
    # series - RBI publishes every MPC decision. Each tuple is (effective
    # date, rate %). Source: rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx
    # Maintain this manually as new MPC decisions are announced.
    _RBI_REPO_RATE_HISTORY = [
        ("2019-08-07", 5.40),
        ("2019-10-04", 5.15),
        ("2020-03-27", 4.40),
        ("2020-05-22", 4.00),
        ("2022-05-04", 4.40),
        ("2022-06-08", 4.90),
        ("2022-08-05", 5.40),
        ("2022-09-30", 5.90),
        ("2022-12-07", 6.25),
        ("2023-02-08", 6.50),
        ("2025-02-07", 6.25),
        ("2025-04-09", 6.00),
        ("2025-06-06", 5.50),
        ("2025-10-01", 5.50),
    ]

    @staticmethod
    def _extract_close_series(yf_data, label):
        """
        Robustly extract the Close price series from a yfinance DataFrame.

        Newer yfinance versions return a MultiIndex column DataFrame even for
        single-ticker downloads. This helper handles both cases.
        """
        if yf_data is None or yf_data.empty:
            return pd.Series(dtype=float, name=label)
        if isinstance(yf_data.columns, pd.MultiIndex):
            try:
                close = yf_data.xs("Close", axis=1, level=0)
                if isinstance(close, pd.DataFrame):
                    close = close.iloc[:, 0]
                return close.rename(label)
            except Exception:
                return pd.Series(dtype=float, name=label)
        if "Close" in yf_data.columns:
            return yf_data["Close"].rename(label)
        return pd.Series(dtype=float, name=label)

    def _fetch_fred_series(self, series_id, start_date, end_date, label):
        """
        Fetch a FRED series via pandas_datareader. Returns a Series (possibly
        empty) and a boolean `is_real` flag.
        """
        if not _HAS_PDR:
            logger.warning(
                f"pandas_datareader not installed - cannot fetch FRED series "
                f"'{series_id}'. Install with `pip install pandas-datareader`."
            )
            return pd.Series(dtype=float, name=label), False
        try:
            df = pdr.DataReader(series_id, "fred", start_date, end_date)
            if df is None or df.empty:
                logger.warning(f"FRED series '{series_id}' returned no data.")
                return pd.Series(dtype=float, name=label), False
            series = df.iloc[:, 0].rename(label)
            return series, True
        except Exception as e:
            logger.warning(f"Failed to fetch FRED series '{series_id}': {e}")
            return pd.Series(dtype=float, name=label), False

    def _build_repo_rate_series(self, daily_index):
        """
        Build a daily repo-rate series from the static MPC decision table.

        Each date carries the rate effective at that moment. New dates beyond
        the last MPC decision will carry the most recent rate (ffill).
        """
        decisions = pd.DataFrame(self._RBI_REPO_RATE_HISTORY, columns=["date", "rate"])
        decisions["date"] = pd.to_datetime(decisions["date"])
        decisions = decisions.sort_values("date").set_index("date")
        series = decisions["rate"].reindex(daily_index, method="ffill")
        series.name = "repo_rate"
        return series

    def _synthetic_cpi(self, daily_index):
        """
        DEPRECATED FALLBACK. Generates a sine-wave 'CPI' that loosely tracks
        the historical India CPI YoY range (4.0-7.5%). Use only when FRED is
        unreachable. The returned column should be flagged synthetic by callers.
        """
        idx = pd.DatetimeIndex(daily_index)
        years = idx.year.astype(int)
        months = idx.month.astype(int)
        base = pd.Series(5.5, index=idx, dtype=float)
        base[years == 2020] = 6.2
        base[years == 2021] = 5.1
        base[years == 2022] = 6.7
        base[years == 2023] = 5.7
        base[years == 2024] = 4.8
        base[years == 2025] = 4.5
        base[years >= 2026] = 4.3
        # Add deterministic seasonal wobble - explicitly synthetic.
        seasonal = np.sin(months.values) * 0.8
        return (base.values + seasonal).astype(float)

    def fetch_macro_data_india(self, history_years=6):
        """
        Build a daily macro panel for India from real sources where available.

        Sources used (in order of preference):
            - yfinance:  USD/INR (`INR=X`), Nifty 50 (`^NSEI`)
            - FRED:      India 10Y govt bond yield (`IRLTLT01INM156N`),
                         India CPI YoY (`INDCPIALLMINMEI` -> YoY %),
                         India real GDP index (`INDRGDPQDSMEI`) - quarterly,
                         resampled to daily via ffill.
            - Static:    RBI repo rate (MPC decisions, see _RBI_REPO_RATE_HISTORY).
            - Synthetic: only as last-resort fallback. Flagged in metadata.

        A sidecar JSON file lists which columns are real vs synthetic so
        downstream features know what to trust.

        Returns: a pandas DataFrame indexed by business day.
        """
        end_date = datetime.now()
        start_date = end_date - timedelta(days=365 * history_years)
        daily_index = pd.date_range(start=start_date, end=end_date, freq="B")

        source_map = {}  # column_name -> "real" | "synthetic"

        # 1. USD/INR FX (real, yfinance)
        try:
            fx_raw = yf.download(
                "INR=X", start=start_date, end=end_date, interval="1d",
                progress=False, auto_adjust=False,
            )
            fx_series = self._extract_close_series(fx_raw, "fx_rate_usd_inr")
            fx_real = not fx_series.empty
        except Exception as e:
            logger.warning(f"Failed to fetch USD/INR: {e}")
            fx_series = pd.Series(dtype=float, name="fx_rate_usd_inr")
            fx_real = False

        if fx_real:
            source_map["fx_rate_usd_inr"] = "real"
        else:
            logger.warning("Using synthetic USD/INR = 83.0 - flag as untrustworthy.")
            fx_series = pd.Series(83.0, index=daily_index, name="fx_rate_usd_inr")
            source_map["fx_rate_usd_inr"] = "synthetic"

        # 2. Nifty 50 close (real, yfinance)
        try:
            nifty_raw = yf.download(
                "^NSEI", start=start_date, end=end_date, interval="1d",
                progress=False, auto_adjust=False,
            )
            nifty_close = self._extract_close_series(nifty_raw, "nifty_close")
            nifty_real = not nifty_close.empty
        except Exception as e:
            logger.warning(f"Failed to fetch Nifty 50: {e}")
            nifty_close = pd.Series(dtype=float, name="nifty_close")
            nifty_real = False

        if nifty_real:
            source_map["nifty_close"] = "real"
        else:
            logger.warning("Using synthetic Nifty = 18000 - flag as untrustworthy.")
            nifty_close = pd.Series(18000.0, index=daily_index, name="nifty_close")
            source_map["nifty_close"] = "synthetic"

        # 2b. India VIX - implied-volatility regime indicator.
        # Yahoo ticker is `^INDIAVIX`. Useful as a percentile feature: high
        # VIX percentile = risk-off regime, low percentile = complacency.
        try:
            vix_raw = yf.download(
                "^INDIAVIX", start=start_date, end=end_date, interval="1d",
                progress=False, auto_adjust=False,
            )
            india_vix = self._extract_close_series(vix_raw, "india_vix")
            vix_real = not india_vix.empty
        except Exception as e:
            logger.warning(f"Failed to fetch India VIX: {e}")
            india_vix = pd.Series(dtype=float, name="india_vix")
            vix_real = False

        if vix_real:
            source_map["india_vix"] = "real"
        else:
            # Don't fabricate a VIX series; leave NaN and let downstream
            # features handle it (rolling-percentile will simply produce NaN).
            india_vix = pd.Series(np.nan, index=daily_index, name="india_vix")
            source_map["india_vix"] = "missing"

        # 3. India 10Y bond yield (FRED, monthly -> ffill to daily)
        bond_series, bond_real = self._fetch_fred_series(
            "IRLTLT01INM156N", start_date, end_date, "bond_yield_10y"
        )
        if bond_real:
            source_map["bond_yield_10y"] = "real"
        else:
            logger.warning("Falling back to constant bond yield 7.0%.")
            bond_series = pd.Series(7.0, index=daily_index, name="bond_yield_10y")
            source_map["bond_yield_10y"] = "synthetic"

        # 4. India CPI YoY % (FRED CPI index -> compute YoY change)
        cpi_idx_series, cpi_real = self._fetch_fred_series(
            "INDCPIALLMINMEI", start_date, end_date, "_cpi_index"
        )
        if cpi_real and len(cpi_idx_series.dropna()) >= 13:
            cpi_yoy = cpi_idx_series.pct_change(12) * 100.0
            cpi_yoy.name = "inflation_cpi"
            source_map["inflation_cpi"] = "real"
        else:
            logger.warning("Falling back to SYNTHETIC CPI inflation (sine wave).")
            cpi_yoy = pd.Series(
                self._synthetic_cpi(daily_index),
                index=daily_index, name="inflation_cpi",
            )
            source_map["inflation_cpi"] = "synthetic"

        # 5. India real GDP index (FRED, quarterly -> YoY% -> daily ffill)
        gdp_idx, gdp_real = self._fetch_fred_series(
            "INDRGDPQDSMEI", start_date, end_date, "_gdp_index"
        )
        if gdp_real and len(gdp_idx.dropna()) >= 5:
            gdp_growth = gdp_idx.pct_change(4) * 100.0  # YoY (4 quarters)
            gdp_growth.name = "gdp_growth"
            source_map["gdp_growth"] = "real"
        else:
            logger.warning("Falling back to constant GDP growth = 6.5%.")
            gdp_growth = pd.Series(6.5, index=daily_index, name="gdp_growth")
            source_map["gdp_growth"] = "synthetic"

        # 6. RBI repo rate (static table - accurate but manually maintained)
        repo_series = self._build_repo_rate_series(daily_index)
        source_map["repo_rate"] = "static_table"

        # Combine to daily business-day index. ffill brings monthly/quarterly
        # macro values to daily without leaking the future.
        df = pd.DataFrame(index=daily_index)
        df = df.join(fx_series.reindex(daily_index, method="ffill"))
        df = df.join(nifty_close.reindex(daily_index, method="ffill"))
        df = df.join(india_vix.reindex(daily_index, method="ffill"))
        df = df.join(bond_series.reindex(daily_index, method="ffill"))
        df = df.join(cpi_yoy.reindex(daily_index, method="ffill"))
        df = df.join(gdp_growth.reindex(daily_index, method="ffill"))
        df["repo_rate"] = repo_series

        # India VIX percentile over a 252-business-day (~1 year) rolling window
        # - captures whether current implied vol is unusually high or low for
        # this regime. NaN where we don't have a year of history.
        if df["india_vix"].notna().any():
            df["india_vix_pct_252d"] = (
                df["india_vix"]
                .rolling(window=252, min_periods=60)
                .apply(lambda s: (s.rank(pct=True).iloc[-1]) if len(s) else np.nan, raw=False)
            )
        else:
            df["india_vix_pct_252d"] = np.nan

        # Sensible fills for any remaining NaN at the very start of history.
        df["fx_rate_usd_inr"] = df["fx_rate_usd_inr"].fillna(method="bfill").fillna(83.0)
        df["nifty_close"] = df["nifty_close"].fillna(method="bfill").fillna(18000.0)
        df["bond_yield_10y"] = df["bond_yield_10y"].fillna(method="bfill").fillna(7.0)
        df["inflation_cpi"] = df["inflation_cpi"].fillna(method="bfill").fillna(5.0)
        df["gdp_growth"] = df["gdp_growth"].fillna(method="bfill").fillna(6.5)
        # India VIX: leave NaN where data is genuinely missing (don't fabricate).

        # Persist
        file_path = os.path.join(self.macro_data_dir, "india_macro_indicators.csv")
        df.to_csv(file_path)
        meta_path = os.path.join(self.macro_data_dir, "india_macro_sources.json")
        with open(meta_path, "w") as f:
            json.dump(
                {
                    "generated_at": datetime.utcnow().isoformat() + "Z",
                    "history_years": history_years,
                    "sources": source_map,
                },
                f,
                indent=2,
            )

        n_real = sum(1 for v in source_map.values() if v == "real")
        n_total = len(source_map)
        logger.info(
            f"Saved macro panel to {file_path} "
            f"({n_real}/{n_total} columns from real sources). "
            f"Source map: {meta_path}"
        )
        if any(v == "synthetic" for v in source_map.values()):
            synthetic_cols = [k for k, v in source_map.items() if v == "synthetic"]
            logger.warning(
                f"SYNTHETIC fallback used for: {synthetic_cols}. "
                f"Do not interpret these columns as real economic signals."
            )
        return df

    # ------------------------------------------------------------------ #
    # FII / DII daily institutional flows.
    #
    # NSE publishes net FII (Foreign Institutional Investor) and
    # DII (Domestic Institutional Investor) cash-market activity daily. The
    # public JSON endpoint serves CURRENT-DAY values only - for historical
    # backfill the user has to download monthly CSVs from
    # https://www.nseindia.com/all-reports (search: "FII DII Trading Activity").
    #
    # The accumulator file is `data/macro/fii_dii_history.csv` with columns:
    #     date, fii_net_inr_cr, dii_net_inr_cr, source
    # where amounts are in INR crores (1 crore = 10 million).
    # ------------------------------------------------------------------ #

    FII_DII_HEADERS = {
        # NSE rejects requests without a browser-like UA. These match a
        # vanilla Chrome request.
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.nseindia.com/reports/fii-dii",
    }

    def _fii_dii_history_path(self):
        return os.path.join(self.macro_data_dir, "fii_dii_history.csv")

    def _load_fii_dii_history(self):
        path = self._fii_dii_history_path()
        if not os.path.exists(path):
            return pd.DataFrame(
                columns=["fii_net_inr_cr", "dii_net_inr_cr", "source"],
                index=pd.DatetimeIndex([], name="date"),
            )
        try:
            df = pd.read_csv(path, parse_dates=["date"], index_col="date")
            return df.sort_index()
        except Exception as e:
            logger.error(f"Failed to load FII/DII history at {path}: {e}")
            return pd.DataFrame(
                columns=["fii_net_inr_cr", "dii_net_inr_cr", "source"],
                index=pd.DatetimeIndex([], name="date"),
            )

    def _upsert_fii_dii_rows(self, new_rows):
        """
        Append/replace rows in fii_dii_history.csv keyed by date. `new_rows`
        is a DataFrame indexed by date with columns
        [fii_net_inr_cr, dii_net_inr_cr, source].
        """
        if new_rows is None or new_rows.empty:
            return
        existing = self._load_fii_dii_history()
        if existing.empty:
            combined = new_rows.copy()
        else:
            combined = pd.concat([existing, new_rows])
        combined = combined[~combined.index.duplicated(keep="last")].sort_index()
        combined.to_csv(self._fii_dii_history_path())
        logger.info(
            f"FII/DII history now has {len(combined)} rows "
            f"(latest = {combined.index.max().date() if len(combined) else 'n/a'})."
        )

    def fetch_fii_dii_today(self, timeout=10):
        """
        Best-effort fetch of TODAY's FII/DII activity from the NSE JSON API.

        NSE applies anti-scraping protections; this often fails from CI or
        non-residential IPs. On failure, returns None and logs guidance for
        manual download.

        On success, appends a single row to `fii_dii_history.csv` and returns
        the row as a one-row DataFrame.
        """
        url_landing = "https://www.nseindia.com/reports/fii-dii"
        url_api = "https://www.nseindia.com/api/fiidiiTradeReact"
        try:
            session = requests.Session()
            session.headers.update(self.FII_DII_HEADERS)
            # 1) Visit the landing page to pick up the session cookie NSE expects.
            session.get(url_landing, timeout=timeout)
            # 2) Hit the JSON API.
            resp = session.get(url_api, timeout=timeout)
            resp.raise_for_status()
            payload = resp.json()
        except Exception as e:
            logger.warning(
                f"FII/DII fetch failed: {e}. "
                f"To backfill manually, download CSVs from "
                f"https://www.nseindia.com/all-reports (search 'FII DII Trading Activity') "
                f"and call collector.import_fii_dii_csv(<path>)."
            )
            return None

        if not isinstance(payload, list) or not payload:
            logger.warning(f"Unexpected FII/DII payload shape: {type(payload).__name__}")
            return None

        # The API returns a small list of dicts (current + previous day) with
        # category labels like "FII/FPI *" and "DII **". Net = buyValue - sellValue.
        try:
            fii_net = None
            dii_net = None
            today = pd.Timestamp.now().normalize()
            for entry in payload:
                cat = str(entry.get("category", "")).upper()
                buy = float(entry.get("buyValue", 0))
                sell = float(entry.get("sellValue", 0))
                net = buy - sell
                if "FII" in cat or "FPI" in cat:
                    fii_net = net
                elif "DII" in cat:
                    dii_net = net
            if fii_net is None and dii_net is None:
                logger.warning("FII/DII payload did not yield usable FII or DII rows.")
                return None
            row = pd.DataFrame(
                {
                    "fii_net_inr_cr": [fii_net],
                    "dii_net_inr_cr": [dii_net],
                    "source": ["nse_api"],
                },
                index=pd.DatetimeIndex([today], name="date"),
            )
            self._upsert_fii_dii_rows(row)
            logger.info(
                f"FII/DII for {today.date()}: "
                f"FII={fii_net:+.1f} cr, DII={dii_net:+.1f} cr"
            )
            return row
        except Exception as e:
            logger.error(f"Failed to parse FII/DII payload: {e}")
            return None

    def import_fii_dii_csv(self, path, source_label="nse_archive"):
        """
        Import a manually-downloaded FII/DII CSV into the history file.

        The CSV is expected to have at minimum:
            - a date column (any of: 'Date', 'date', 'Trade Date')
            - FII net column (any of: 'FII/FPI Net', 'FII Net', 'fii_net_inr_cr',
              or 'FII Buy' + 'FII Sell' from which net is computed)
            - DII net column (any of: 'DII Net', 'dii_net_inr_cr', or
              'DII Buy' + 'DII Sell')

        Values are assumed to be in INR crores. Rows are upserted by date.
        Returns the number of rows imported.
        """
        if not os.path.exists(path):
            logger.error(f"FII/DII import: file not found: {path}")
            return 0
        try:
            raw = pd.read_csv(path)
        except Exception as e:
            logger.error(f"FII/DII import: failed to read CSV {path}: {e}")
            return 0

        # Date column.
        date_col = next(
            (c for c in raw.columns
             if c.strip().lower() in {"date", "trade date", "tradedate"}),
            None,
        )
        if date_col is None:
            logger.error(f"FII/DII import: no recognized date column in {path}.")
            return 0
        raw[date_col] = pd.to_datetime(raw[date_col], errors="coerce")
        raw = raw.dropna(subset=[date_col]).set_index(date_col).sort_index()
        raw.index.name = "date"

        def _resolve(net_aliases, buy_aliases, sell_aliases):
            for c in net_aliases:
                if c in raw.columns:
                    return pd.to_numeric(raw[c], errors="coerce")
            buy_col = next((c for c in buy_aliases if c in raw.columns), None)
            sell_col = next((c for c in sell_aliases if c in raw.columns), None)
            if buy_col and sell_col:
                return (
                    pd.to_numeric(raw[buy_col], errors="coerce")
                    - pd.to_numeric(raw[sell_col], errors="coerce")
                )
            return None

        fii_net = _resolve(
            net_aliases=["FII/FPI Net", "FII Net", "fii_net_inr_cr", "Net Value"],
            buy_aliases=["FII Buy", "FII Buy Value", "fii_buy"],
            sell_aliases=["FII Sell", "FII Sell Value", "fii_sell"],
        )
        dii_net = _resolve(
            net_aliases=["DII Net", "dii_net_inr_cr", "DII Net Value"],
            buy_aliases=["DII Buy", "DII Buy Value", "dii_buy"],
            sell_aliases=["DII Sell", "DII Sell Value", "dii_sell"],
        )

        if fii_net is None and dii_net is None:
            logger.error(
                f"FII/DII import: no recognized FII or DII columns in {path}. "
                f"Columns seen: {list(raw.columns)}"
            )
            return 0

        new_rows = pd.DataFrame(
            {
                "fii_net_inr_cr": fii_net if fii_net is not None else np.nan,
                "dii_net_inr_cr": dii_net if dii_net is not None else np.nan,
                "source": source_label,
            },
            index=raw.index,
        )
        # Drop rows with both numerics NaN.
        new_rows = new_rows.dropna(
            subset=["fii_net_inr_cr", "dii_net_inr_cr"], how="all"
        )
        self._upsert_fii_dii_rows(new_rows)
        logger.info(f"FII/DII import: {len(new_rows)} rows from {path}")
        return len(new_rows)

    def load_fii_dii_history(self):
        """Public accessor for the persisted FII/DII history DataFrame."""
        return self._load_fii_dii_history()

    # ------------------------------------------------------------------ #
    # Sector indices and symbol -> sector mapping
    # ------------------------------------------------------------------ #

    def _load_sector_map(self):
        """Load `data/universe/sector_map.json`. Returns the parsed dict or None."""
        path = os.path.join(self.universe_data_dir, "sector_map.json")
        if not os.path.exists(path):
            logger.warning(f"No sector map file at {path}.")
            return None
        try:
            with open(path, "r") as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Failed to load sector map: {e}")
            return None

    def get_sector_for(self, symbol):
        """
        Return the sector key ('NIFTY_BANK') for a symbol, or 'NIFTY_50'
        as the broad-market fallback when the symbol isn't explicitly mapped.
        """
        sm = self._load_sector_map()
        if sm is None:
            return "NIFTY_50"
        return sm.get("symbol_to_sector", {}).get(symbol, "NIFTY_50")

    def fetch_sector_indices(self, start_date, end_date, sectors=None):
        """
        Download daily closes for the configured sector indices and save to
        `data/macro/sector_indices.csv`. Returns the DataFrame.

        Args:
            start_date, end_date: yfinance-compatible date inputs.
            sectors: optional list of sector keys to fetch (defaults to all).
        """
        sm = self._load_sector_map()
        if sm is None or "sector_indices" not in sm:
            logger.error("No sector_map.json - cannot fetch sector indices.")
            return None

        targets = sectors or list(sm["sector_indices"].keys())
        out = {}
        for key in targets:
            entry = sm["sector_indices"].get(key)
            if not entry:
                continue
            ticker = entry["yahoo_ticker"]
            try:
                raw = yf.download(
                    ticker, start=start_date, end=end_date, interval="1d",
                    progress=False, auto_adjust=False,
                )
                close = self._extract_close_series(raw, key)
                if close.empty:
                    logger.warning(f"No data for sector index {key} ({ticker}).")
                    continue
                out[key] = close
                logger.info(f"Fetched {len(close)} rows for {key} ({ticker}).")
            except Exception as e:
                logger.warning(f"Failed to fetch sector index {key} ({ticker}): {e}")

        if not out:
            logger.error("No sector indices were fetched.")
            return None

        sectors_df = pd.concat(out.values(), axis=1)
        sectors_df.columns = list(out.keys())
        sectors_df.sort_index(inplace=True)

        path = os.path.join(self.macro_data_dir, "sector_indices.csv")
        sectors_df.to_csv(path)
        logger.info(f"Saved sector indices to {path}")
        return sectors_df

    def load_sector_indices(self):
        """Load `data/macro/sector_indices.csv`. Returns None if absent."""
        path = os.path.join(self.macro_data_dir, "sector_indices.csv")
        if not os.path.exists(path):
            logger.warning(f"No sector indices file at {path}; run fetch_sector_indices() first.")
            return None
        return pd.read_csv(path, index_col=0, parse_dates=True)

    # ------------------------------------------------------------------ #
    # Point-in-time index membership (survivorship-bias mitigation)
    # ------------------------------------------------------------------ #

    def _load_universe_history(self, index_name="nifty_50"):
        """
        Load `data/universe/<index_name>_history.json`. Returns the parsed
        dict, or None if the file doesn't exist or is malformed.
        """
        path = os.path.join(self.universe_data_dir, f"{index_name}_history.json")
        if not os.path.exists(path):
            logger.warning(
                f"No universe history file at {path}. "
                f"Falling back to current static list (survivorship-biased)."
            )
            return None
        try:
            with open(path, "r") as f:
                data = json.load(f)
            if "snapshots" not in data or not data["snapshots"]:
                logger.warning(f"Universe file {path} has no snapshots.")
                return None
            return data
        except Exception as e:
            logger.error(f"Failed to load universe file {path}: {e}")
            return None

    def get_universe_at(self, date, index_name="nifty_50"):
        """
        Return the point-in-time membership of the named index as of `date`.

        Resolution algorithm:
            1. Load `data/universe/<index_name>_history.json`.
            2. Among all snapshots whose `as_of_date <= date`, pick the most
               recent.
            3. Return its `members` list (a list of NSE symbols).

        Fallback chain when history is unavailable:
            - For nifty_50: return the in-memory `nifty_50_symbols` list,
              which is the CURRENT membership (survivorship-biased).
            - For other indices: return an empty list and warn.

        Args:
            date: a string ('YYYY-MM-DD'), datetime, or pandas Timestamp.
            index_name: which index history to load (default 'nifty_50').

        Returns:
            list[str] of NSE ticker symbols.
        """
        target_ts = pd.Timestamp(date)
        data = self._load_universe_history(index_name)
        if data is None:
            if index_name == "nifty_50":
                logger.warning(
                    "Returning CURRENT Nifty 50 list as fallback - "
                    "this introduces survivorship bias for historical dates."
                )
                return list(self.nifty_50_symbols)
            return []

        candidates = []
        for snap in data["snapshots"]:
            try:
                snap_ts = pd.Timestamp(snap["as_of_date"])
            except Exception:
                continue
            if snap_ts <= target_ts:
                candidates.append((snap_ts, snap))

        if not candidates:
            # `date` is earlier than the earliest snapshot we have.
            earliest = min(
                pd.Timestamp(s["as_of_date"]) for s in data["snapshots"]
                if "as_of_date" in s
            )
            logger.warning(
                f"Query date {target_ts.date()} is older than earliest snapshot "
                f"({earliest.date()}) for {index_name}. "
                f"Returning earliest available membership."
            )
            chosen = min(data["snapshots"], key=lambda s: pd.Timestamp(s["as_of_date"]))
        else:
            # Pick latest snapshot at or before target date.
            candidates.sort(key=lambda x: x[0])
            chosen = candidates[-1][1]

        members = chosen.get("members", [])
        quality = chosen.get("source_quality", "unknown")
        logger.info(
            f"Universe '{index_name}' @ {target_ts.date()}: "
            f"{len(members)} members from snapshot {chosen.get('as_of_date')} "
            f"(quality={quality})"
        )
        return list(members)

    def get_universe_changes(self, start_date, end_date, index_name="nifty_50"):
        """
        Diagnostic helper: which snapshots fall within [start_date, end_date]
        and what changed across consecutive snapshots? Useful for spotting
        which dates would have triggered universe rebalances in a backtest.
        """
        start_ts = pd.Timestamp(start_date)
        end_ts = pd.Timestamp(end_date)
        data = self._load_universe_history(index_name)
        if data is None:
            return []

        snaps = sorted(
            data["snapshots"], key=lambda s: pd.Timestamp(s["as_of_date"])
        )
        changes = []
        prev_members = None
        for snap in snaps:
            snap_ts = pd.Timestamp(snap["as_of_date"])
            if snap_ts < start_ts or snap_ts > end_ts:
                prev_members = set(snap.get("members", []))
                continue
            curr_members = set(snap.get("members", []))
            added = sorted(curr_members - (prev_members or set()))
            removed = sorted((prev_members or set()) - curr_members)
            changes.append({
                "as_of_date": snap["as_of_date"],
                "added": added,
                "removed": removed,
                "size": len(curr_members),
            })
            prev_members = curr_members
        return changes

    def fetch_recent_news(self, symbol):
        """
        Fetch recent news headlines from Google News RSS feed for sentiment analysis.
        """
        try:
            logger.info(f"Fetching news for {symbol} from Google News RSS...")
            url = f"https://news.google.com/rss/search?q={symbol}+stock+India&hl=en-IN&gl=IN&ceid=IN:en"
            response = requests.get(url, timeout=10)
            soup = BeautifulSoup(response.content, "xml")
            items = soup.find_all("item")
            headlines = []
            for item in items[:10]:
                headlines.append(item.title.text)
            return headlines
        except Exception as e:
            logger.error(f"Failed to fetch news for {symbol}: {e}")
            return []

    def load_stock_data(self, symbol):
        """
        Load saved stock data from CSV.
        """
        file_path = os.path.join(self.stocks_data_dir, f"{symbol}.csv")
        if os.path.exists(file_path):
            return pd.read_csv(file_path, index_col=0, parse_dates=True)
        else:
            logger.warning(f"No saved data found for {symbol}")
            return None

    def load_macro_data(self):
        """
        Load saved macro-economic data.
        """
        file_path = os.path.join(self.macro_data_dir, "india_macro_indicators.csv")
        if os.path.exists(file_path):
            return pd.read_csv(file_path, index_col=0, parse_dates=True)
        else:
            logger.warning("No saved macro data found")
            return None

if __name__ == "__main__":
    collector = IndianMarketDataCollector()

    # Define date range for historical data (last 2 years)
    end_date = datetime.now().date()
    start_date = end_date - timedelta(days=2*365)

    logger.info(f"Fetching stock data from {start_date} to {end_date}")

    # Fetch stock data (commented out to avoid long runtime in this example)
    # collector.fetch_all_stocks_data(start_date, end_date)

    # Fetch macro-economic data
    collector.fetch_macro_data_india()

    logger.info("Data collection completed.")

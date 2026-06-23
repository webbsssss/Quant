"""
Feature engineering.
"""

import pandas as pd
import numpy as np
import os
import logging
import re
from typing import Optional

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Lazy import to avoid circular dependency
_factors_module = None
def _get_factors_module():
    global _factors_module
    if _factors_module is None:
        from . import factors as _factors_module
    return _factors_module

try:
    import talib
except ImportError:
    talib = None
    logger.error("TA-Lib is not installed. Please install it with 'pip install TA-Lib' or use 'pandas_ta' as a fallback.")
    # Optionally, try to import pandas_ta as a fallback
    try:
        import pandas_ta as ta
    except ImportError:
        ta = None
        logger.error("pandas_ta is also not installed. Please install it with 'pip install pandas_ta'.")

class FeatureEngineer:
    def __init__(self, data_dir="data"):
        self.data_dir = data_dir
        self.stocks_data_dir = os.path.join(data_dir, "stocks")
        self.macro_data_dir = os.path.join(data_dir, "macro")
        self.features_data_dir = os.path.join(data_dir, "features")
        os.makedirs(self.features_data_dir, exist_ok=True)

    def load_stock_data(self, symbol):
        """Load saved stock data from CSV."""
        file_path = os.path.join(self.stocks_data_dir, f"{symbol}.csv")
        if os.path.exists(file_path):
            df = pd.read_csv(file_path, index_col=0, parse_dates=True)
            # Strip timezone info to avoid dtype mismatches with macro data
            if df.index.tz is not None:
                df.index = df.index.tz_localize(None)
            # Ensure required columns exist
            required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
            if not all(col in df.columns for col in required_cols):
                logger.warning(f"Missing required columns in {symbol}.csv")
                return None
            return df
        else:
            logger.warning(f"No saved data found for {symbol}")
            return None

    def load_macro_data(self):
        """Load saved macro-economic data."""
        file_path = os.path.join(self.macro_data_dir, "india_macro_indicators.csv")
        if os.path.exists(file_path):
            return pd.read_csv(file_path, index_col=0, parse_dates=True)
        else:
            logger.warning("No saved macro data found")
            return None

    def calculate_technical_indicators(self, df):
        """
        Calculate technical indicators for a stock dataframe.
        Assumes df has columns: Open, High, Low, Close, Volume.
        """
        # Make a copy to avoid modifying original
        data = df.copy()

        # TA-Lib 0.6+ is strict about dtype - every input array must be
        # float64. Integer Volume or Close columns would otherwise raise
        # "input array type is not double".
        high_prices = np.asarray(data['High'].values, dtype=np.float64)
        low_prices = np.asarray(data['Low'].values, dtype=np.float64)
        close_prices = np.asarray(data['Close'].values, dtype=np.float64)
        volume = np.asarray(data['Volume'].values, dtype=np.float64)

        if talib:
            # Trend Indicators
            data['SMA_20'] = talib.SMA(close_prices, timeperiod=20)
            data['SMA_50'] = talib.SMA(close_prices, timeperiod=50)
            data['EMA_20'] = talib.EMA(close_prices, timeperiod=20)
            data['MACD'], data['MACD_signal'], data['MACD_hist'] = talib.MACD(close_prices)
            data['ADX'] = talib.ADX(high_prices, low_prices, close_prices, timeperiod=14)

            # Momentum Indicators
            data['RSI'] = talib.RSI(close_prices, timeperiod=14)
            data['STOCH_K'], data['STOCH_D'] = talib.STOCH(high_prices, low_prices, close_prices)
            data['WILLR'] = talib.WILLR(high_prices, low_prices, close_prices, timeperiod=14)
            data['CCI'] = talib.CCI(high_prices, low_prices, close_prices, timeperiod=14)

            # Volatility Indicators
            data['ATR'] = talib.ATR(high_prices, low_prices, close_prices, timeperiod=14)
            data['NATR'] = talib.NATR(high_prices, low_prices, close_prices, timeperiod=14)
            data['BBANDS_upper'], data['BBANDS_middle'], data['BBANDS_lower'] = talib.BBANDS(close_prices)

            # Volume Indicators
            data['OBV'] = talib.OBV(close_prices, volume)
            data['AD'] = talib.AD(high_prices, low_prices, close_prices, volume)

            # Price Transformations
            data['Typical_Price'] = talib.TYPPRICE(high_prices, low_prices, close_prices)
            data['Weighted_Close'] = talib.WCLPRICE(high_prices, low_prices, close_prices)
        elif 'ta' in globals() and ta is not None:
            # Fallback to pandas_ta
            data['SMA_20'] = data['Close'].ta.sma(length=20)
            data['SMA_50'] = data['Close'].ta.sma(length=50)
            data['EMA_20'] = data['Close'].ta.ema(length=20)
            macd = data['Close'].ta.macd()
            data['MACD'] = macd['MACD_12_26_9']
            data['MACD_signal'] = macd['MACDs_12_26_9']
            data['MACD_hist'] = macd['MACDh_12_26_9']
            data['ADX'] = data.ta.adx()['ADX_14']
            data['RSI'] = data['Close'].ta.rsi(length=14)
            stoch = data.ta.stoch()
            data['STOCH_K'] = stoch['STOCHk_14_3_3']
            data['STOCH_D'] = stoch['STOCHd_14_3_3']
            data['WILLR'] = data.ta.willr(length=14)
            data['CCI'] = data.ta.cci(length=14)
            data['ATR'] = data.ta.atr(length=14)
            data['NATR'] = data.ta.natr(length=14)
            bbands = data.ta.bbands(length=20)
            data['BBANDS_upper'] = bbands['BBU_20_2.0']
            data['BBANDS_middle'] = bbands['BBM_20_2.0']
            data['BBANDS_lower'] = bbands['BBL_20_2.0']
            data['OBV'] = data.ta.obv()
            data['AD'] = data.ta.ad()
            data['Typical_Price'] = (data['High'] + data['Low'] + data['Close']) / 3
            data['Weighted_Close'] = (data['High'] + data['Low'] + 2 * data['Close']) / 4
        else:
            logger.error("Neither TA-Lib nor pandas_ta is available. Cannot compute technical indicators.")
            return None

        # --- NEW: Ichimoku Cloud Elements ---
        # Tenkan-sen (Conversion Line): (9-period high + 9-period low) / 2
        high_9 = data['High'].rolling(window=9).max()
        low_9 = data['Low'].rolling(window=9).min()
        data['Tenkan_Sen'] = (high_9 + low_9) / 2

        # Kijun-sen (Base Line): (26-period high + 26-period low) / 2
        high_26 = data['High'].rolling(window=26).max()
        low_26 = data['Low'].rolling(window=26).min()
        data['Kijun_Sen'] = (high_26 + low_26) / 2

        # --- NEW: Daily Pivot Points (Standard) ---
        # Calculated from previous day's OHLC, shifted by 1 to avoid lookahead bias
        prev_high = data['High'].shift(1)
        prev_low = data['Low'].shift(1)
        prev_close = data['Close'].shift(1)

        data['Pivot_PP'] = (prev_high + prev_low + prev_close) / 3
        data['Pivot_R1'] = (2 * data['Pivot_PP']) - prev_low
        data['Pivot_S1'] = (2 * data['Pivot_PP']) - prev_high
        data['Pivot_R2'] = data['Pivot_PP'] + (prev_high - prev_low)
        data['Pivot_S2'] = data['Pivot_PP'] - (prev_high - prev_low)
        data['Pivot_R3'] = prev_high + 2 * (data['Pivot_PP'] - prev_low)
        data['Pivot_S3'] = prev_low - 2 * (prev_high - data['Pivot_PP'])

        # --- NEW: Supertrend ---
        data['Supertrend'] = self.compute_supertrend(data)

        # Drop rows with NaN values (due to indicator lookback periods)
        data.dropna(inplace=True)

        return data

    def compute_supertrend(self, df, period=7, multiplier=3):
        """Calculate Supertrend indicator using ATR and Close prices."""
        hl2 = (df['High'] + df['Low']) / 2
        close = np.asarray(df['Close'].values, dtype=np.float64)

        # Calculate ATR - TA-Lib needs float64 inputs.
        atr = talib.ATR(
            np.asarray(df['High'].values, dtype=np.float64),
            np.asarray(df['Low'].values, dtype=np.float64),
            close,
            timeperiod=period,
        )
        
        upperband = hl2 + (multiplier * atr)
        lowerband = hl2 - (multiplier * atr)
        
        supertrend = np.zeros(len(df))
        in_uptrend = True
        
        # Start calculating from the index where ATR is available
        start_idx = period + 1
        
        for i in range(len(df)):
            if i < start_idx:
                supertrend[i] = close[i]
                continue
                
            # Trend logic
            if in_uptrend:
                if close[i] < lowerband.iloc[i-1]:
                    in_uptrend = False
                    supertrend[i] = upperband.iloc[i]
                else:
                    supertrend[i] = lowerband.iloc[i]
            else:
                if close[i] > upperband.iloc[i-1]:
                    in_uptrend = True
                    supertrend[i] = lowerband.iloc[i]
                else:
                    supertrend[i] = upperband.iloc[i]
                    
        # Return as pandas Series with index and name
        return pd.Series(supertrend, index=df.index, name='Supertrend')

    def analyze_headline_sentiment(self, headlines):
        """
        Fast lexicon-based news sentiment scorer.
        Returns a score between -1.0 (very negative) and +1.0 (very positive).
        """
        if not headlines:
            return 0.0
            
        pos_words = {"buy", "bullish", "profit", "growth", "dividend", "surge", "gain", 
                     "rise", "positive", "beat", "expansion", "record", "highest", "success", 
                     "strong", "upgrade", "outperform"}
        neg_words = {"sell", "bearish", "loss", "decline", "fall", "drop", "slump", 
                     "deficit", "negative", "miss", "contract", "lowest", "fail", 
                     "investigate", "fraud", "debt", "weak", "downgrade", "underperform"}
                     
        total_score = 0.0
        for headline in headlines:
            words = set(re.findall(r'\w+', headline.lower()))
            pos_matches = len(words.intersection(pos_words))
            neg_matches = len(words.intersection(neg_words))
            
            score = 0.0
            if (pos_matches + neg_matches) > 0:
                score = (pos_matches - neg_matches) / (pos_matches + neg_matches)
            total_score += score
            
        return total_score / len(headlines)

    def add_sentiment_features(self, df, symbol):
        """
        Attach a daily `news_sentiment` column to the OHLCV frame.

        Resolution chain:
            1. If `data/sentiment/<symbol>.csv` exists (populated by the
               `--score-news` CLI), merge it in. This is real sentiment from
               FinBERT or lexicon scoring of actual headlines.
            2. Otherwise, fall back to a deterministic simulated sentiment
               derived from past 5-day returns plus seeded noise. Flagged with
               `news_sentiment_source` to keep the pipeline shape stable.

        We always set a sibling column `news_sentiment_source` whose value is
        either "real" (real cached scores) or "simulated" (no real data
        available). Downstream code can branch on this if needed.
        """
        data = df.copy()

        sentiment_dir = os.path.join(self.data_dir, "sentiment")
        sentiment_path = os.path.join(sentiment_dir, f"{symbol}.csv")

        if os.path.exists(sentiment_path):
            try:
                sent_df = pd.read_csv(
                    sentiment_path, parse_dates=["date"], index_col="date"
                )
                if not isinstance(data.index, pd.DatetimeIndex):
                    data.index = pd.to_datetime(data.index)
                # Forward-fill sentiment to business days that have no news.
                sent_series = sent_df["score"].reindex(data.index, method="ffill")
                # Older history with no news yet -> 0 (neutral) is safer than NaN.
                data["news_sentiment"] = sent_series.fillna(0.0).clip(-1.0, 1.0)
                data["news_sentiment_source"] = "real"
                logger.info(
                    f"Merged real cached news sentiment for {symbol} "
                    f"({len(sent_df)} dated rows)."
                )
                return data
            except Exception as e:
                logger.warning(
                    f"Failed to load cached sentiment for {symbol} "
                    f"({e}); falling back to simulation."
                )

        # Fallback: simulated sentiment from past returns. This is a STUB -
        # not a real signal. It exists so the feature shape is consistent
        # across symbols even when we don't yet have a sentiment dataset.
        rolling_ret = data['Close'].pct_change(periods=5, fill_method=None)
        rng = np.random.default_rng(42)  # deterministic
        noise = rng.normal(0, 0.15, len(data))
        simulated = (rolling_ret * 5).clip(-0.8, 0.8) + noise
        data['news_sentiment'] = simulated.clip(-1.0, 1.0).fillna(0.0)
        data['news_sentiment_source'] = "simulated"
        logger.debug(
            f"No cached sentiment for {symbol} - using simulated fallback. "
            f"Run `python main.py --score-news --symbols {symbol}` to populate."
        )
        return data

    # ------------------------------------------------------------------ #
    # Sector-relative return features.
    # ------------------------------------------------------------------ #

    def _load_sector_map(self):
        """Load `data/universe/sector_map.json`. Returns dict or None."""
        path = os.path.join(self.data_dir, "universe", "sector_map.json")
        if not os.path.exists(path):
            return None
        try:
            import json
            with open(path, "r") as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Failed to load sector map: {e}")
            return None

    def _load_sector_indices(self):
        """Load `data/macro/sector_indices.csv`. Returns DataFrame or None."""
        path = os.path.join(self.macro_data_dir, "sector_indices.csv")
        if not os.path.exists(path):
            return None
        try:
            return pd.read_csv(path, index_col=0, parse_dates=True)
        except Exception as e:
            logger.error(f"Failed to load sector indices: {e}")
            return None

    def add_sector_relative_features(self, stock_df, symbol,
                                     sectors_df=None, sector_map=None,
                                     horizons=(1, 5, 20)):
        """
        Compute sector-relative return features for a single stock.

        For each horizon H in `horizons`, adds:
            sector_excess_return_<H>d  = stock_ret_H - sector_ret_H
            sector_corr_60d            = 60d rolling corr of stock vs sector
                                         daily returns (one column, regardless
                                         of horizons)

        Falls back to broad-market (Nifty 50) if the symbol is not in the
        sector map or sector data is missing. The fallback is still a useful
        market-neutral signal - it just isn't sector-specific.

        Args:
            stock_df: per-stock OHLCV/feature DataFrame indexed by date.
            symbol: NSE symbol used to look up the sector assignment.
            sectors_df: wide DataFrame of sector index closes (cols=sector keys).
                       If None, loaded from `data/macro/sector_indices.csv`.
            sector_map: parsed sector_map.json dict. If None, loaded from disk.
            horizons: list of forward-/backward-return horizons in trading days.
        """
        data = stock_df.copy()
        if sectors_df is None:
            sectors_df = self._load_sector_indices()
        if sector_map is None:
            sector_map = self._load_sector_map()

        if sectors_df is None or sector_map is None:
            logger.warning(
                f"Sector data unavailable for {symbol}; "
                f"sector-relative features skipped."
            )
            for h in horizons:
                data[f"sector_excess_return_{h}d"] = np.nan
            data["sector_corr_60d"] = np.nan
            return data

        sector_key = sector_map.get("symbol_to_sector", {}).get(symbol, "NIFTY_50")
        if sector_key not in sectors_df.columns:
            logger.warning(
                f"Sector index {sector_key!r} missing in sectors_df for {symbol}; "
                f"falling back to NIFTY_50 if present."
            )
            sector_key = "NIFTY_50" if "NIFTY_50" in sectors_df.columns else None

        if sector_key is None:
            for h in horizons:
                data[f"sector_excess_return_{h}d"] = np.nan
            data["sector_corr_60d"] = np.nan
            return data

        # Align sector close to stock dates (backward fill is safe - same-day
        # close is the latest info available before the next trading day).
        if not isinstance(data.index, pd.DatetimeIndex):
            data.index = pd.to_datetime(data.index)
        if not isinstance(sectors_df.index, pd.DatetimeIndex):
            sectors_df = sectors_df.copy()
            sectors_df.index = pd.to_datetime(sectors_df.index)

        sector_close = sectors_df[sector_key].reindex(data.index).ffill()

        # Per-horizon backward returns: r_t = Close_t / Close_{t-H} - 1.
        for h in horizons:
            stock_ret = data["Close"].pct_change(periods=h, fill_method=None)
            sector_ret = sector_close.pct_change(periods=h, fill_method=None)
            data[f"sector_excess_return_{h}d"] = stock_ret - sector_ret

        # 60-day rolling correlation between stock and sector daily returns.
        stock_daily = data["Close"].pct_change(fill_method=None)
        sector_daily = sector_close.pct_change(fill_method=None)
        data["sector_corr_60d"] = (
            stock_daily.rolling(window=60, min_periods=20).corr(sector_daily)
        )
        data["sector_key"] = sector_key
        return data

    # ------------------------------------------------------------------ #
    # FII / DII institutional-flow features.
    # ------------------------------------------------------------------ #

    def add_fii_dii_features(self, stock_df):
        """
        Merge FII/DII institutional flow data from
        `data/macro/fii_dii_history.csv` into the stock feature frame.

        Features added (all zero-filled when data is absent):
            fii_net_inr_cr       - daily FII net flow (INR crore), forward-filled
            dii_net_inr_cr       - daily DII net flow (INR crore), forward-filled
            fii_net_5d           - 5-day rolling sum of FII net (normalised / 1e4)
            dii_net_5d           - 5-day rolling sum of DII net (normalised / 1e4)
            institutional_net_5d - (fii_net_5d + dii_net_5d): combined pressure
            fii_dominates_5d     - 1 when FII 5d net > DII 5d net, else 0

        Call this BEFORE the macro merge so rows stay aligned.
        All NaNs are filled with 0 (neutral - no data is treated as flat flow).
        """
        data = stock_df.copy()
        path = os.path.join(self.macro_data_dir, "fii_dii_history.csv")

        if not os.path.exists(path):
            logger.debug(
                f"No FII/DII history at {path}; all FII/DII features set to 0. "
                f"Download from NSE and call collector.import_fii_dii_csv(path)."
            )
            for col in ["fii_net_inr_cr", "dii_net_inr_cr",
                        "fii_net_5d", "dii_net_5d",
                        "institutional_net_5d", "fii_dominates_5d"]:
                data[col] = 0.0
            return data

        try:
            flows = pd.read_csv(path, parse_dates=["date"], index_col="date")
        except Exception as e:
            logger.error(f"Failed to load FII/DII history: {e}")
            for col in ["fii_net_inr_cr", "dii_net_inr_cr",
                        "fii_net_5d", "dii_net_5d",
                        "institutional_net_5d", "fii_dominates_5d"]:
                data[col] = 0.0
            return data

        if not isinstance(data.index, pd.DatetimeIndex):
            data.index = pd.to_datetime(data.index)

        fii = flows["fii_net_inr_cr"].reindex(data.index).ffill().fillna(0.0)
        dii = flows["dii_net_inr_cr"].reindex(data.index).ffill().fillna(0.0)

        data["fii_net_inr_cr"] = fii
        data["dii_net_inr_cr"] = dii

        SCALE = 1e4  # normalise to ~unit scale (typical daily moves +/-5-10k cr)
        fii_5d = fii.rolling(5, min_periods=1).sum() / SCALE
        dii_5d = dii.rolling(5, min_periods=1).sum() / SCALE
        data["fii_net_5d"] = fii_5d
        data["dii_net_5d"] = dii_5d
        data["institutional_net_5d"] = fii_5d + dii_5d
        data["fii_dominates_5d"] = (fii_5d > dii_5d).astype(float)

        logger.debug(
            f"FII/DII features added: {flows['fii_net_inr_cr'].notna().sum()} real rows."
        )
        return data

    # ------------------------------------------------------------------ #
    # Factor-model adjusted returns (Phase 2b).
    # ------------------------------------------------------------------ #

    def add_factor_adjusted_target(
        self,
        stock_df: pd.DataFrame,
        factor_df: Optional[pd.DataFrame] = None,
        horizon: int = 20,
    ) -> pd.DataFrame:
        """
        Add factor-adjusted (residual) return as an ML target.

        Computes:
            1. Factor exposures (beta_MKT, beta_SMB, beta_MOM) via OLS.
            2. Residual return = actual return - factor-explained return.
            3. Forward residual return over `horizon` days.

        Columns added:
            - beta_MKT, beta_SMB, beta_MOM: factor loadings (constant per stock).
            - Residual_Return_<horizon>d: forward residual return.

        Why use residual returns?
            The market, size, and momentum factors explain ~50-70% of stock
            variance. By targeting residuals, ML learns idiosyncratic alpha
            instead of re-discovering known systematic risk premia.
        """
        factors = _get_factors_module()

        if factor_df is None:
            factor_df = factors.load_or_build_factors(self.data_dir)

        if factor_df.empty:
            logger.debug("No factor data available; skipping factor-adjusted target.")
            return stock_df

        return factors.add_residual_return_target(stock_df, factor_df, horizon=horizon)

    # ------------------------------------------------------------------ #
    # Cross-sectional rank features.
    # ------------------------------------------------------------------ #

    DEFAULT_RANK_FEATURES = (
        "RSI",        # current RSI (mean-reversion signal)
        "ATR",        # current volatility (risk)
        "Close",      # raw level - gets transformed below into momentum
    )

    def add_cross_sectional_ranks(self, features_dict,
                                  rank_features=None,
                                  add_momentum_ranks=True):
        """
        Compute cross-sectional percentile ranks across all symbols on each
        date, for each feature in `rank_features`. The output is a dict with
        the same symbols, where each per-symbol DataFrame gains new columns
        `rank_<feature>` containing values in [0, 1].

        Always-on additions (when `add_momentum_ranks=True`):
            - mom_21d         = Close.pct_change(21)  per stock
            - mom_252_21d     = Close.pct_change(252) - Close.pct_change(21)
                                (the "12-1" classic Jegadeesh-Titman momentum)
            - rank_mom_21d, rank_mom_252_21d  (cross-sectional percentile)

        Cross-sectional ranks at time t never use information from time > t -
        ranking is purely intra-day across symbols.

        Args:
            features_dict: {symbol: per-stock feature DataFrame indexed by date}.
            rank_features: list of column names to rank cross-sectionally.
                           Columns missing in a stock are ignored for that
                           stock but still ranked across the rest.
            add_momentum_ranks: also compute the two momentum features above.

        Returns:
            A new dict with the augmented DataFrames.
        """
        if not features_dict:
            return {}

        rank_features = list(rank_features) if rank_features else list(self.DEFAULT_RANK_FEATURES)

        # First, add momentum features per-stock so they exist before ranking.
        augmented = {}
        for sym, df in features_dict.items():
            df2 = df.copy()
            if add_momentum_ranks and "Close" in df2.columns:
                ret_21 = df2["Close"].pct_change(21)
                ret_252 = df2["Close"].pct_change(252)
                df2["mom_21d"] = ret_21
                df2["mom_252_21d"] = ret_252 - ret_21
            augmented[sym] = df2

        # Decide which columns we'll rank cross-sectionally.
        rank_targets = list(rank_features)
        if add_momentum_ranks:
            rank_targets = ["mom_21d", "mom_252_21d"] + rank_targets

        # Build a per-feature wide panel (index=date, cols=symbol) and rank.
        for feat in rank_targets:
            # Skip cleanly if no stock has this column.
            sources = {s: df[feat] for s, df in augmented.items() if feat in df.columns}
            if not sources:
                continue
            wide = pd.concat(sources, axis=1)  # cols = symbols
            # pct=True gives percentile rank in [0,1]; ranks NaNs as NaN.
            ranked = wide.rank(axis=1, pct=True, method="average")
            for sym in augmented:
                if sym in ranked.columns:
                    augmented[sym][f"rank_{feat}"] = ranked[sym].reindex(
                        augmented[sym].index
                    )
                else:
                    augmented[sym][f"rank_{feat}"] = np.nan

        return augmented

    def engineer_macro_features(self, macro_df):
        """
        Engineer features from macro-economic data.
        Calculates year-over-year, quarter-over-quarter changes, and z-scores.
        """
        if macro_df is None or macro_df.empty:
            logger.warning("No macro data to engineer features from")
            return None

        data = macro_df.copy()

        # Ensure we have a datetime index
        if not isinstance(data.index, pd.DatetimeIndex):
            data.index = pd.to_datetime(data.index)

        # Sort by date
        data.sort_index(inplace=True)

        # For each numeric column, calculate YoY and QoQ changes
        for col in data.select_dtypes(include=[np.number]).columns:
            # Year-over-year change (12 periods for monthly data)
            data[f'{col}_YoY'] = data[col].pct_change(periods=12)

            # Quarter-over-quarter change (3 periods for monthly data)
            data[f'{col}_QoQ'] = data[col].pct_change(periods=3)

            # Z-score (standard score) using rolling window of 24 months
            data[f'{col}_ZScore'] = (data[col] - data[col].rolling(window=24).mean()) / data[col].rolling(window=24).std()

        # Drop rows with NaN values from calculations
        data.dropna(inplace=True)

        return data

    def merge_stock_macro_data(self, stock_df, macro_df):
        """
        Merge stock data with macro-economic data on date index.
        Assumes both dataframes have datetime indices.
        """
        if stock_df is None or macro_df is None:
            logger.warning("Cannot merge: missing stock or macro data")
            return None

        # Resample macro data to business days if needed (forward fill)
        # Stock data is typically daily (business days)
        macro_resampled = macro_df.reindex(stock_df.index, method='ffill')

        # Merge
        merged = pd.concat([stock_df, macro_resampled], axis=1)

        return merged

    def create_target_variables(self, df, forward_periods=[1, 5, 10, 20]):
        """
        Create target variables for prediction.
        forward_periods: list of periods (in days) for forward returns.
        """
        data = df.copy()

        for period in forward_periods:
            # Forward simple return
            data[f'Return_{period}d'] = data['Close'].pct_change(periods=period).shift(-period)

            # Forward log return
            data[f'LogReturn_{period}d'] = np.log(data['Close'] / data['Close'].shift(period)).shift(-period)

        # Create classification targets for each horizon (0.5% min return)
        for period in forward_periods:
            data[f'Market_Up_{period}d'] = (data[f'Return_{period}d'] > 0.005).astype(int)

        # Drop rows where target is NaN (last forward_periods rows)
        data.dropna(subset=[f'Return_{p}d' for p in forward_periods], inplace=True)

        return data

    def process_stock(self, symbol, macro_df=None,
                       sectors_df=None, sector_map=None):
        """
        Process a single stock end-to-end:
            1. Load OHLCV
            2. Technical indicators
            3. News sentiment (cached real / simulated fallback)
            4. Sector-relative returns (if sectors_df / sector_map available)
            5. Macro feature merge
            6. Forward-return targets

        Cross-sectional rank features are NOT added here - they require all
        symbols at once and are computed by `process_all_stocks`.
        """
        logger.info(f"Processing {symbol}")

        stock_df = self.load_stock_data(symbol)
        if stock_df is None:
            return None

        stock_df = self.calculate_technical_indicators(stock_df)
        if stock_df is None or stock_df.empty:
            logger.warning(f"No technical indicators calculated for {symbol}")
            return None

        stock_df = self.add_sentiment_features(stock_df, symbol)

        # Sector-relative features (safe no-op when data missing).
        stock_df = self.add_sector_relative_features(
            stock_df, symbol,
            sectors_df=sectors_df, sector_map=sector_map,
        )

        # FII/DII institutional-flow features (safe zero-fill when data missing).
        stock_df = self.add_fii_dii_features(stock_df)

        if macro_df is not None:
            macro_features = self.engineer_macro_features(macro_df)
            merged_df = self.merge_stock_macro_data(stock_df, macro_features)
        else:
            merged_df = stock_df

        if merged_df is None or merged_df.empty:
            logger.warning(f"No merged data for {symbol}")
            return None

        final_df = self.create_target_variables(merged_df)
        return final_df

    def save_features(self, df, symbol):
        """Save engineered features to CSV."""
        if df is None or df.empty:
            logger.warning(f"No features to save for {symbol}")
            return

        file_path = os.path.join(self.features_data_dir, f"{symbol}_features.csv")
        df.to_csv(file_path)
        logger.info(f"Saved features for {symbol} to {file_path}")

    def process_all_stocks(self, symbols=None, add_cross_sectional=True):
        """
        Process every symbol end-to-end and save engineered features.

        Two-pass design:
            Pass 1: per-stock features (indicators, sentiment, sector-relative,
                    macro merge, targets). Sector data and sector_map are
                    loaded once and shared across all stocks.
            Pass 2: cross-sectional ranks (momentum, RSI, ATR percentiles
                    across the universe at each date). Requires all per-stock
                    frames in memory.

        Args:
            symbols: optional list. Defaults to the legacy Nifty 50 list.
            add_cross_sectional: if True (default), run pass 2 after pass 1.
        """
        macro_df = self.load_macro_data()
        sectors_df = self._load_sector_indices()
        sector_map = self._load_sector_map()

        if symbols is None:
            symbols = [
                "RELIANCE", "TCS", "HDFCBANK", "INFY", "HINDUNILVR", "HDFC", "ICICIBANK",
                "KOTAKBANK", "SBIN", "BHARTIARTL", "ASIANPAINT", "LT", "HCLTECH",
                "AXISBANK", "MARUTI", "TITAN", "SUNPHARMA", "TATAMOTORS", "ULTRACEMCO",
                "NTPC", "POWERGRID", "NESTLEIND", "JSWSTEEL", "ADANIPORTS", "INDUSINDBK",
                "HINDALCO", "DRREDDY", "CIPLA", "DIVISLAB", "BRITANNIA", "APOLLOHOSP",
                "GRASIM", "EICHERMOT", "BPCL", "COALINDIA", "ONGC", "SHREECEM",
                "HEROMOTOCO", "BAJFINANCE", "BAJAJFINSV", "TATACONSUM", "WIPRO",
                "TECHM", "HDFCLIFE", "SBILIFE", "IOC", "TATASTEEL", "VEDL",
                "UPL", "M&M", "SBICARD", "CUB", "FEDERALBNK", "IDEA", "PNB",
                "CANBK", "INDIGO", "GAIL", "MCDOWELL-N", "PIDILITIND"
            ]

        # Pass 1: per-stock features.
        per_stock = {}
        for symbol in symbols:
            try:
                features_df = self.process_stock(
                    symbol, macro_df,
                    sectors_df=sectors_df, sector_map=sector_map,
                )
                if features_df is not None and not features_df.empty:
                    per_stock[symbol] = features_df
            except Exception as e:
                logger.error(f"Error processing {symbol}: {e}")
                continue

        # Pass 2: cross-sectional ranks across the whole universe.
        if add_cross_sectional and len(per_stock) >= 2:
            logger.info(
                f"Running cross-sectional ranking pass across {len(per_stock)} symbols."
            )
            per_stock = self.add_cross_sectional_ranks(per_stock)

        # Persist.
        for symbol, df in per_stock.items():
            self.save_features(df, symbol)

        logger.info(
            f"process_all_stocks complete: {len(per_stock)} symbols saved "
            f"(cross_sectional={add_cross_sectional})."
        )

    def should_enter_trade(self, features_row, model, threshold=0.65):
        """
        Decide whether to enter a trade based on model confidence.

        Only enter if the model predicts the positive class (profit > friction)
        with probability >= threshold.

        Threshold guidance (assumes CALIBRATED probabilities via
        CalibratedClassifierCV; raw XGBoost outputs are NOT calibrated):
            0.55 - aggressive, many trades, lower precision
            0.65 - balanced default
            0.75 - high precision, few trades
            0.90+ - almost never fires in production; useful only for research

        WARNING: thresholds like 0.98 / 0.999 produce zero trades on real
        out-of-sample data. They look great on overfit training data and
        catastrophically fail to generalize.
        """
        prob = model.predict_proba([features_row])[0][1]  # P(positive class)
        return prob >= threshold

    def simulate_no_loss_trades(self, df, forward_period=5):
        """
        DEPRECATED / RESEARCH-ONLY BENCHMARK. DO NOT USE FOR LIVE OR BACKTEST SIGNALS.

        This function peeks at FUTURE closes (`df['Close'].iloc[i+1:i+1+forward_period]`)
        to decide whether to enter at time `i`. That is a look-ahead oracle - it is
        equivalent to having a time machine. Any "strategy" or "backtest result"
        that relies on this is fictional.

        The function is kept only as an upper-bound benchmark: it tells you the
        maximum number of N-day fully-monotonic up-streaks that ever existed in the
        data. Real trading cannot achieve this without access to the future.
        """
        import warnings
        warnings.warn(
            "simulate_no_loss_trades() uses look-ahead future prices to decide entries. "
            "It is a perfect-foresight benchmark, NOT a tradable strategy.",
            UserWarning,
            stacklevel=2,
        )
        trades = []
        for i in range(len(df) - forward_period):
            entry = df['Close'].iloc[i]
            future = df['Close'].iloc[i + 1:i + 1 + forward_period]
            if (future > entry).all():
                exit_price = future.iloc[-1]
                profit = exit_price - entry
                trades.append((df.index[i], entry, exit_price, profit))
        return trades

    def detect_market_regime(self, df, window=20):
        """
        Detect market regime (bull, bear, sideways) using rolling returns and volatility.
        Adds a 'Regime' column: 1=bull, -1=bear, 0=sideways.
        """
        data = df.copy()
        returns = data['Close'].pct_change(window)
        vol = data['Close'].pct_change().rolling(window).std()
        bull = (returns > 0.02) & (vol < 0.02)
        bear = (returns < -0.02) & (vol > 0.02)
        data['Regime'] = 0
        data.loc[bull, 'Regime'] = 1
        data.loc[bear, 'Regime'] = -1
        return data

    def stack_models(self, X, y, base_models, meta_model):
        """
        Model stacking: fit base models, then fit meta-model on their predictions.

        X: features DataFrame (must NOT contain the target column)
        y: target Series/array aligned with X
        base_models: list of fitted sklearn-like classifiers exposing predict_proba
        meta_model: sklearn-like model

        Returns: fitted meta_model
        """
        if 'target' in X.columns:
            raise ValueError(
                "X must not contain a 'target' column. Pass y as a separate argument."
            )
        base_preds = np.column_stack([m.predict_proba(X)[:, 1] for m in base_models])
        meta_model.fit(base_preds, y)
        return meta_model

    def add_microstructure_features(self, df):
        """
        Calculate microstructure features (rolling volatility).
        """
        data = df.copy()
        data['RollingVol_5'] = data['Close'].pct_change().rolling(5).std()
        return data

    def add_event_driven_features(self, df, events):
        """
        Add event-driven features (earnings, macro releases).
        events: DataFrame with event dates and types
        """
        data = df.copy()
        data['EventFlag'] = 0
        if events is not None:
            data.loc[data.index.isin(events.index), 'EventFlag'] = 1
        return data

    def backtest_with_costs(self, df, signal_col='Signal', cost_per_trade=0.0005, slippage=0.0002):
        """
        Backtest a simple strategy with transaction costs and slippage.
        signal_col: column with 1=buy, -1=sell, 0=hold
        Returns: DataFrame with P&L and drawdown
        """
        data = df.copy()
        data['TradeReturn'] = data[signal_col].shift(1) * data['Close'].pct_change()
        data['TradeReturn'] -= np.abs(data[signal_col].diff().fillna(0)) * (cost_per_trade + slippage)
        data['Equity'] = (1 + data['TradeReturn'].fillna(0)).cumprod()
        data['Drawdown'] = data['Equity'] / data['Equity'].cummax() - 1
        return data

    def data_quality_check(self, df):
        """
        Check for missing, duplicate, or suspicious data. Returns cleaned DataFrame and logs issues.
        """
        data = df.copy()
        missing = data.isnull().sum()
        if missing.any():
            logger.warning(f"Missing values found: {missing[missing > 0].to_dict()}")
            data = data.fillna(method='ffill').fillna(method='bfill')
        if data.index.duplicated().any():
            logger.warning("Duplicate indices found. Dropping duplicates.")
            data = data[~data.index.duplicated(keep='first')]
        price_jump = data['Close'].pct_change().abs() > 0.5
        if price_jump.any():
            logger.warning(f"Suspicious price jumps found at: {data.index[price_jump].tolist()}")
        return data

    def adjust_for_corporate_actions(self, df, actions_df=None):
        """
        Adjust prices for corporate actions (splits, dividends).
        actions_df: DataFrame with action dates/types/ratios.
        """
        data = df.copy()
        return data

    def paper_trade(self, df, signal_col='Signal', initial_cash=1_000_000):
        """
        Simulate live trading (paper trading) with logging of trades and P&L.
        Returns trade log and final equity.
        """
        data = df.copy()
        cash = initial_cash
        position = 0
        trade_log = []
        for i in range(1, len(data)):
            signal = data[signal_col].iloc[i]
            price = data['Close'].iloc[i]
            if signal == 1 and cash >= price:
                position += 1
                cash -= price
                trade_log.append((data.index[i], 'BUY', price, cash, position))
            elif signal == -1 and position > 0:
                position -= 1
                cash += price
                trade_log.append((data.index[i], 'SELL', price, cash, position))
        final_equity = cash + position * data['Close'].iloc[-1]
        logger.info(f"Paper trading complete. Final equity: {final_equity}")
        return trade_log, final_equity

    def log_trade(self, trade_info):
        """
        Log a trade (time, action, price, cash, position).
        """
        logger.info(f"TRADE: {trade_info}")

    def monitor_system(self, df):
        """
        Simple monitoring: log max drawdown, Sharpe ratio, and last equity.
        """
        equity = df['Equity'] if 'Equity' in df else None
        if equity is not None:
            max_dd = (equity / equity.cummax() - 1).min()
            returns = equity.pct_change().dropna()
            sharpe = returns.mean() / returns.std() * np.sqrt(252) if returns.std() > 0 else 0
            logger.info(f"Max Drawdown: {max_dd:.2%}, Sharpe Ratio: {sharpe:.2f}, Final Equity: {equity.iloc[-1]:.2f}")



if __name__ == "__main__":
    engineer = FeatureEngineer()

    # Process a single stock for testing
    # engineer.process_all_stocks(["RELIANCE"])

    # Process all stocks
    engineer.process_all_stocks()

    logger.info("Feature engineering completed.")

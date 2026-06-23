"""
Configuration constants.
"""

import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# --- Data Collection ---
STOCK_UNIVERSE = [
    "RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK",
    "KOTAKBANK", "SBIN", "BHARTIARTL", "LT", "HCLTECH",
    "AXISBANK", "MARUTI", "TITAN", "SUNPHARMA", "TATAMOTORS",
    "NTPC", "POWERGRID", "NESTLEIND", "JSWSTEEL", "HINDUNILVR",
    "BAJFINANCE", "BAJAJFINSV", "WIPRO", "TECHM", "INDUSINDBK",
    "HINDALCO", "DRREDDY", "CIPLA", "DIVISLAB", "BRITANNIA",
    "APOLLOHOSP", "TATASTEEL", "COALINDIA", "ONGC", "ASIANPAINT",
    "ULTRACEMCO", "GRASIM", "EICHERMOT", "BPCL", "HEROMOTOCO",
    "TATACONSUM", "HDFCLIFE", "SBILIFE", "IOC", "M&M",
    "INDIGO", "GAIL", "PIDILITIND", "ADANIPORTS", "SHREECEM",
]

STARTER_SYMBOLS = ["RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK"]

# Extended, long-history liquid NSE universe for cross-sectional factor work.
# Curated for >= ~8y of continuous trading and high liquidity; recent IPOs and
# renamed tickers are intentionally excluded so momentum lookbacks and the
# walk-forward have clean history. Survivorship caveat: this is a current
# liquid set applied historically, which mildly flatters results - disclosed
# in the benchmark report.
STOCK_UNIVERSE_EXTENDED = [
    # Large-cap core
    "RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK", "KOTAKBANK", "SBIN",
    "BHARTIARTL", "LT", "HCLTECH", "AXISBANK", "MARUTI", "TITAN", "SUNPHARMA",
    "TATAMOTORS", "NTPC", "POWERGRID", "NESTLEIND", "JSWSTEEL", "HINDUNILVR",
    "BAJFINANCE", "BAJAJFINSV", "WIPRO", "TECHM", "INDUSINDBK", "HINDALCO",
    "DRREDDY", "CIPLA", "DIVISLAB", "BRITANNIA", "APOLLOHOSP", "TATASTEEL",
    "COALINDIA", "ONGC", "ASIANPAINT", "ULTRACEMCO", "GRASIM", "EICHERMOT",
    "BPCL", "HEROMOTOCO", "TATACONSUM", "HDFCLIFE", "SBILIFE", "IOC", "M&M",
    "GAIL", "PIDILITIND", "ADANIPORTS", "SHREECEM",
    # Financials / NBFC / insurance
    "PNB", "BANKBARODA", "CANBK", "IDFCFIRSTB", "FEDERALBNK", "CHOLAFIN",
    "ICICIPRULI", "ICICIGI", "MUTHOOTFIN", "LICHSGFIN", "PFC", "RECLTD",
    # Autos / ancillaries
    "TVSMOTOR", "BAJAJ-AUTO", "ASHOKLEY", "MOTHERSON", "BALKRISIND", "MRF",
    "BOSCHLTD",
    # Pharma / healthcare
    "LUPIN", "AUROPHARMA", "BIOCON", "TORNTPHARM", "ALKEM",
    # Consumer / staples / discretionary
    "DABUR", "MARICO", "COLPAL", "UBL", "DMART", "TRENT", "PAGEIND",
    # Industrials / capital goods / power
    "BEL", "HAL", "SIEMENS", "ABB", "HAVELLS", "VOLTAS", "TATAPOWER",
    "TORNTPOWER", "BHEL", "CUMMINSIND",
    # Metals / materials / chemicals
    "VEDL", "JINDALSTEL", "SAIL", "NMDC", "SRF", "UPL", "PIIND", "DEEPAKNTR",
    "AARTIIND", "ACC", "AMBUJACEM",
    # IT mid-cap
    "MPHASIS", "OFSS", "PERSISTENT", "COFORGE",
    # Misc liquid
    "INDHOTEL", "IRCTC", "CONCOR", "PETRONET", "INDUSTOWER", "BERGEPAINT",
    "GODREJCP", "DLF", "GODREJPROP", "OBEROIRLTY",
]

DEFAULT_HISTORY_YEARS = 3

# Mid/small-cap universe for the selection-alpha research swing. These are
# less efficient than large caps (where alpha is hardest), but carry higher
# impact costs and worse survivorship - handled via the mid-cap cost tier and
# disclosed in reports. Curated for long history; recent IPOs excluded.
STOCK_UNIVERSE_MIDSMALL = [
    # Banks / NBFC / financials
    "BANKINDIA", "UNIONBANK", "INDIANB", "MAHABANK", "IOB", "CENTRALBK",
    "KARURVYSYA", "RBLBANK", "MANAPPURAM", "M&MFIN", "SUNDARMFIN", "ABCAPITAL",
    "CANFINHOME", "IIFL", "PEL", "BAJAJHLDNG",
    # Auto ancillaries
    "EXIDEIND", "BHARATFORG", "ENDURANCE", "APOLLOTYRE", "CEATLTD", "ESCORTS",
    "SKFINDIA", "TIINDIA", "SUNDRMFAST", "SCHAEFFLER",
    # Pharma / healthcare
    "GLENMARK", "IPCALAB", "AJANTPHARM", "LAURUSLABS", "NATCOPHARM", "GRANULES",
    "JBCHEPHARM", "ABBOTINDIA", "PFIZER", "SANOFI", "FORTIS", "METROPOLIS",
    "LALPATHLAB", "SYNGENE", "APLLTD",
    # Chemicals / fertilisers
    "TATACHEM", "NAVINFLUOR", "ATUL", "VINATIORGA", "ALKYLAMINE", "BALRAMCHIN",
    "COROMANDEL", "CHAMBLFERT", "GNFC", "DEEPAKFERT", "GHCL", "CASTROLIND",
    "FINEORG", "JYOTHYLAB",
    # Industrials / capital goods / infra
    "THERMAX", "AIAENG", "KEI", "POLYCAB", "FINCABLES", "CARBORUNIV",
    "GRINDWELL", "TIMKEN", "KALPATPOWR", "KEC", "NBCC", "RITES", "IRCON",
    "ENGINERSIN", "BEML", "GESHIP", "COCHINSHIP", "GMRINFRA",
    # Cement
    "JKCEMENT", "RAMCOCEM", "DALBHARAT", "BIRLACORPN", "JKLAKSHMI",
    # Consumer / durables / retail / media
    "JUBLFOOD", "EMAMILTD", "BATAINDIA", "RELAXO", "VGUARD", "CROMPTON",
    "WHIRLPOOL", "BLUESTARCO", "TTKPRESTIG", "RAJESHEXPO", "KPRMILL",
    "TRIDENT", "RAYMOND", "PVRINOX", "SUNTV", "ZEEL",
    # Energy / gas / utilities
    "MGL", "IGL", "GSPL", "GUJGASLTD", "AEGISCHEM", "GULFOILLUB", "OIL",
    "NHPC", "SJVN", "TATACOMM",
    # IT mid-cap
    "LTTS", "MASTEK", "SONATSOFTW", "BIRLASOFT", "CYIENT", "ZENSARTECH",
    "INTELLECT", "TANLA", "NEWGEN",
    # Realty / hotels
    "PRESTIGE", "BRIGADE", "SOBHA", "PHOENIXLTD", "SUNTECK", "EIHOTEL", "MHRIL",
]

# --- Feature Engineering ---
TECHNICAL_INDICATOR_PERIODS = {
    "sma_short": 20,
    "sma_long": 50,
    "ema": 20,
    "rsi": 14,
    "atr": 14,
    "adx": 14,
    "cci": 14,
    "willr": 14,
}

FORWARD_RETURN_HORIZONS = [1, 5, 10, 20]

MACRO_ROLLING_WINDOW = 24  # months

# --- ML Models ---
MODEL_TYPES_RETURN = ["xgboost", "random_forest", "decision_tree"]
MODEL_TYPES_REGIME = ["xgboost", "random_forest", "logistic_regression"]

PREDICTION_HORIZONS = [5, 10, 20]

TIMESERIES_CV_SPLITS = 5

XGBOOST_PARAM_GRID = {
    "n_estimators": [50, 100, 200],
    "max_depth": [4, 6, 8],
    "learning_rate": [0.01, 0.1, 0.2],
}

RF_PARAM_GRID = {
    "n_estimators": [50, 100, 200],
    "max_depth": [8, 10, 12],
    "min_samples_split": [2, 5, 10],
}

DT_PARAM_GRID = {
    "max_depth": [5, 10, 15, 20],
    "min_samples_split": [2, 5, 10],
}

LR_PARAM_GRID = {
    "C": [0.01, 0.1, 1, 10, 100],
    "penalty": ["l1", "l2"],
    "solver": ["liblinear"],
}

# --- Backtesting ---
INITIAL_CAPITAL = 1_000_000  # INR
COMMISSION_RATE = 0.0005     # 0.05% brokerage
SLIPPAGE_RATE = 0.0001       # 0.01% slippage
MAX_POSITION_SIZE = 0.10     # 10% of capital per position

# Indian market specific costs
STT_RATE = 0.001             # Securities Transaction Tax (delivery)
EXCHANGE_TXN_RATE = 0.0000345
SEBI_TURNOVER_RATE = 0.000001
GST_RATE = 0.18              # on brokerage

# --- ML classifier signal settings ---
# When USE_PRECISION_CLASSIFIER is True, the return model is a calibrated
# classifier and signals fire above CLASSIFIER_SIGNAL_THRESHOLD (a calibrated
# probability). This is a HIGH-PRECISION setting that trades infrequently - it
# is NOT a guarantee of profitability. The default pipeline uses regression
# (USE_PRECISION_CLASSIFIER = False), so this threshold is inert unless enabled.
USE_PRECISION_CLASSIFIER = False  # False = regression return model (default)
CLASSIFIER_SIGNAL_THRESHOLD = 0.60  # calibrated-probability cutoff when classifier is on
ROUND_TRIP_FRICTION = 0.005  # 0.5% round-trip costs and slippage cushion

# Calibrate classifier outputs via Platt scaling on time-aware folds.
# When True, `predict_proba` returns calibrated probabilities - a 0.65 output
# really does mean ~65% historical win rate. When False, outputs are raw
# XGBoost / RF scores which are NOT probabilities and thresholding them is
# essentially guessing.
CALIBRATE_PROBABILITIES = True
CALIBRATION_METHOD = "sigmoid"   # "sigmoid" (Platt) or "isotonic"
CALIBRATION_CV_FOLDS = 3

# --- Out-of-Sample Lockbox ---
# Window of data that the system is NOT ALLOWED to see during model training,
# hyperparameter tuning, or walk-forward backtesting. This is your single
# pre-live sanity check: when (and only when) you decide to go live, you
# unlock this window, run a single backtest on it, and compare to what
# walk-forward predicted. If those numbers diverge wildly, you don't trade.
#
# Set to None / None to disable. Format: ISO date strings ("YYYY-MM-DD").
# Recommended: lock the most recent 6 months until you actually need it.
OOS_LOCKBOX_START = None     # e.g. "2025-11-01"
OOS_LOCKBOX_END = None       # e.g. "2026-05-01"

# --- Risk Management ---
MAX_DRAWDOWN_LIMIT = 0.20    # stop trading if drawdown exceeds 20%
MAX_PORTFOLIO_EXPOSURE = 0.95
RISK_FREE_RATE = 0.065       # ~6.5% India 10Y govt bond yield

# --- Target Metrics ---
TARGET_WIN_RATE = 0.55
TARGET_PROFIT_FACTOR = 1.5
TARGET_SHARPE = 1.0
TARGET_MAX_DRAWDOWN = 0.20
TARGET_CALMAR = 0.5


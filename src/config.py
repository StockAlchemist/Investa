# -*- coding: utf-8 -*-
"""
-------------------------------------------------------------------------------
 Name:          config.py
 Purpose:       Configuration constants for the Investa Portfolio Dashboard.


 Author:        Google Gemini (Derived from portfolio_logic.py)

 Copyright:     (c) Investa Contributors 2025
 Licence:       MIT
-------------------------------------------------------------------------------
SPDX-License-Identifier: MIT
"""

import logging
import os
import platform
from datetime import date
from typing import Literal, Optional, cast
from dotenv import load_dotenv

# Load environment variables from .env file. `override=True` so .env wins over
# any stale shell exports (a long-lived terminal can hold outdated API keys).
load_dotenv(override=True)

# --- API Keys ---
# FMP API Key is managed here but can also be overridden by env
FMP_API_KEY = os.getenv("FMP_API_KEY")  # Prioritize ENV

# Gemini API Key for AI Stock Analysis
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Anthropic API key for Claude stock reviews (optional). Unset, the SDK uses the
# local `ant auth login` profile. Claude is used only when
# INVESTA_AI_REVIEW_PROVIDER=anthropic; see server/claude_reviews.py.
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")

# --- IBKR Configuration ---
IBKR_TOKEN = os.getenv("IBKR_TOKEN")
IBKR_QUERY_ID = os.getenv("IBKR_QUERY_ID")

# --- Thai SEC Open API ---
# Daily NAVs for Thai mutual funds (SSF/RMF). No commercial data provider
# carries these, so this is the only source for any fund held on SET.
# Free self-service subscription key from https://secopendata.sec.or.th/sec-open-apis
SEC_TH_API_KEY = os.getenv("SEC_TH_API_KEY")

# --- Bank of Thailand API ---
# The official THB rate, and the only source that reaches back before Apr 2005,
# where the ECB's reference rates begin for THB. A bearer token from
# https://portal.api.bot.or.th — issued per subscription, not per app, so an app
# with no approved API product gets a 403 rather than an empty result.
BOT_API_KEY = os.getenv("BOT_API_KEY")

# --- Tiingo ---
# US daily-price fallback for Yahoo and an independent split-verification feed.
# Configure through Settings > API Keys or TIINGO_API_KEY in .env.
TIINGO_API_KEY = os.getenv("TIINGO_API_KEY")

# --- Authentication Configuration ---
# AUTH_SECRET_KEY is resolved below (after get_app_data_dir is defined):
# the AUTH_SECRET_KEY env var wins; otherwise a per-installation random key
# is generated and persisted under data/config/. There is deliberately no
# hardcoded fallback — a key in source lets anyone forge auth tokens.
AUTH_ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 43200  # 30 days

# httpOnly auth cookie for the web app (keeps the token out of JS-readable
# localStorage, hardening against XSS token theft). The native macOS/iOS apps
# keep using the Authorization: Bearer header. Secure is OFF by default so plain
# HTTP LAN/Tailscale access still works; set AUTH_COOKIE_SECURE=1 behind HTTPS.
AUTH_COOKIE_NAME = "access_token"
AUTH_COOKIE_SECURE = os.getenv("AUTH_COOKIE_SECURE", "0") == "1"
_samesite = os.getenv("AUTH_COOKIE_SAMESITE", "lax").lower()
if _samesite not in ("lax", "strict", "none"):
    _samesite = "lax"
# Typed as the literal Response.set_cookie expects (validated above).
AUTH_COOKIE_SAMESITE = cast(Literal["lax", "strict", "none"], _samesite)

# --- Cache Configuration ---
HISTORICAL_RAW_ADJUSTED_CACHE_PATH_PREFIX = "yf_portfolio_hist_raw_adjusted_v2"
DAILY_RESULTS_CACHE_PATH_PREFIX = (
    "yf_portfolio_daily_results"  # For daily calculated values
)
YFINANCE_CACHE_DURATION_HOURS = 24
FUNDAMENTALS_CACHE_DURATION_HOURS = (
    24  # Reduced from 3 months to ensure fresh screening metadata
)
CURRENT_QUOTE_CACHE_DURATION_MINUTES = 1  # For current stock/index quotes (prices, fx)
# How far back a cached quote may be resurrected when a live fetch misses a
# symbol. Long enough to carry the last completed session across a long weekend
# (Fri close -> Tue open), short enough that a quote can never be served
# indefinitely as if it were current.
QUOTE_BACKFILL_MAX_AGE_HOURS = 96
METADATA_CACHE_FILE_NAME = (
    "yf_metadata_cache.json"  # Long-lived cache for static data (Name, Currency)
)
METADATA_CACHE_DURATION_DAYS = 30
# How long a *failed* metadata fetch is honoured before it is retried. When
# yfinance returns nothing for a symbol we still persist an entry (all
# classification fields None) so a dead ticker can't stampede the API on every
# request. That placeholder must NOT live for METADATA_CACHE_DURATION_DAYS:
# every holding it covers falls into the allocation views' "Unknown" bucket,
# which silently misstates sector/country/asset-type weights — and the
# Rebalance Helper would price trades off those weights.
METADATA_PLACEHOLDER_RETRY_HOURS = 6
# Schema version for per-symbol metadata cache files.
# Bump when adding required fields; entries with a lower (or missing) version are
# treated as stale and re-fetched. History:
#   1 — initial (name, currency, sector, industry, quoteType)
#   2 — added 'exchange'
#   3 — added 'country' (foreign ADRs were misclassified without it)
#   4 — added 'exchangeTimezoneName' (1m bars were dated on the wrong clock)
METADATA_SCHEMA_VERSION = 4

# Currency of the exchange a Yahoo suffix names, used ONLY as a last resort when
# Yahoo metadata is unavailable for a symbol. A Yahoo symbol that reaches this
# table has already been normalized (map_to_yf_symbol turns share classes into
# dashes, BRK.B -> BRK-B), so a remaining dot always names an exchange.
# Deliberately absent: '.L'. London equities quote in GBp (pence), not GBP, and
# nothing downstream divides by 100 — refusing the symbol costs a quote, while
# guessing 'GBP' would overstate the position 100x.
EXCHANGE_SUFFIX_CURRENCY = {
    "AX": "AUD",  # Australia (ASX)
    "BK": "THB",  # Thailand (SET)
    "BR": "EUR",  # Belgium (Euronext Brussels)
    "DE": "EUR",  # Germany (XETRA)
    "F": "EUR",  # Germany (Frankfurt)
    "HK": "HKD",  # Hong Kong (HKEX)
    "JK": "IDR",  # Indonesia (IDX)
    "KL": "MYR",  # Malaysia (Bursa)
    "KS": "KRW",  # Korea (KOSPI)
    "KQ": "KRW",  # Korea (KOSDAQ)
    "MC": "EUR",  # Spain (BME)
    "MI": "EUR",  # Italy (Borsa Italiana)
    "NS": "INR",  # India (NSE)
    "NZ": "NZD",  # New Zealand (NZX)
    "PA": "EUR",  # France (Euronext Paris)
    "SI": "SGD",  # Singapore (SGX)
    "SS": "CNY",  # China (Shanghai)
    "SZ": "CNY",  # China (Shenzhen)
    "ST": "SEK",  # Sweden (Nasdaq Stockholm)
    "SW": "CHF",  # Switzerland (SIX)
    "T": "JPY",  # Japan (Tokyo)
    "TO": "CAD",  # Canada (TSX)
    "TW": "TWD",  # Taiwan (TWSE)
    "V": "CAD",  # Canada (TSX Venture)
    "VI": "EUR",  # Austria (Vienna)
}
AI_REVIEW_CACHE_TTL = 604800  # 1 week for AI stock analysis

# --- Logging Configuration ---
LOGGING_LEVEL = logging.INFO  # Default logging level for the application

# --- Application Name (used to build the cache/data directory paths) ---
APP_NAME = "Investa"  # Used by db_utils.py for the application data folder
APP_VERSION = "1.0.1"
ORG_NAME = "StockAlchemist"  # Used for cache path consistency

# --- Directory Names ---
DB_DIR = "db"
CACHE_DIR = "cache"
CONFIG_DIR = "config"  # Canonical location for user config files (<user_dir>/config/)
EXPORTS_DIR = "exports"
USERS_DIR = "users"
SCREENER_DIR = "screener"  # Dedicated public screener cache directory
SCREENER_DB_FILENAME = "screener_cache.db"  # Global AI/valuation screener cache


def get_app_data_dir() -> str:
    """
    Returns the centralized application data directory.
    - Updated to use Project Root 'data' folder for better portability and user isolation.
    """
    # Use 'data' directory in the project root
    # Project Structure: /src/server/main.py -> project_root/src/server/main.py
    # we want project_root/data

    current_file = os.path.abspath(__file__)
    # config.py is in src/, so go up one level to 'Investa' root
    project_root = os.path.dirname(os.path.dirname(current_file))

    data_path = os.path.join(project_root, "data")
    try:
        os.makedirs(data_path, exist_ok=True)
        return data_path
    except Exception:
        # Fallback to CWD if permission issues (though unlikely in execution env)
        return os.path.join(os.getcwd(), "data")


def _resolve_auth_secret_key() -> str:
    """Resolve the JWT signing key: env var first, else a persisted per-installation key.

    The persisted key lives at data/config/auth_secret.key (mode 0600) and is
    created on first run, so self-hosted setups work without any configuration
    while never sharing a signing key between installations.
    """
    env_key = os.getenv("AUTH_SECRET_KEY")
    if env_key:
        return env_key

    key_path = os.path.join(get_app_data_dir(), CONFIG_DIR, "auth_secret.key")
    try:
        with open(key_path, "r", encoding="utf-8") as f:
            key = f.read().strip()
        if key:
            return key
    except FileNotFoundError:
        pass

    import secrets

    key = secrets.token_hex(32)
    os.makedirs(os.path.dirname(key_path), exist_ok=True)
    fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(key)
    logging.info(
        "Generated new auth signing key at %s (set the AUTH_SECRET_KEY env var to override). "
        "Existing sessions are invalidated; users must log in again.",
        key_path,
    )
    return key


AUTH_SECRET_KEY = _resolve_auth_secret_key()


def get_app_cache_dir() -> Optional[str]:
    """
    Returns the centralized application cache directory (e.g. ~/Library/Caches/StockAlchemist/Investa).
    """
    # Resolve the platform-appropriate cache location.
    system = platform.system()
    home = os.path.expanduser("~")
    if system == "Darwin":
        path = os.path.join(home, "Library", "Caches", ORG_NAME, APP_NAME)
    elif system == "Windows":
        path = os.path.join(
            os.environ.get("LOCALAPPDATA", home), ORG_NAME, APP_NAME, "Cache"
        )
    else:  # Linux/Other
        path = os.path.join(home, ".cache", APP_NAME.lower())

    try:
        os.makedirs(path, exist_ok=True)
        return path
    except Exception:
        return None


# --- Debugging Flags ---
HISTORICAL_DEBUG_USD_CONVERSION = False
HISTORICAL_DEBUG_SET_VALUE = False
DEBUG_DATE_VALUE = date(2024, 2, 5)  # General debug date
HISTORICAL_DEBUG_DATE_VALUE = date(2025, 4, 29)  # Specific for historical calcs
HISTORICAL_DEBUG_SYMBOL = None

# --- Core Symbols ---
CASH_SYMBOL_CSV = "$CASH"  # Standardized cash symbol

# --- Define a constant for the aggregated cash account name in the holdings view ---
_AGGREGATE_CASH_ACCOUNT_NAME_ = "Cash"

# --- Caching Configuration ---
DEFAULT_CURRENT_CACHE_FILE_PATH = (
    "portfolio_cache_yf.json"  # Used by MarketDataProvider default for current quotes
)

# --- Yahoo Finance Mappings & Configuration ---
YFINANCE_INDEX_TICKER_MAP = {".DJI": "^DJI", "IXIC": "^IXIC", ".INX": "^GSPC"}
DEFAULT_INDEX_QUERY_SYMBOLS = list(YFINANCE_INDEX_TICKER_MAP.keys())

SYMBOL_MAP_TO_YFINANCE = {
    "FISV": "FI",  # Fiserv changed to FI in May 2023
    "FB": "META",  # Facebook changed to Meta
    "KFT": "KHC",  # Kraft Foods changed to KRFT then KHC
    "SNA": "SNA",  # Placeholder if needed
}

YFINANCE_EXCLUDED_SYMBOLS = set()
# {"VTSAX", "VTIAX"} # Example: Mutual funds often don't have good YF data
SHORTABLE_SYMBOLS = {"AAPL", "MSFT", "GOOG", "AMZN", "META", "TSLA", "NVDA"}

# A default *filename* for CSV operations — an export suggestion, an import
# example — not a data source. The databases are the data; see
# PORTFOLIO_DB_FILENAME below. `config_manager` seeds a new user's
# `transactions_file_csv_fallback` with it and nothing else reads it.
#
# It was defined twice, here and again in the "moved from main_gui.py" block
# below, which is exactly what the note this replaces warned against — the Qt
# UI's copy was pasted in with the rest when the desktop app was removed. Both
# said "my_transactions.csv", so nothing behaved differently.
DEFAULT_CSV = "my_transactions.csv"

# --- Calculation Method Configuration ---
# The history replays holdings chronologically; this is the only method (the
# per-date 'python' and 'numba' paths were removed on 9 Nov 2026). It stays a
# named constant because it is part of the daily-results cache key.
HISTORICAL_CALC_METHOD = "numba_chrono"

# --- Position Closing Tolerance ---
STOCK_QUANTITY_CLOSE_TOLERANCE = (
    1e-4  # Quantities smaller than this are considered closed
)

# --- Bar Chart Configuration ---
BAR_CHART_MAX_PERIODS_ANNUAL = 50
BAR_CHART_MAX_PERIODS_QUARTERLY = 60  # 15 years
BAR_CHART_MAX_PERIODS_MONTHLY = 120  # 10 years
BAR_CHART_MAX_PERIODS_WEEKLY = 260  # 5 years
BAR_CHART_MAX_PERIODS_DAILY = 365  # 1 year


# --- Dividend Chart Configuration ---
DIVIDEND_CHART_DEFAULT_PERIODS_ANNUAL = 10
DIVIDEND_CHART_DEFAULT_PERIODS_QUARTERLY = 12  # (3 years)
DIVIDEND_CHART_DEFAULT_PERIODS_MONTHLY = 24  # (2 years)

# --- Constants moved from main_gui.py ---
DEBOUNCE_INTERVAL_MS = (
    400  # Debounce interval for live table filtering (e.g., holdings table)
)
GLOBAL_DB_FILENAME = "global.db"
PORTFOLIO_DB_FILENAME = "portfolio.db"
MANUAL_OVERRIDES_FILENAME = "manual_overrides.json"
GUI_CONFIG_FILENAME = "gui_config.json"
DEFAULT_API_KEY = ""

# --- Asset Allocation & Symbol Settings ---
STANDARD_ASSET_TYPES = [
    "",  # Blank for 'not set'
    "STOCK",
    "ETF",
    "MUTUALFUND",
    "CURRENCY",
    "INDEX",
    "FUTURE",
    "OPTION",
    "CRYPTOCURRENCY",
    "Other",
]

STANDARD_SECTORS = sorted(
    list(
        set(
            [
                "",  # Blank for 'not set'
                "Other",
                "Basic Materials",
                "Communication Services",
                "Consumer Cyclical",
                "Consumer Defensive",
                "Energy",
                "Financial Services",
                "Healthcare",
                "Industrials",
                "Real Estate",
                "Technology",
                "Utilities",
                "Exchange-Traded Fund",
            ]
        )
    )
)

# Mapping of sectors to industries for dependent dropdowns
SECTOR_INDUSTRY_MAP = {
    "": [""],  # For when no sector is selected
    "Other": ["Other"],
    "Basic Materials": sorted(
        [
            "Agricultural Inputs",
            "Aluminum",
            "Building Materials",
            "Chemicals",
            "Coking Coal",
            "Copper",
            "Gold",
            "Lumber & Wood Production",
            "Other Industrial Metals & Mining",
            "Other Precious Metals & Mining",
            "Paper & Paper Products",
            "Silver",
            "Specialty Chemicals",
            "Steel",
            "Thematic",
        ]
    ),
    "Communication Services": sorted(
        [
            "Advertising Agencies",
            "Broadcasting",
            "Communication Equipment",
            "Electronic Gaming & Multimedia",
            "Entertainment",
            "Internet Content & Information",
            "Publishing",
            "Telecom Services",
            "Thematic",
        ]
    ),
    "Consumer Cyclical": sorted(
        [
            "Apparel Manufacturing",
            "Apparel Retail",
            "Auto & Truck Dealerships",
            "Auto Manufacturers",
            "Auto Parts",
            "Department Stores",
            "Footwear & Accessories",
            "Furnishings, Fixtures & Appliances",
            "Gambling",
            "Home Improvement Retail",
            "Internet Retail",
            "Leisure",
            "Lodging",
            "Luxury Goods",
            "Packaging & Containers",
            "Personal Services",
            "Recreational Vehicles",
            "Residential Construction",
            "Resorts & Casinos",
            "Restaurants",
            "Specialty Retail",
            "Textile Manufacturing",
            "Travel Services",
            "Thematic",
        ]
    ),
    "Consumer Defensive": sorted(
        [
            "Beverages - Brewers",
            "Beverages - Non-Alcoholic",
            "Beverages - Wineries & Distilleries",
            "Confectioners",
            "Discount Stores",
            "Education & Training Services",
            "Farm Products",
            "Food Distribution",
            "Grocery Stores",
            "Household & Personal Products",
            "Packaged Foods",
            "Pharmaceutical Retailers",
            "Tobacco",
            "Thematic",
        ]
    ),
    "Energy": sorted(
        [
            "Oil & Gas Drilling",
            "Oil & Gas E&P",
            "Oil & Gas Equipment & Services",
            "Oil & Gas Integrated",
            "Oil & Gas Midstream",
            "Oil & Gas Refining & Marketing",
            "Thermal Coal",
            "Uranium",
            "Thematic",
        ]
    ),
    "Exchange-Traded Fund": sorted(
        [
            "Broad Market - Emerging Markets",
            "Broad Market - International Developed",
            "Broad Market - US",
            "Commodity - Gold",
            "Commodity - Oil",
            "Commodity - Silver",
            "Dividend - Growth",
            "Dividend - High Yield",
            "Factor - Growth",
            "Factor - Low Volatility",
            "Factor - Momentum",
            "Factor - Quality",
            "Factor - Value",
            "Fixed Income - Corporate Bond",
            "Fixed Income - Government Bond (Long-Term)",
            "Fixed Income - Government Bond (Short-Term)",
            "Fixed Income - High-Yield Bond",
            "Fixed Income - Municipal Bond",
            "Sector - Communication Services",
            "Sector - Consumer Cyclical",
            "Sector - Consumer Defensive",
            "Sector - Energy",
            "Sector - Financials",
            "Sector - Healthcare",
            "Sector - Industrials",
            "Sector - Materials",
            "Sector - Real Estate",
            "Sector - Technology",
            "Sector - Utilities",
        ]
    ),
    "Financial Services": sorted(
        [
            "Asset Management",
            "Banks - Diversified",
            "Banks - Regional",
            "Capital Markets",
            "Credit Services",
            "Financial Conglomerates",
            "Financial Data & Stock Exchanges",
            "Insurance - Diversified",
            "Insurance - Life",
            "Insurance - Property & Casualty",
            "Insurance - Reinsurance",
            "Insurance Brokers",
            "Mortgage Finance",
            "Shell Companies",
            "Thematic",
        ]
    ),
    "Healthcare": sorted(
        [
            "Biotechnology",
            "Diagnostics & Research",
            "Drug Manufacturers - General",
            "Drug Manufacturers - Specialty & Generic",
            "Health Information Services",
            "Healthcare Plans",
            "Medical Care Facilities",
            "Medical Devices",
            "Medical Distribution",
            "Medical Instruments & Supplies",
            "Thematic",
        ]
    ),
    "Industrials": sorted(
        [
            "Aerospace & Defense",
            "Airlines",
            "Airport Services",
            "Building Products & Equipment",
            "Business Equipment & Supplies",
            "Conglomerates",
            "Construction & Engineering",
            "Consulting Services",
            "Electrical Equipment & Parts",
            "Farm & Heavy Construction Machinery",
            "Industrial Distribution",
            "Infrastructure Operations",
            "Integrated Freight & Logistics",
            "Marine Shipping",
            "Metal Fabrication",
            "Pollution & Treatment Controls",
            "Railroads",
            "Rental & Leasing Services",
            "Security & Protection Services",
            "Specialty Business Services",
            "Specialty Industrial Machinery",
            "Staffing & Employment Services",
            "Tools & Accessories",
            "Trucking",
            "Waste Management",
            "Thematic",
        ]
    ),
    "Real Estate": sorted(
        [
            "Real Estate - Development",
            "Real Estate - Diversified",
            "Real Estate Services",
            "REIT - Diversified",
            "REIT - Healthcare Facilities",
            "REIT - Hotel & Motel",
            "REIT - Industrial",
            "REIT - Mortgage",
            "REIT - Office",
            "REIT - Residential",
            "REIT - Retail",
            "REIT - Specialty",
            "Thematic",
        ]
    ),
    "Technology": sorted(
        [
            "Computer Hardware",
            "Consumer Electronics",
            "Electronic Components",
            "Electronics & Computer Distribution",
            "Information Technology Services",
            "Scientific & Technical Instruments",
            "Semiconductor Equipment & Materials",
            "Semiconductors",
            "Software - Application",
            "Software - Infrastructure",
            "Solar",
            "Thematic",
        ]
    ),
    "Utilities": sorted(
        [
            "Utilities - Diversified",
            "Utilities - Independent Power Producers",
            "Utilities - Regulated Electric",
            "Utilities - Regulated Gas",
            "Utilities - Regulated Water",
            "Utilities - Renewable",
            "Thematic",
        ]
    ),
}

CHART_MAX_SLICES = 10  # Max slices before grouping into 'Other' in pie charts
PIE_CHART_FIG_SIZE = (6.5, 4.25)  # Figure size for pie charts
PERF_CHART_FIG_SIZE = (7.5, 3.0)  # Figure size for performance graphs
CHART_DPI = 95  # Dots per inch for charts

INDICES_FOR_HEADER = [".DJI", "IXIC", ".INX"]  # Indices to display in the header bar
CSV_DATE_FORMAT = "%b %d, %Y"  # Date format used in CSV files (e.g., "Jan 01, 2023")

INDEX_DISPLAY_NAMES = {
    ".DJI": "Dow",
    "IXIC": "Nasdaq",
    ".INX": "S&P 500",
    "^DJI": "Dow",
    "^IXIC": "Nasdaq",
    "^GSPC": "S&P 500",
}

# --- Default Settings ---
DEFAULT_CURRENCY = "USD"
DISPLAY_TIMEZONE = (
    "America/New_York"  # Universal display timezone for graphs and metrics
)

COMMON_CURRENCIES = [  # List of commonly used currency codes
    "USD",
    "EUR",
    "GBP",
    "JPY",
    "CAD",
    "AUD",
    "CHF",
    "CNY",
    "HKD",
    "SGD",
    "THB",
]

# --- ADDED: Currency Symbol Mapping ---
CURRENCY_SYMBOLS = {
    "USD": "$",
    "THB": "฿",
    "EUR": "€",
    "GBP": "£",
    "JPY": "¥",
    "CAD": "$",
    "AUD": "$",
    "CHF": "Fr",
    "CNY": "¥",
    "HKD": "$",
    "SGD": "$",
}
# --- END ADDED ---

# --- Static FX Fallback Rates (vs USD) ---
# Used as a last resort when both API and persistent cache are unavailable.
# These are approximate rates to prevent "CRITICAL ERROR" and keep metrics functional.
STATIC_FX_FALLBACK = {
    "USD": 1.0,
    "THB": 34.0,  # Approx THB per 1 USD
    "SGD": 1.35,  # Approx SGD per 1 USD
    "EUR": 0.92,  # Approx EUR per 1 USD
    "GBP": 0.79,  # Approx GBP per 1 USD
    "JPY": 150.0,  # Approx JPY per 1 USD
    "HKD": 7.8,  # Approx HKD per 1 USD
    "AUD": 1.5,
    "CAD": 1.35,
    "CHF": 0.88,
    "CNY": 7.2,
    "NZD": 1.65,
    "INR": 83.0,
    "KRW": 1330.0,
    "TWD": 31.5,
    "MYR": 4.7,
    "IDR": 15600.0,
    "PHP": 56.0,
    "VND": 24500.0,
    "BRL": 5.0,
    "MXN": 17.0,
    "SEK": 10.4,
    "NOK": 10.5,
    "DKK": 6.9,
    "ZAR": 19.0,
    "TRY": 31.0,
}

# --- Graph Defaults ---
DEFAULT_GRAPH_DAYS_AGO = 365 * 2  # Default start for graphs, days relative to today
DEFAULT_GRAPH_INTERVAL = "D"  # Default graph interval (D, W, M)

# --- Benchmark Definitions ---
# DEFAULT_GRAPH_BENCHMARKS uses display names.
DEFAULT_GRAPH_BENCHMARKS = [
    "S&P 500"
]  # Default benchmarks selected in the UI (user-friendly names)
# Maps user-friendly benchmark names to Yahoo Finance tickers
BENCHMARK_MAPPING = {
    # Core US Indices
    "S&P 500": "^GSPC",
    "NASDAQ": "^IXIC",
    "Dow Jones": "^DJI",
    "Russell 2000": "^RUT",
    "Total US Market (VTI)": "VTI",
    # Global & International
    "All-World (VT)": "VT",
    "Total International (VXUS)": "VXUS",
    "Emerging Markets (VWO)": "VWO",
    "Europe (VGK)": "VGK",
    "Japan (EWJ)": "EWJ",
    # Fixed Income / Bonds
    "US Total Bond (BND)": "BND",
    "20+ Year Treasury (TLT)": "TLT",
    # Commodities & Crypto
    "Gold (GLD)": "GLD",
    "Bitcoin (BTC-USD)": "BTC-USD",
    # Factors & Style
    "US Growth (VUG)": "VUG",
    "US Value (VTV)": "VTV",
    "US Dividend (SCHD)": "SCHD",
    # Legacy aliases (kept for backwards compatibility with existing user configs)
    "SPY (S&P 500 ETF)": "SPY",
    "QQQ (Nasdaq 100 ETF)": "QQQ",
    "DIA (Dow Jones ETF)": "DIA",
    "S&P 500 Total Return": "^SP500TR",
}

BENCHMARK_OPTIONS_DISPLAY = [  # Order for UI display of benchmark options in menu
    "S&P 500",
    "NASDAQ",
    "Dow Jones",
    "Russell 2000",
    "Total US Market (VTI)",
    "All-World (VT)",
    "Total International (VXUS)",
    "Emerging Markets (VWO)",
    "Europe (VGK)",
    "Japan (EWJ)",
    "US Total Bond (BND)",
    "20+ Year Treasury (TLT)",
    "Gold (GLD)",
    "Bitcoin (BTC-USD)",
    "US Growth (VUG)",
    "US Value (VTV)",
    "US Dividend (SCHD)",
]

# --- Theme Colors (Hex Strings) ---
COLOR_BG_DARK = "#FFFFFF"
COLOR_BG_HEADER_LIGHT = "#F8F9FA"
COLOR_BG_HEADER_ORIGINAL = "#495057"
COLOR_TEXT_DARK = "#212529"
COLOR_TEXT_SECONDARY = "#6C757D"
COLOR_ACCENT_TEAL = "#6C757D"  # Main accent color, often used for portfolio lines
COLOR_BORDER_LIGHT = "#DEE2E6"
COLOR_BORDER_DARK = "#ADB5BD"
COLOR_GAIN = "#198754"
COLOR_LOSS = "#DC3545"

# --- Dark Theme Color Palette (Hex Strings) ---
# These constants define the color scheme for the dark theme.
DARK_COLOR_BG_DARK = "#1e1e1e"  # Main background color
DARK_COLOR_BG_LIGHT = "#2c2c2c"  # Lighter background for elements like cards, headers
DARK_COLOR_TEXT_DARK = "#e0e0e0"  # Primary text color (on dark backgrounds)
DARK_COLOR_TEXT_LIGHT = "#b0b0b0"  # Secondary/dimmer text color
DARK_COLOR_HEADER_TEXT = "#f0f0f0"  # Text color specifically for headers
DARK_COLOR_BORDER = "#444444"  # Border color for tables, widgets, etc.
DARK_COLOR_ACCENT_PRIMARY = (
    "#007bff"  # Primary accent color (e.g., buttons, highlights)
)
DARK_COLOR_ACCENT_SECONDARY = "#6c757d"  # Secondary accent color
DARK_COLOR_GAIN = "#28a745"  # Color for indicating financial gains
DARK_COLOR_LOSS = "#dc3545"  # Color for indicating financial losses
DARK_COLOR_TABLE_ALT_ROW = "#252525"  # Background color for alternating rows in tables
DARK_COLOR_INPUT_BG = "#2a2a2a"  # Background for input fields
DARK_COLOR_INPUT_TEXT = "#e0e0e0"  # Text color for input fields
DARK_COLOR_INPUT_BORDER = "#555555"  # Border color for input fields

# Trading hours for various exchanges (in local time of the exchange)
# Used by the intraday chart to filter for market hours.
# The key is the exchange short name provided by yfinance (ticker.info['exchange']).
# The value is a tuple of (open_time, close_time) in "HH:MM" format.
EXCHANGE_TRADING_HOURS = {
    # --- US Exchanges ---
    "NMS": ("09:30", "16:00"),  # NASDAQ
    "NYQ": ("09:30", "16:00"),  # NYSE
    "PCX": ("09:30", "16:00"),  # NYSE Arca
    "ASE": ("09:30", "16:00"),  # NYSE American
    # --- Asian Exchanges ---
    "SET": (
        "10:00",
        "16:30",
    ),  # Stock Exchange of Thailand (Note: Ignores lunch break for a continuous filter)
    "HKG": ("09:30", "16:00"),  # Hong Kong Stock Exchange
    "JPX": ("09:00", "15:00"),  # Japan Exchange Group (Tokyo)
    # --- European Exchanges ---
    "LSE": ("08:00", "16:30"),  # London Stock Exchange
    "FRA": ("08:00", "20:00"),  # Frankfurt Stock Exchange (XETRA) - Note: long hours
    "PAR": ("09:00", "17:30"),  # Euronext Paris
}

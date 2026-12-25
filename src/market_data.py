# market_data.py
import pandas as pd
import numpy as np
import logging
import json
import os
import sys
import threading  # Added for _SHARED_MDP_LOCK
from datetime import datetime, timedelta, date, timezone  # Added UTC
from utils_time import (
    get_est_now,
    get_est_today,
    get_chart_session_date,
    is_extended_session_open,
    is_market_open,
    nyse_schedule,
)  # Added for holiday/timezone awareness
from typing import List, Dict, Optional, Tuple, Set, Any
import time
import random
import traceback  # For detailed error logging
from io import StringIO  # For historical cache loading
import subprocess
import tempfile
import queue
from collections import OrderedDict
from market_db import ADJUST_NONE, ADJUST_SPLIT, BASIS_RAW, BASIS_SPLIT_ADJ, MarketDatabase


# --- ADDED: Import line_profiler if available, otherwise create dummy decorator ---
try:
    from line_profiler import profile
except ImportError:

    def profile(func):
        return func  # No-op decorator if line_profiler not installed


# --- END ADDED ---
import config
import sql_store

# --- Finance API Import ---
# Lazy load yfinance to improve startup time
yf = None
YFINANCE_AVAILABLE = None


def _ensure_yfinance():
    global yf, YFINANCE_AVAILABLE
    # Fast path: already initialised (no lock needed — only written once)
    if YFINANCE_AVAILABLE is not None:
        return YFINANCE_AVAILABLE

    with _YFINANCE_INIT_LOCK:
        # Double-check inside lock in case another thread initialised first
        if YFINANCE_AVAILABLE is not None:
            return YFINANCE_AVAILABLE
        try:
            import yfinance as _yf

            yf = _yf
            YFINANCE_AVAILABLE = True
        except ImportError:
            logging.warning(
                "Warning: yfinance library not found. Market data fetching will fail."
            )
            YFINANCE_AVAILABLE = False

            class DummyYFinance:
                def Tickers(self, *args, **kwargs):
                    raise ImportError("yfinance not installed")

                def download(self, *args, **kwargs):
                    raise ImportError("yfinance not installed")

                def Ticker(self, *args, **kwargs):
                    raise ImportError("yfinance not installed")

            yf = DummyYFinance()

    return YFINANCE_AVAILABLE


# --- Import constants from config.py ---
try:
    from config import (
        DEFAULT_CURRENT_CACHE_FILE_PATH,
        YFINANCE_CACHE_DURATION_HOURS,
        CURRENT_QUOTE_CACHE_DURATION_MINUTES,
        YFINANCE_INDEX_TICKER_MAP,  # Still needed for get_index_quotes
        DEFAULT_INDEX_QUERY_SYMBOLS,  # Still needed for get_index_quotes
        FUNDAMENTALS_CACHE_DURATION_HOURS,  # <-- ADDED
        YFINANCE_EXCLUDED_SYMBOLS,
        CASH_SYMBOL_CSV,  # DEFAULT_CURRENT_CACHE_FILE_PATH is used by main_gui now
        HISTORICAL_RAW_ADJUSTED_CACHE_PATH_PREFIX,
        INDEX_DISPLAY_NAMES,
        METADATA_CACHE_FILE_NAME,  # <-- ADDED
        METADATA_CACHE_DURATION_DAYS,  # <-- ADDED
        METADATA_PLACEHOLDER_RETRY_HOURS,
        METADATA_SCHEMA_VERSION,
        QUOTE_BACKFILL_MAX_AGE_HOURS,
        EXCHANGE_SUFFIX_CURRENCY,
    )
except ImportError:
    logging.error(
        "CRITICAL: Could not import constants from config.py in market_data.py"
    )
    # Define fallbacks if needed, though fixing import path is better
    DEFAULT_CURRENT_CACHE_FILE_PATH = "portfolio_cache_yf.json"
    YFINANCE_CACHE_DURATION_HOURS = 4
    CURRENT_QUOTE_CACHE_DURATION_MINUTES = 1
    QUOTE_BACKFILL_MAX_AGE_HOURS = 96
    METADATA_PLACEHOLDER_RETRY_HOURS = 6
    EXCHANGE_SUFFIX_CURRENCY = {"BK": "THB"}

    YFINANCE_INDEX_TICKER_MAP = {}
    DEFAULT_INDEX_QUERY_SYMBOLS = []
    FUNDAMENTALS_CACHE_DURATION_HOURS = 24
    YFINANCE_EXCLUDED_SYMBOLS = set()
    CASH_SYMBOL_CSV = "$CASH"
    HISTORICAL_RAW_ADJUSTED_CACHE_PATH_PREFIX = (
        "yf_portfolio_hist_raw_adjusted"  # Keep as prefix for basename construction
    )


# --- Metadata Cache Helpers ---
# The classification fields the allocation, drift and rebalance views bucket on.
# A cached entry that has none of them is useless to those views: every holding
# it covers renders as "Unknown".
_CLASSIFICATION_KEYS = ("quoteType", "sector", "country")


def is_unclassified_metadata(entry: Optional[Dict[str, Any]]) -> bool:
    """True when a cached metadata entry carries no usable classification.

    This is the signature of a *failed* fetch: `_ensure_metadata_batch` persists
    a placeholder with every field None when yfinance returns nothing, so a dead
    ticker cannot stampede the API on each request. Those placeholders must
    expire in hours, not the 30 days a real entry gets — see
    `placeholder_retry_delay`.

    A fund that genuinely has no sector or country is NOT unclassified: Yahoo
    still returns its quoteType, so it keeps its full cache life.
    """
    if not entry:
        return True
    return all(entry.get(k) in (None, "") for k in _CLASSIFICATION_KEYS)


def placeholder_retry_delay(attempts: int) -> timedelta:
    """How long to sit on a failed-fetch placeholder before trying again.

    Doubles per consecutive failure, from METADATA_PLACEHOLDER_RETRY_HOURS up to
    the full METADATA_CACHE_DURATION_DAYS. The two ends are both deliberate: a
    symbol knocked out by a transient yfinance outage is classified again within
    hours (it would otherwise sit in the allocation views' "Unknown" bucket for a
    month), while a ticker that is simply dead — delisted, or a typo like APPL —
    backs off to the old monthly cadence instead of retrying forever.
    """
    ceiling = timedelta(days=METADATA_CACHE_DURATION_DAYS)
    base = timedelta(hours=METADATA_PLACEHOLDER_RETRY_HOURS)
    if attempts <= 1:
        return min(base, ceiling)
    # 2 ** 12 * 6h already exceeds any sane ceiling; cap the shift so a corrupt
    # counter can't overflow the multiplication.
    return min(base * (2 ** min(attempts - 1, 12)), ceiling)


def placeholder_needs_retry(
    entry: Optional[Dict[str, Any]], now: Optional[datetime] = None
) -> bool:
    """True when `entry` is a failed-fetch placeholder that is due for a retry.

    The single rule shared by the read path (`_ensure_metadata_batch`) and the
    background repair worker, so the two cannot drift apart.
    """
    if not is_unclassified_metadata(entry):
        return False
    entry = entry or {}
    ts_str = entry.get("timestamp")
    if not ts_str:
        return True
    try:
        entry_ts = datetime.fromisoformat(ts_str)
    except (TypeError, ValueError):
        return True
    now = now or datetime.now(timezone.utc)
    attempts = entry.get("placeholder_attempts") or 1
    if not isinstance(attempts, int) or attempts < 1:
        attempts = 1
    return (now - entry_ts) >= placeholder_retry_delay(attempts)


# --- Exchange Inference Helpers ---
def _exchange_suffix(yf_symbol: str) -> Optional[str]:
    """The exchange suffix of a Yahoo symbol ('PTT.BK' -> 'BK'), or None."""
    if not yf_symbol or "." not in yf_symbol:
        return None
    return yf_symbol.rsplit(".", 1)[1].upper() or None


def _fallback_currency(yf_symbol: str) -> Optional[str]:
    """
    The currency a symbol trades in, inferred from its exchange suffix.

    Only ever a last resort: Yahoo's own `currency` is authoritative and this is
    consulted just when metadata could not be fetched. A bare symbol is a US
    listing (share classes are normalized to dashes upstream, so a dot always
    names an exchange). An exchange we have no entry for returns None — the
    caller drops the quote rather than valuing a foreign price as dollars.
    """
    suffix = _exchange_suffix(yf_symbol)
    if suffix is None:
        return "USD"
    return EXCHANGE_SUFFIX_CURRENCY.get(suffix)


def _fallback_market_timezone(yf_symbol: str) -> str:
    """
    The exchange timezone to date a symbol's intraday bars in, when Yahoo's
    `exchangeTimezoneName` is unavailable. Falls back to New York, which is
    right for the bare US symbols that dominate and no worse than the UTC
    default it replaces for the rest.
    """
    suffix = _exchange_suffix(yf_symbol)
    return (
        _SUFFIX_MARKET_TIMEZONE.get(suffix, "America/New_York")
        if suffix
        else "America/New_York"
    )


# Exchange timezones for the suffixes in EXCHANGE_SUFFIX_CURRENCY, so a symbol
# whose metadata predates schema v4 still dates its 1m bars on the right clock.
_SUFFIX_MARKET_TIMEZONE = {
    "AX": "Australia/Sydney",
    "BK": "Asia/Bangkok",
    "BR": "Europe/Brussels",
    "DE": "Europe/Berlin",
    "F": "Europe/Berlin",
    "HK": "Asia/Hong_Kong",
    "JK": "Asia/Jakarta",
    "KL": "Asia/Kuala_Lumpur",
    "KS": "Asia/Seoul",
    "KQ": "Asia/Seoul",
    "L": "Europe/London",
    "MC": "Europe/Madrid",
    "MI": "Europe/Rome",
    "NS": "Asia/Kolkata",
    "NZ": "Pacific/Auckland",
    "PA": "Europe/Paris",
    "SI": "Asia/Singapore",
    "SS": "Asia/Shanghai",
    "SZ": "Asia/Shanghai",
    "ST": "Europe/Stockholm",
    "SW": "Europe/Zurich",
    "T": "Asia/Tokyo",
    "TO": "America/Toronto",
    "TW": "Asia/Taipei",
    "V": "America/Toronto",
    "VI": "Europe/Vienna",
}


# --- Cached Quote Helpers ---
def _quote_entry_age(entry: dict, now_utc: datetime) -> Optional[timedelta]:
    """
    How old a cached quote is, measured from the timestamp it was fetched with.

    Copying an entry forward into a later cache write never refreshes this
    timestamp, so the age it reports stays honest no matter how many times the
    file is rewritten. Returns None when the entry carries no readable
    timestamp — an unknown age is refused rather than assumed to be recent.
    """
    ts_str = entry.get("timestamp")
    if not ts_str:
        return None
    try:
        ts = datetime.fromisoformat(ts_str)
    except (ValueError, TypeError):
        return None
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return now_utc - ts


# How long a fetched set of quotes stays usable. One minute while prices are
# moving — the regular session and the pre-market and after-hours sessions
# around it, 04:00 to 20:00 New York time — so the portfolio tracks the tape;
# an hour once it has closed, when the numbers cannot move.
QUOTE_CACHE_TTL_OPEN_SECONDS = 60
QUOTE_CACHE_TTL_CLOSED_SECONDS = 3600


def _quote_cache_ttl_seconds() -> int:
    """Freshness window for a cached quote set, for the market state right now."""
    return (
        QUOTE_CACHE_TTL_OPEN_SECONDS
        if is_extended_session_open()
        else QUOTE_CACHE_TTL_CLOSED_SECONDS
    )


# --- Robust MultiIndex Helper ---
def _extract_ticker_from_df(df, ticker):
    """Robustly extracts columns for a specific ticker from a yfinance DataFrame."""
    if df.empty:
        return pd.DataFrame()

    # CASE 1: Single Ticker (Flat index or simple column name)
    if not isinstance(df.columns, pd.MultiIndex):
        if ticker in df.columns:
            # If it's a series (e.g. from yf.download(single_ticker)), convert to DF
            if isinstance(df[ticker], pd.Series):
                return df[[ticker]].rename(columns={ticker: "Close"})
            return df[[ticker]]
        # If columns are OHLC names directly and it's a single ticker fetch
        # (e.g. 'Close', 'Open' are columns), we assume it's the requested ticker
        if "Close" in df.columns or "Price" in df.columns:
            return df
        return pd.DataFrame()

    # CASE 2: MultiIndex (group_by='ticker' or multiple symbols)
    # yfinance alternates between [Ticker, Price] and [Price, Ticker] (at Level 0 or 1)
    levels = df.columns.nlevels
    for level in range(levels):
        if ticker in df.columns.get_level_values(level):
            # Extract using cross-section
            try:
                extracted = df.xs(ticker, axis=1, level=level, drop_level=True)
                # Ensure the resulting columns are standard OHLC (Close, etc)
                if not extracted.empty:
                    return extracted
            except Exception:
                continue

    return pd.DataFrame()


class BoundedTTLCache:
    """Thread-safe bounded LRU cache with TTL expiration to prevent unbounded memory growth."""

    def __init__(self, max_size: int = 500, default_ttl: float = 300.0):
        self._store: OrderedDict = OrderedDict()
        self._max_size = max_size
        self._default_ttl = default_ttl
        self._lock = threading.Lock()

    def get(self, key: Any, default: Any = None) -> Any:
        with self._lock:
            if key not in self._store:
                return default
            val, expire_at = self._store[key]
            if time.time() > expire_at:
                del self._store[key]
                return default
            self._store.move_to_end(key)
            return val

    def set(self, key: Any, value: Any, ttl: Optional[float] = None) -> None:
        with self._lock:
            ttl_val = ttl if ttl is not None else self._default_ttl
            expire_at = time.time() + ttl_val
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = (value, expire_at)
            while len(self._store) > self._max_size:
                self._store.popitem(last=False)

    def delete(self, key: Any) -> None:
        with self._lock:
            self._store.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)

    def __contains__(self, key: Any) -> bool:
        with self._lock:
            if key not in self._store:
                return False
            _, expire_at = self._store[key]
            if time.time() > expire_at:
                del self._store[key]
                return False
            return True


INVALID_SYMBOLS_CACHE_FILE = "invalid_symbols_cache.json"
INVALID_SYMBOLS_DURATION = 4 * 60 * 60  # 4 hours in seconds (Reduced from 24h)
PERSISTENT_FX_CACHE_FILE = "fx_rates_persistent.json"
PERSISTENT_FX_DURATION_HOURS = 24

# Symbols that are extremely reliable and should never be marked as invalid
# even if a transient fetch failure occurs.
RELIABLE_SYMBOLS = {
    "AAPL",
    "MSFT",
    "GOOG",
    "GOOGL",
    "AMZN",
    "META",
    "TSLA",
    "NVDA",
    "BRK-B",
    "VZ",
    "BHP",
    "BBW",
    "TSM",
    "ASML",
    "UNH",
    "BAC",
    "NOW",
    "KO",
    "CVX",
    "JPM",
    "XLE",
    "VTI",
    "SPY",
    "QQQ",
    "DIA",
    "AXP",
    "BLV",
    "BND",
    "C",
    "DAL",
    "DPZ",
    "EFA",
    "EPP",
    "GLD",
    "GS",
    "IBM",
    "JNJ",
    "LQD",
    "MA",
    "NFLX",
    "NKE",
    "NLY",
    "PLTR",
    "QSR",
    "SCHG",
    "SPGI",
    "VDE",
    "VGK",
    "VHT",
    "VWO",
    "DIS",
    "MCD",
    "V",
    "PYPL",
    "CRM",
    "COST",
    "PEP",
    "ABT",
    "CSCO",
    "ACN",
    "AVGO",
    "ADBE",
    "LIN",
    "TMO",
    "PFE",
    "ABBV",
    "DHR",
    "NEE",
    "TM",
    "SAP",
    "THB=X",
    "USDTHB=X",
    "HKD=X",
    "SGD=X",
    "EUR=X",
    "GBP=X",
    "JPY=X",
    "CNY=X",
    "CAD=X",
    "AUD=X",
    "INR=X",
    "^GSPC",
    "^DJI",
    "^IXIC",
    "^RUT",
    "^VIX",
    "^FTSE",
    "^N225",
    "^HSI",
    "^GDAXI",
    "^FCHI",
    "BTC-USD",
    "ETH-USD",
    "GC=F",
    "CL=F",
    "EURUSD=X",
    "JPY=X",
    "GBPUSD=X",
    "CNYUSD=X",
    "AUDUSD=X",
}

# --- Import helpers from finutils.py ---
try:
    # map_to_yf_symbol is used within get_current_quotes
    from finutils import (
        map_to_yf_symbol,
        is_cash_symbol,
        robust_dividend_yield,
    )
except ImportError:
    logging.error(
        "CRITICAL: Could not import map_to_yf_symbol from finutils.py in market_data.py"
    )

    def map_to_yf_symbol(s):
        return None

    def is_cash_symbol(s):
        return False

    def robust_dividend_yield(info):
        return None


# Add a basic module docstring
"""
-------------------------------------------------------------------------------
 Name:          market_data.py
 Purpose:       Handles fetching and caching of market data (prices, FX, indices)
                using yfinance. Encapsulates logic previously in portfolio_logic.py.

 Author:        Google Gemini (Derived from portfolio_logic.py)

 Copyright:     (c) Investa Contributors 2025
 Licence:       MIT
-------------------------------------------------------------------------------
SPDX-License-Identifier: MIT
"""


# --- Global Locks ---
_SHARED_MDP_LOCK = threading.Lock()
_YFINANCE_INIT_LOCK = threading.Lock()  # Guards lazy yfinance import
_RATE_LIMIT_LOCK = threading.Lock()  # Guards _LAST_RATE_LIMIT_TIME read/write
# Semaphore to limit concurrent isolated fetches (subprocesses)
# Critical for preventing OOM on memory-constrained systems
# PERF FIX (BN-04): Increased from 1→2 to allow parallel independent fetches
# (e.g. price history + FX rates can run concurrently). Kept at 2 (not 3+)
# to avoid file descriptor exhaustion on macOS.
_FETCH_SEMAPHORE = threading.Semaphore(2)
_LAST_RATE_LIMIT_TIME = 0.0  # Track when we last saw a 429
_RATE_LIMIT_COOLDOWN = 60.0  # Wait 60s after a 429

# --- Persistent fetch workers ---
# Each yfinance fetch used to spawn a fresh `python market_data_worker.py`
# subprocess, paying interpreter startup + a lazy yfinance/pandas import
# (~1-3s) every call. Instead we keep a small pool of long-lived worker
# processes that import yfinance once and then serve many requests over a pipe,
# while preserving the crash/OOM isolation that motivated the subprocess design.
# Set INVESTA_PERSISTENT_WORKER=0 to fall back to one-shot subprocesses.
_PERSISTENT_WORKER_ENABLED = os.environ.get("INVESTA_PERSISTENT_WORKER", "1") != "0"
_WORKER_POOL_SIZE = 2  # matches _FETCH_SEMAPHORE concurrency
_MAX_REQUESTS_PER_WORKER = 150  # recycle to bound memory growth (OOM safety)
# Sentinel prefix the worker writes before each JSON response so stray stdout
# (library warnings/progress) can never desync the protocol. MUST match the
# RESULT_MARKER literal in market_data_worker.py.
_WORKER_RESULT_MARKER = "\x01INVESTA_RESULT\x01"
_WORKER_POOL: "Optional[queue.Queue]" = None
_WORKER_POOL_LOCK = threading.Lock()


def _build_worker_command():
    """Command that launches one persistent worker process (overridable in tests)."""
    script_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "market_data_worker.py"
    )
    return [sys.executable, script_path, "--serve"]


class _PersistentFetchWorker:
    """A long-lived `market_data_worker.py --serve` process.

    One request is in flight at a time per worker (the pool gates concurrency).
    The worker is killed and lazily restarted on timeout, death, a protocol
    error, or after _MAX_REQUESTS_PER_WORKER requests (to bound memory).
    """

    def __init__(self):
        self._proc: Optional[subprocess.Popen] = None
        self._queue: Optional[queue.Queue] = None
        self._served = 0

    def _alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _start(self):
        self._queue = queue.Queue()
        self._proc = subprocess.Popen(
            _build_worker_command(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,  # worker logs to its own temp file; don't block on an undrained pipe
            text=True,
        )
        self._served = 0
        # A dedicated reader thread turns the blocking pipe into a queue we can
        # poll with a timeout. Only marker-prefixed lines are forwarded.
        reader = threading.Thread(
            target=self._read_loop, args=(self._proc.stdout, self._queue), daemon=True
        )
        reader.start()

    @staticmethod
    def _read_loop(stdout, q: queue.Queue):
        try:
            while True:
                line = stdout.readline()
                if not line:
                    break  # EOF — worker exited
                if line.startswith(_WORKER_RESULT_MARKER):
                    q.put(line[len(_WORKER_RESULT_MARKER) :])
                # else: stray stdout (warnings/progress) — ignore
        except Exception:
            pass
        finally:
            q.put(None)  # signal EOF to any waiter

    def _kill(self):
        proc = self._proc
        self._proc = None
        self._queue = None
        if proc is not None:
            for closer in (lambda: proc.stdin.close(), proc.kill):
                try:
                    closer()
                except Exception:
                    pass

    def run(self, payload: dict, timeout: float) -> Optional[dict]:
        """Send one request, return the parsed response dict, or None on failure."""
        if not self._alive():
            self._start()
        try:
            self._proc.stdin.write(json.dumps(payload) + "\n")
            self._proc.stdin.flush()
        except Exception as e:
            logging.warning(f"Persistent worker write failed: {e}; restarting worker.")
            self._kill()
            return None

        try:
            line = self._queue.get(timeout=timeout)
        except queue.Empty:
            logging.error(
                f"Persistent worker timed out after {timeout}s; restarting worker."
            )
            self._kill()
            return None

        if line is None:  # reader hit EOF — worker died mid-request
            logging.error(
                "Persistent worker exited unexpectedly; will restart on next call."
            )
            self._kill()
            return None

        self._served += 1
        if self._served >= _MAX_REQUESTS_PER_WORKER:
            logging.info(
                f"Recycling persistent fetch worker after {self._served} requests."
            )
            self._kill()

        try:
            return json.loads(line)
        except json.JSONDecodeError:
            logging.error(f"Persistent worker returned invalid JSON: {line[:200]}")
            self._kill()
            return None


def _get_worker_pool() -> queue.Queue:
    global _WORKER_POOL
    if _WORKER_POOL is None:
        with _WORKER_POOL_LOCK:
            if _WORKER_POOL is None:
                pool: queue.Queue = queue.Queue()
                for _ in range(_WORKER_POOL_SIZE):
                    pool.put(_PersistentFetchWorker())
                _WORKER_POOL = pool
    return _WORKER_POOL


def shutdown_fetch_workers():
    """Terminate any persistent fetch workers (call on server shutdown)."""
    global _WORKER_POOL
    if _WORKER_POOL is None:
        return
    drained = []
    try:
        while True:
            drained.append(_WORKER_POOL.get_nowait())
    except queue.Empty:
        pass
    for w in drained:
        w._kill()
        _WORKER_POOL.put(w)


# Window after a 429 during which we keep using the heavy inter-batch throttle.
_RATE_LIMIT_BACKOFF_WINDOW = 120.0


def _adaptive_throttle_seconds(
    calm_min: float, calm_max: float, busy_min: float, busy_max: float
) -> float:
    """Inter-batch throttle that adapts to recent rate-limit pressure.

    Yahoo flags rapid sequential batch requests as robotic, so we always pause
    a little between batches. But the original fixed 3-10s pause was paid on
    every request even when Yahoo was perfectly happy, dominating cold-load
    latency. Instead: use a small "calm" delay normally, and fall back to the
    original large "busy" delay only when a 429 was seen within the backoff
    window (the global cool-down still applies separately on the 429 itself).
    """
    with _RATE_LIMIT_LOCK:
        recently_limited = (
            time.time() - _LAST_RATE_LIMIT_TIME
        ) < _RATE_LIMIT_BACKOFF_WINDOW
    if recently_limited:
        return random.uniform(busy_min, busy_max)
    return random.uniform(calm_min, calm_max)


# --- Helper for JSON serialization with NaNs ---
class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            # Convert NaN to None for JSON compatibility
            return float(obj) if np.isfinite(obj) else None
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        # Let the base class default method raise the TypeError
        return super(NpEncoder, self).default(obj)


def _safe_json_load(path: str) -> Optional[Any]:
    """Safely loads JSON from a file, returning None if the file is missing, empty, or corrupt."""
    if not os.path.exists(path):
        return None
    try:
        if os.path.getsize(path) == 0:
            return None
        with open(path, "r") as f:
            return json.load(f)
    except Exception:
        # If corrupt, we might want to log it or delete it. For now, just return None.
        return None


# --- Post-earnings cache freshness -------------------------------------------
# A report is the one moment a fundamentals blob turns from current into stale:
# EPS, the "next earnings" date and the consensus row all move at once. The cache
# therefore must not span the report. Yahoo needs a few minutes to publish the
# print, and sometimes the better part of a day to attach the reported EPS, so
# the blob is re-polled hourly until the figure lands rather than serving
# pre-report data until the standard TTL runs out.
EARNINGS_PUBLISH_GRACE_MINUTES = 20
POST_EARNINGS_POLL_HOURS = 1
POST_EARNINGS_WATCH_DAYS = 4

# On-demand backfill of the reported figures (`with_reported_earnings`). The
# window covers the calendar's REPORTED_LOOKBACK_DAYS (5, in
# `server/calendar_events.py`) with a day to spare, so every quarter the Events
# panel can still show is one this can still go and fetch figures for. The
# cool-down stops a table Yahoo has genuinely not filled in yet from being
# re-fetched on every dashboard refresh.
EARNINGS_BACKFILL_WINDOW_DAYS = 6
EARNINGS_BACKFILL_COOLDOWN_MINUTES = 30
EARNINGS_BACKFILL_QUARTERS = 8

_EARNINGS_BACKFILL_ATTEMPTS = BoundedTTLCache(max_size=500, default_ttl=86400.0)
_EARNINGS_BACKFILL_LOCK = threading.Lock()

_EARNINGS_TIMESTAMP_KEYS = (
    "earningsTimestampStart",
    "earningsTimestamp",
    "earningsTimestampEnd",
)


def _earnings_moments(info: dict) -> List[datetime]:
    """Every earnings instant Yahoo names for a symbol, as aware UTC datetimes."""
    moments = []
    for key in _EARNINGS_TIMESTAMP_KEYS:
        ts = info.get(key)
        if not isinstance(ts, (int, float)) or isinstance(ts, bool) or ts <= 0:
            continue
        try:
            moments.append(datetime.fromtimestamp(ts, tz=timezone.utc))
        except (OSError, OverflowError, ValueError):
            continue
    return moments


def _earnings_history_from_frame(df) -> Dict[str, dict]:
    """
    `{market-local report day: {eps_estimate, eps_actual, surprise_pct}}` from the
    worker's earnings-dates table.

    Mirrors `_earnings_history_rows` in `market_data_worker.py` so a blob filled
    in on demand is indistinguishable from one the full fetch wrote. The table is
    indexed in exchange-local time and the worker strips the zone before
    serializing, so the calendar day here is already the market's own.
    """
    if df is None or getattr(df, "empty", True):
        return {}

    columns = {
        "EPS Estimate": "eps_estimate",
        "Reported EPS": "eps_actual",
        "Surprise(%)": "surprise_pct",
    }
    frame = df.reset_index()
    # orient='split' does not carry the index name, so the report datetime comes
    # back as either "date" or the unnamed first column.
    date_col = "date" if "date" in frame.columns else frame.columns[0]

    rows: Dict[str, dict] = {}
    for _, row in frame.iterrows():
        try:
            day = pd.to_datetime(row[date_col]).date().isoformat()
        except Exception:
            continue
        entry = {}
        for src, dst in columns.items():
            value = row.get(src) if src in frame.columns else None
            try:
                # NaN is written as None so the blob stays valid JSON.
                entry[dst] = None if value is None or value != value else float(value)
            except (TypeError, ValueError):
                entry[dst] = None
        rows[day] = entry
    return rows


def _has_reported_eps(info: dict, moment: datetime) -> bool:
    """
    True when the blob already carries the EPS actually printed at `moment`.

    `_earnings_history` is keyed by the report's *market-local* calendar day (see
    `fetch_earnings_dates` in the worker), so the moment is read on the
    exchange's clock — a post-close report has already tipped into the next UTC
    day and would otherwise miss its own row.
    """
    history = info.get("_earnings_history")
    if not isinstance(history, dict):
        return False
    try:
        from zoneinfo import ZoneInfo

        tz = info.get("exchangeTimezoneName") or "America/New_York"
        try:
            local_day = moment.astimezone(ZoneInfo(tz)).date()
        except (KeyError, ValueError):
            local_day = moment.astimezone(ZoneInfo("America/New_York")).date()
    except Exception:
        local_day = moment.date()
    row = history.get(local_day.isoformat())
    return isinstance(row, dict) and row.get("eps_actual") is not None


def fundamentals_valid_until(
    info: dict, as_of: datetime, default_until: datetime
) -> datetime:
    """
    When a fundamentals blob written at `as_of` stops being trustworthy.

    A pure function of the blob and its write time, so the read path can
    re-derive it instead of trusting a `valid_until` some earlier build stored —
    which is how blobs ended up pinned months past their own reports.

    Never later than `default_until` (the standard TTL): the earnings schedule
    can only *shorten* the life of a blob, never extend it past its normal
    expiry — the previous behaviour, which parked expiry 24h *after* the report,
    served pre-report numbers for a full day afterwards.
    """
    valid_until = default_until
    if not isinstance(info, dict):
        return valid_until

    moments = _earnings_moments(info)
    if not moments:
        return valid_until

    # The next report ends this blob's usefulness, plus a moment for Yahoo to
    # publish. Take the *earliest* upcoming one: a stale `earningsTimestamp`
    # must not push expiry past a nearer announced date.
    upcoming = [m for m in moments if m > as_of]
    if upcoming:
        valid_until = min(
            valid_until,
            min(upcoming) + timedelta(minutes=EARNINGS_PUBLISH_GRACE_MINUTES),
        )

    # A report that had just happened when this blob was written, with no figures
    # attached: check back soon rather than waiting out the full TTL. A blob from
    # a minimal fetch never carries the history, so it self-heals the same way.
    past = [m for m in moments if m <= as_of]
    if past:
        latest = max(past)
        within_watch = as_of - latest <= timedelta(days=POST_EARNINGS_WATCH_DAYS)
        if within_watch and not _has_reported_eps(info, latest):
            valid_until = min(
                valid_until, as_of + timedelta(hours=POST_EARNINGS_POLL_HOURS)
            )

    # Guard against a clock skew or a bogus timestamp pinning expiry before the
    # blob was even written, which would re-fetch on every single request.
    return max(valid_until, as_of + timedelta(minutes=1))


def _maybe_enrich_with_fmp(meta_entry: dict, symbol: str) -> None:
    """
    In-place merge: if `country`, `sector`, or `industry` are missing on `meta_entry`,
    try FMP and fill the gaps. No-op if FMP_API_KEY isn't configured or the call fails.
    Adds an `enriched_by: "fmp"` marker so we can audit how much enrichment happened.
    """
    needs = (
        not meta_entry.get("country")
        or not meta_entry.get("sector")
        or not meta_entry.get("industry")
    )
    if not needs:
        return

    api_key = getattr(config, "FMP_API_KEY", None)
    if not api_key:
        return

    try:
        from fmp_provider import get_company_profile
    except ImportError:
        return

    profile = get_company_profile(symbol, api_key)
    if not profile:
        return

    filled = []
    for key in (
        "country",
        "sector",
        "industry",
        "currency",
        "exchange",
        "fullExchangeName",
        "quoteType",
        "name",
    ):
        if not meta_entry.get(key) and profile.get(key):
            meta_entry[key] = profile[key]
            filled.append(key)

    if filled:
        meta_entry["enriched_by"] = "fmp"
        logging.info(f"FMP enriched {symbol}: filled {', '.join(filled)}")


INTRADAY_EXTENDED_SUFFIX = "+ext"


# The longest run of days without a session is a holiday weekend (four). A
# longer hole in the archive means that part of the window was never saved.
_ARCHIVE_MAX_GAP = timedelta(days=5)
# Two consecutive bars this far apart are on different split bases: the archive
# keeps the prices as they were quoted on the day they were downloaded.
_ARCHIVE_JUMP_RANGE = (0.6, 1.67)


def _intraday_archive_covers(df: "pd.DataFrame", start: date) -> bool:
    """Whether archived bars reach back to `start`, with no hole in them.

    The archive holds whatever earlier requests happened to save, so a symbol
    can have last week's bars and none from the two months before it. Used for a
    three-month graph, that would draw two months of straight line.
    """
    index = df.index
    first = pd.Timestamp(start, tz="America/New_York")
    if index.tz is None:
        index = index.tz_localize("UTC")
    if index.min() - first > _ARCHIVE_MAX_GAP:
        return False
    if len(index) > 1 and index.to_series().diff().max() > _ARCHIVE_MAX_GAP:
        return False
    column = next((c for c in ("price", "Close", "close") if c in df.columns), None)
    if column is None:
        return True
    closes = pd.to_numeric(df[column], errors="coerce").dropna()
    steps = (closes / closes.shift()).dropna()
    low, high = _ARCHIVE_JUMP_RANGE
    return bool(((steps > low) & (steps < high)).all())


def _run_isolated_fetch(
    tickers,
    start=None,
    end=None,
    interval="1d",
    task="history",
    period=None,
    timeout=180,
    **kwargs,
):
    """
    Runs yfinance fetch in a separate process using file I/O to prevent crashing the main server.

    `timeout` bounds the worker subprocess (seconds). Defaults to 180s for heavy
    historical batches; latency-sensitive callers (e.g. header index quotes) can
    pass a smaller value to fail fast rather than hang.
    """
    # Global semaphore to limit concurrent subprocesses and file usage
    # Mac limit is often 256. We limit strict to 2 to be safe and prevent "Too many open files".
    # Global semaphore to limit concurrent subprocesses and file usage
    # Mac limit is often 256. We limit strict to 2 to be safe and prevent "Too many open files".
    # _FETCH_SEMAPHORE is defined at module level to prevent race conditions.

    with _FETCH_SEMAPHORE:
        return _run_isolated_fetch_impl(
            tickers, start, end, interval, task, period, timeout=timeout, **kwargs
        )


def _subprocess_transport(payload, timeout):
    """One-shot worker subprocess (legacy path / fallback).

    Returns the parsed response-metadata dict, or None if the process failed
    (non-zero exit, OOM kill, or unparseable metadata). A timeout raises
    ``subprocess.TimeoutExpired``, handled by the caller.
    """
    script_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "market_data_worker.py"
    )
    result = subprocess.run(
        [sys.executable, script_path],
        input=json.dumps(payload),
        capture_output=True,  # Still capture metadata output
        text=True,
        timeout=timeout,
    )

    if result.stderr:
        logging.debug(f"Isolated fetch STDERR: {result.stderr}")

    if result.returncode != 0:
        err_msg = f"Isolated fetch failed (Code {result.returncode})"
        if result.returncode == -9:
            err_msg += " - Process KILLED (Likely Memory Exhaustion/OOM)"
        logging.error(f"{err_msg}: {result.stderr}")
        return None

    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError:
        logging.error(
            f"Isolated fetch returned invalid JSON metadata: {result.stdout[:200]}"
        )
        return None


def _persistent_transport(payload, timeout):
    """Run via the persistent worker pool. Returns the response dict, or None."""
    pool = _get_worker_pool()
    worker = pool.get()
    try:
        return worker.run(payload, timeout)
    finally:
        pool.put(worker)


def _handle_worker_response(response, temp_output, task):
    """Turn a worker response dict into the final DataFrame/Series/dict result.

    Owns temp-file cleanup and the 429 cool-down side effect, so the persistent
    and one-shot transports produce byte-identical results.
    """
    global _LAST_RATE_LIMIT_TIME

    if response.get("status") == "success":
        # Check if empty
        if response.get("data") is None and "file" not in response:
            # Empty result path
            if os.path.exists(temp_output):
                os.remove(temp_output)
            return (
                pd.DataFrame()
                if task not in ["info", "calendar", "statements_batch"]
                else {}
            )

        # Load results from file
        file_path = response.get("file")
        if file_path and os.path.exists(file_path):
            try:
                if task in ["info", "calendar", "statements_batch"]:
                    with open(file_path, "r") as f:
                        data_loaded = json.load(f)
                    return data_loaded.get("data", {})
                elif task == "dividends":
                    # Series orient='split'
                    df = pd.read_json(file_path, orient="split")
                    # Convert to Series if it's 1-column
                    if not df.empty:
                        return df.iloc[:, 0]
                    return pd.Series()
                else:
                    # history or statement (DataFrame orient='split')
                    df = pd.read_json(file_path, orient="split")
                    if not df.empty and task == "history":
                        logging.info(
                            f"Isolated fetch: Deserialized raw result columns: {list(df.columns[:5])} (Type: {type(df.columns[0]) if not df.empty else 'N/A'})"
                        )
                        df.index = pd.to_datetime(df.index, utc=True)
                        # Reconstruct MultiIndex if it was flattened to tuples during JSON serialization
                        if len(df.columns) > 0 and isinstance(
                            df.columns[0], (list, tuple)
                        ):
                            try:
                                df.columns = pd.MultiIndex.from_tuples(df.columns)
                                logging.info(
                                    "Isolated fetch: Reconstructed MultiIndex successfully."
                                )
                            except Exception as e_mi:
                                logging.warning(
                                    f"Isolated fetch: Could not reconstruct MultiIndex: {e_mi}"
                                )
                    return df

            except Exception as e_read:
                logging.error(
                    f"Error reading isolated fetch result file ({task}): {e_read}"
                )
                return {} if task in ["info", "calendar"] else pd.DataFrame()
            finally:
                # Clean up
                if os.path.exists(file_path):
                    os.remove(file_path)
        else:
            # "data": None case or file missing
            if os.path.exists(temp_output):
                os.remove(temp_output)
            return (
                {}
                if task in ["info", "calendar"]
                else (pd.Series() if task == "dividends" else pd.DataFrame())
            )
    else:
        msg = response.get("message", "Unknown error")
        if "Too Many Requests" in msg or "429" in msg or "Rate Limit" in msg:
            logging.error(
                f"Isolated fetch worker reported RATE LIMIT (429): {msg}. Triggering 60s Global Cool-down."
            )
            with _RATE_LIMIT_LOCK:
                _LAST_RATE_LIMIT_TIME = time.time()
        else:
            logging.error(f"Isolated fetch worker reported error: {msg}")

        if os.path.exists(temp_output):
            os.remove(temp_output)
        return (
            {}
            if task in ["info", "calendar", "statements_batch"]
            else (pd.Series() if task == "dividends" else pd.DataFrame())
        )


def _run_isolated_fetch_impl(
    tickers, start, end, interval, task, period, timeout=180, **kwargs
):
    """
    Actual implementation of the isolated fetch. Routes through the persistent
    worker pool (default) or a one-shot subprocess (INVESTA_PERSISTENT_WORKER=0);
    both share the cool-down, payload, and response-parsing logic below.
    """
    # Check for global cool-down before starting (lock for consistent read)
    with _RATE_LIMIT_LOCK:
        elapsed_since_429 = time.time() - _LAST_RATE_LIMIT_TIME
        wait_time = max(0.0, _RATE_LIMIT_COOLDOWN - elapsed_since_429)
    if wait_time > 0:
        logging.warning(
            f"GLOBAL COOL-DOWN ACTIVE: Yahoo Finance rate limited us. Waiting {wait_time:.1f}s more before trying {task} batch..."
        )
        time.sleep(wait_time)

    temp_output = None
    try:
        # Create a temp file path for the worker to write to
        fd, temp_output = tempfile.mkstemp(suffix=".json")
        os.close(fd)  # Output file path only

        payload = {
            "task": task,
            "symbols": tickers,
            "start": str(start) if start else None,
            "end": str(end) if end else None,
            "interval": interval,
            "period": period,
            "output_file": temp_output,
        }
        # Add any extra kwargs (like statement_type, period_type)
        payload.update(kwargs)

        logging.debug(f"WORKER START ATTEMPT: Task={task}, Tickers={tickers[:3]}...")
        if _PERSISTENT_WORKER_ENABLED:
            response = _persistent_transport(payload, timeout)
        else:
            response = _subprocess_transport(payload, timeout)

        if response is None:
            # Transport failed (dead worker / non-zero exit / unparseable metadata).
            if os.path.exists(temp_output):
                os.remove(temp_output)
            return pd.DataFrame() if task not in ["info", "calendar"] else {}

        return _handle_worker_response(response, temp_output, task)

    except Exception as e:
        logging.error(f"Error running isolated fetch: {e}")
        if temp_output and os.path.exists(temp_output):
            os.remove(temp_output)
        return pd.DataFrame()


# --- EDGAR-preferred annual statements ---
#
# yfinance returns only 4-5 annual periods per company; the SEC XBRL store
# behind `edgar_provider` carries ~19 for the same filers, which is why the
# Buffett ranking reads EDGAR directly. The statement getters below merge the
# two so the per-stock views — statements tab, ratio history, DCF — see the
# same depth as the ranking instead of Yahoo's five years.
#
# EDGAR is the preferred source because it is the number the company actually
# filed. Yahoo is not discarded: it carries line items EDGAR does not tag
# (gross profit detail, R&D, working-capital rows) and it is fresher between
# ingests, so it fills every cell EDGAR leaves empty and never overwrites one.

# Yahoo normalises 52/53-week fiscal ends to a month end while EDGAR keeps the
# filed date: AAPL FY2025 is 2025-09-30 to Yahoo and 2025-09-27 as filed, and
# AAP's FY2025 straddles the new year (2025-12-31 vs 2026-01-03). Matching a
# Yahoo period to the nearest filed period within a fortnight collapses these
# onto one column; without it the same fiscal year appears twice.
_EDGAR_PERIOD_TOLERANCE = pd.Timedelta(days=15)

# The XBRL store holds 10-K facts only, so it can answer for annual periods.
_EDGAR_PERIOD_TYPE = "annual"
_EDGAR_QUARTERLY_PERIOD_TYPE = "quarterly"

# The ticker -> CIK map comes from the SEC and is the one part of this path that
# can touch the network. It is never fetched while a request waits: a stale or
# missing map degrades to Yahoo's five years for that one call and refreshes in
# the background. Blocking here would put a statement request behind `sec_get`'s
# three retries, which is minutes in the worst case.
_cik_map_lock = threading.Lock()
_cik_map: Optional[Dict[str, str]] = None
_cik_map_loaded_at = 0.0
_cik_map_refreshing = False
_CIK_MAP_TTL_SECONDS = 24 * 3600
# A failed fetch is retried sooner than a good one is refreshed, but not so often
# that an SEC outage means a refresh thread per request.
_CIK_MAP_RETRY_SECONDS = 600
_CIK_MAP_CACHE_SUBDIR = "edgar"
_CIK_MAP_CACHE_FILENAME = "ticker_cik_map.json"

# One `get_statements` call costs ~15 ms against the local store, and every
# request asks for all three statements of the same company in a row, so a
# short-lived memo turns three queries into one. Batch workers walking a few
# thousand symbols are the reason this matters.
_EDGAR_STATEMENT_TTL_SECONDS = 900.0
_EDGAR_STATEMENT_CACHE_MAX = 64
_edgar_statement_cache = BoundedTTLCache(
    max_size=_EDGAR_STATEMENT_CACHE_MAX, default_ttl=_EDGAR_STATEMENT_TTL_SECONDS
)
_edgar_quarterly_cache = BoundedTTLCache(
    max_size=_EDGAR_STATEMENT_CACHE_MAX, default_ttl=_EDGAR_STATEMENT_TTL_SECONDS
)
_edgar_statement_lock = threading.Lock()


def _cik_map_cache_path() -> str:
    directory = os.path.join(
        config.get_app_data_dir(), config.CACHE_DIR, _CIK_MAP_CACHE_SUBDIR
    )
    os.makedirs(directory, exist_ok=True)
    return os.path.join(directory, _CIK_MAP_CACHE_FILENAME)


def _load_cik_map_from_disk() -> Tuple[Optional[Dict[str, str]], float]:
    """
    The last map fetched, with its age in seconds.

    Survives restarts so a fresh process answers from EDGAR immediately instead
    of serving Yahoo's five years until the first refresh lands.
    """
    try:
        path = _cik_map_cache_path()
        blob = _safe_json_load(path)
        if not isinstance(blob, dict) or not isinstance(blob.get("map"), dict):
            return None, 0.0
        age = max(
            0.0,
            datetime.now(timezone.utc).timestamp() - float(blob.get("fetched_at", 0)),
        )
        return {str(k): str(v) for k, v in blob["map"].items()}, age
    except Exception as exc:
        logging.debug(f"EDGAR: ticker->CIK disk cache unreadable: {exc}")
        return None, 0.0


def _save_cik_map_to_disk(mapping: Dict[str, str]) -> None:
    try:
        with open(_cik_map_cache_path(), "w", encoding="utf-8") as handle:
            json.dump(
                {"fetched_at": datetime.now(timezone.utc).timestamp(), "map": mapping},
                handle,
            )
    except OSError as exc:
        logging.debug(f"EDGAR: could not cache ticker->CIK map: {exc}")


def _refresh_cik_map() -> None:
    """Fetch the SEC's map off the request path and publish it when it lands."""
    global _cik_map, _cik_map_loaded_at, _cik_map_refreshing
    try:
        import universe

        fetched = universe.get_cik_map()
    except Exception as exc:
        logging.debug(f"EDGAR: ticker->CIK map unavailable: {exc}")
        fetched = {}

    with _cik_map_lock:
        # An empty result means the SEC was unreachable. Keep the map already in
        # hand rather than blanking a working one; only the timestamp moves, so
        # the next attempt waits out the retry interval.
        if fetched:
            _cik_map = fetched
        elif _cik_map is None:
            _cik_map = {}
        _cik_map_loaded_at = time.monotonic()
        _cik_map_refreshing = False

    if fetched:
        _save_cik_map_to_disk(fetched)


def _cik_for_symbol(yf_symbol: str) -> Optional[str]:
    """
    The SEC CIK for a Yahoo symbol, or None when EDGAR cannot cover it.

    A suffixed symbol (PTT.BK, 0700.HK) is a foreign listing and an index or FX
    ticker is not a filer at all; neither appears in the SEC's map, so they are
    rejected without a lookup. Never blocks: an absent map means this call falls
    back to Yahoo while a refresh runs behind it.
    """
    if not yf_symbol:
        return None
    if any(marker in yf_symbol for marker in (".", "^", "=")):
        return None

    global _cik_map, _cik_map_loaded_at, _cik_map_refreshing
    with _cik_map_lock:
        if _cik_map is None:
            # First use in this process: adopt the map on disk, and age it so a
            # cached-but-old map still triggers the refresh below.
            from_disk, age = _load_cik_map_from_disk()
            if from_disk:
                _cik_map = from_disk
                _cik_map_loaded_at = time.monotonic() - age

        ttl = _CIK_MAP_TTL_SECONDS if _cik_map else _CIK_MAP_RETRY_SECONDS
        stale = _cik_map is None or (time.monotonic() - _cik_map_loaded_at) > ttl
        if stale and not _cik_map_refreshing:
            _cik_map_refreshing = True
            threading.Thread(
                target=_refresh_cik_map, name="edgar-cik-map", daemon=True
            ).start()

        return (_cik_map or {}).get(yf_symbol.upper()) or None


# Public alias: the cached, non-blocking resolver is useful to anything that has
# a ticker and needs the filer behind it (the track-record view, for one), and
# every caller should share this one map rather than fetching the SEC's again.
cik_for_symbol = _cik_for_symbol


def _edgar_annual_statements(cik: str) -> Dict[str, pd.DataFrame]:
    """All three EDGAR statements for one filer. Returns {} when unavailable."""
    cached = _edgar_statement_cache.get(cik)
    if cached is not None:
        return cached

    try:
        import edgar_provider

        statements = edgar_provider.get_statements(cik)
    except Exception as exc:
        # A missing store or an unreadable row is not an error here: the caller
        # still has Yahoo's five years.
        logging.debug(f"EDGAR: no statements for CIK {cik}: {exc}")
        statements = {}

    _edgar_statement_cache.set(cik, statements)
    return statements


def _edgar_quarterly_statements(cik: str) -> Dict[str, pd.DataFrame]:
    """
    All three EDGAR statements by fiscal quarter. Returns {} when unavailable.

    Quarterly facts are ingested per filer the first time someone asks for them,
    so the first view of a company pays one companyfacts download and every view
    after it reads the local store. A failed download leaves Yahoo's five
    quarters in place rather than an error.
    """
    cached = _edgar_quarterly_cache.get(cik)
    if cached is not None:
        return cached

    try:
        import edgar_provider

        # A user is waiting on this one, so the SEC gets a short budget: on a
        # timeout the statement still renders, from Yahoo's few quarters, and
        # the next view picks the history up.
        edgar_provider.ingest_company_quarterly(cik, timeout=20, retries=1)
        statements = edgar_provider.get_quarterly_statements(cik)
    except Exception as exc:
        logging.debug(f"EDGAR: no quarterly statements for CIK {cik}: {exc}")
        statements = {}

    _edgar_quarterly_cache.set(cik, statements)
    return statements


def _canonical_periods(statements: Dict[str, pd.DataFrame]) -> pd.DatetimeIndex:
    """
    Every filed period end across the three statements.

    Shared deliberately: `calculate_key_ratios_timeseries` intersects the income
    and balance columns, so snapping each statement to its own calendar could
    leave the two with no period in common and silently empty the ratio history.
    """
    stamps: Set[pd.Timestamp] = set()
    for frame in statements.values():
        if frame is None or frame.empty:
            continue
        stamps.update(pd.to_datetime(frame.columns, errors="coerce").dropna())
    return pd.DatetimeIndex(sorted(stamps))


def _snap_to_filed_period(stamp: Any, calendar: pd.DatetimeIndex) -> Any:
    """The filed period end `stamp` refers to, or `stamp` itself if it is new."""
    if len(calendar) == 0 or stamp is None or pd.isna(stamp):
        return stamp
    offsets = (calendar - stamp).map(abs)
    nearest = int(offsets.argmin())
    if offsets[nearest] <= _EDGAR_PERIOD_TOLERANCE:
        return calendar[nearest]
    return stamp


def _merge_with_edgar(
    yahoo_df: Optional[pd.DataFrame],
    edgar_df: pd.DataFrame,
    calendar: pd.DatetimeIndex,
) -> pd.DataFrame:
    """
    One statement carrying EDGAR's history and Yahoo's line-item breadth.

    EDGAR wins every cell it can fill; Yahoo supplies the rest. Rows keep
    statement order (EDGAR's line items first, then Yahoo-only ones) and columns
    stay newest-first, which is the order `financial_ratios` and every client
    already expect from yfinance.
    """
    merged = edgar_df.copy()
    merged.columns = pd.to_datetime(merged.columns, errors="coerce")
    merged = merged.loc[:, merged.columns.notna()]

    row_order = list(merged.index)

    if yahoo_df is not None and not yahoo_df.empty:
        yahoo = yahoo_df.copy()
        yahoo.columns = [
            _snap_to_filed_period(pd.to_datetime(col, errors="coerce"), calendar)
            for col in yahoo.columns
        ]
        yahoo = yahoo.loc[:, pd.notna(yahoo.columns)]
        # Two Yahoo periods can snap to one filed period only if Yahoo reported
        # the same fiscal year twice; keep the first and drop the duplicate,
        # since a duplicated axis cannot be aligned.
        yahoo = yahoo.loc[:, ~pd.Index(yahoo.columns).duplicated()]
        row_order += [row for row in yahoo.index if row not in set(merged.index)]
        merged = merged.combine_first(yahoo)

    merged = merged.reindex(row_order)
    return merged.sort_index(axis=1, ascending=False)


def _with_edgar_history(
    yf_symbol: str,
    statement_type: str,
    period_type: str,
    yahoo_df: Optional[pd.DataFrame],
) -> Optional[pd.DataFrame]:
    """Extend one Yahoo statement with the filed history, where EDGAR has it."""
    if period_type not in (_EDGAR_PERIOD_TYPE, _EDGAR_QUARTERLY_PERIOD_TYPE):
        return yahoo_df

    cik = _cik_for_symbol(yf_symbol)
    if not cik:
        return yahoo_df

    quarterly = period_type == _EDGAR_QUARTERLY_PERIOD_TYPE
    statements = (
        _edgar_quarterly_statements(cik) if quarterly else _edgar_annual_statements(cik)
    )
    edgar_df = statements.get(statement_type)
    if edgar_df is None or edgar_df.empty:
        return yahoo_df

    try:
        merged = _merge_with_edgar(yahoo_df, edgar_df, _canonical_periods(statements))
    except Exception as exc:
        logging.warning(
            f"EDGAR merge failed for {yf_symbol} {statement_type}, using Yahoo only: {exc}"
        )
        return yahoo_df

    before = 0 if yahoo_df is None or yahoo_df.empty else len(yahoo_df.columns)
    logging.debug(
        f"EDGAR: {yf_symbol} {statement_type} {before} -> {len(merged.columns)} {period_type} periods"
    )
    return merged


# --- Main Class ---
class MarketDataProvider:
    """
    Provides methods to fetch and cache market data (prices, FX, indices, historical)
    primarily using the yfinance library.
    """

    def __init__(
        self,
        hist_data_cache_dir_name="historical_data_cache",  # Name of the subdirectory for historical data
        current_cache_file=None,  # Default to None, path constructed if not absolute
        fundamentals_cache_dir="fundamentals_cache",  # Changed to directory name
        db_path=None,  # Persistent SQL database
    ):
        self.db = MarketDatabase(db_path)
        self.hist_data_cache_dir_name = (
            hist_data_cache_dir_name  # Store historical cache subdirectory name
        )
        self._session = None
        self.historical_fx_for_fallback: Dict[
            str, pd.DataFrame
        ] = {}  # Store recently fetched historical FX

        # Get centralized app data directory (cache subfolder)
        app_data_dir = config.get_app_data_dir()
        cache_dir = os.path.join(app_data_dir, config.CACHE_DIR)
        os.makedirs(cache_dir, exist_ok=True)

        # Construct full path for current_cache_file
        if current_cache_file is None:
            current_cache_file = config.DEFAULT_CURRENT_CACHE_FILE_PATH

        if os.path.isabs(current_cache_file):
            self.current_cache_file = current_cache_file
        else:
            self.current_cache_file = os.path.join(cache_dir, current_cache_file)

        # Construct full path for fundamentals_cache_dir
        if os.path.isabs(fundamentals_cache_dir):
            self.fundamentals_cache_dir = fundamentals_cache_dir
        else:
            self.fundamentals_cache_dir = os.path.join(
                cache_dir, fundamentals_cache_dir
            )

        # Ensure directory exists
        os.makedirs(self.fundamentals_cache_dir, exist_ok=True)

        # Construct full path for metadata_cache_dir
        self.metadata_cache_dir = os.path.join(cache_dir, "metadata_cache")
        os.makedirs(self.metadata_cache_dir, exist_ok=True)

        # Construct path for static_prices_dir (User-defined overrides)
        self.static_prices_dir = os.path.join(app_data_dir, "static_prices")
        os.makedirs(self.static_prices_dir, exist_ok=True)

        # Bounded in-memory quote caches with LRU/TTL expiration to prevent memory growth
        self._current_quotes_memory_cache = BoundedTTLCache(
            max_size=200, default_ttl=60.0
        )
        self._index_quotes_memory_cache = BoundedTTLCache(
            max_size=50, default_ttl=120.0
        )

        # logging.info("MarketDataProvider initialized.")

    def _get_historical_cache_dir(self) -> str:
        """Constructs and returns the full path to the historical data cache subdirectory."""
        app_data_dir = config.get_app_data_dir()
        hist_dir = os.path.join(
            app_data_dir, config.CACHE_DIR, self.hist_data_cache_dir_name
        )
        os.makedirs(hist_dir, exist_ok=True)
        return hist_dir

    def _get_historical_manifest_path(self) -> str:
        """Returns the full path to the manifest.json file for historical data."""
        return os.path.join(self._get_historical_cache_dir(), "manifest.json")

    def _get_historical_symbol_data_path(
        self, yf_symbol: str, data_type: str = "price", interval: str = "1d"
    ) -> str:
        """
        Returns the full path for an individual symbol's historical data file.
        data_type can be 'price' or 'fx'.
        """
        # Sanitize symbol for filename (replace characters not suitable for filenames)
        safe_yf_symbol = "".join(
            c if c.isalnum() or c in [".", "_", "-"] else "_" for c in yf_symbol
        )  # Allow . _ -
        # Append interval to filename if not daily
        interval_suffix = f"_{interval}" if interval != "1d" else ""
        filename = f"{safe_yf_symbol}_{data_type}{interval_suffix}.json"
        return os.path.join(self._get_historical_cache_dir(), filename)

    def _get_metadata_cache_path(self) -> str:
        """DEPRECATED: Returns the full path to the aggregate metadata cache file."""
        return os.path.join(self._get_historical_cache_dir(), METADATA_CACHE_FILE_NAME)

    def _get_symbol_metadata_path(self, yf_symbol: str) -> str:
        """Returns the full path for an individual symbol's metadata file."""
        safe_sym = "".join(
            c if c.isalnum() or c in [".", "_", "-"] else "_" for c in yf_symbol
        )
        return os.path.join(self.metadata_cache_dir, f"{safe_sym}.json")

    def _load_static_prices(self, symbol: str) -> Optional[pd.DataFrame]:
        """Loads static price data from the static_prices directory if it exists."""
        static_path = os.path.join(self.static_prices_dir, f"{symbol}.json")
        if os.path.exists(static_path):
            try:
                with open(static_path, "r") as f:
                    data = json.load(f)
                if not data:
                    return None
                df = pd.DataFrame.from_dict(data, orient="index")
                df.index = pd.to_datetime(df.index)
                df.index.name = "date"
                return df
            except Exception as e:
                logging.error(f"Error loading static prices for {symbol}: {e}")
        return None

    def _load_metadata_cache(self) -> Dict[str, Dict]:
        """Loads the metadata cache. Now just a shell for compatibility or return empty."""
        return {}  # Force empty to signal we need to check per-symbol files

    def _save_metadata_cache(self, cache: Dict[str, Dict]):
        """Saves the metadata cache. Now saves per-symbol files."""
        for sym, data in cache.items():
            path = self._get_symbol_metadata_path(sym)
            try:
                with open(path, "w") as f:
                    json.dump(data, f, indent=2)
            except Exception as e:
                logging.warning(f"Error saving metadata for {sym}: {e}")

    def _get_persistent_fx_cache_path(self) -> str:
        """Returns the full path to the persistent FX cache file."""
        return os.path.join(
            config.get_app_data_dir(), config.CACHE_DIR, PERSISTENT_FX_CACHE_FILE
        )

    def _load_persistent_fx_cache(
        self, allow_stale: bool = True
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        """Loads the persistent FX cache from disk."""
        path = self._get_persistent_fx_cache_path()
        content = _safe_json_load(path)
        if content:
            ts_str = content.get("timestamp")
            if ts_str:
                ts = datetime.fromisoformat(ts_str)
                age_seconds = (datetime.now(timezone.utc) - ts).total_seconds()
                # Return if within 24h OR if we explicitly allow stale data
                if allow_stale or age_seconds < PERSISTENT_FX_DURATION_HOURS * 3600:
                    if (
                        allow_stale
                        and age_seconds >= PERSISTENT_FX_DURATION_HOURS * 3600
                    ):
                        logging.info(
                            f"FX: Using STALE persistent cache (age: {age_seconds / 3600:.1f}h)"
                        )
                    return content.get("fx_rates", {}), content.get("fx_prev_close", {})
        return {}, {}

    def _save_persistent_fx_cache(
        self, fx_rates: Dict[str, float], fx_prev_close: Dict[str, float]
    ):
        """Saves the persistent FX cache to disk."""
        path = self._get_persistent_fx_cache_path()
        try:
            content = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "fx_rates": fx_rates,
                "fx_prev_close": fx_prev_close,
            }
            with open(path, "w") as f:
                json.dump(content, f, indent=2)
        except Exception as e:
            logging.warning(f"Error saving persistent FX cache: {e}")

    def _ensure_metadata_batch(self, yf_symbols: Set[str]) -> Dict[str, Dict]:
        """
        Ensures metadata (Name, Currency, Sector, Country, etc.) exists and is fresh for given symbols.
        Uses fragmented per-symbol caching to avoid OOM.
        PERF FIX (BN-05): Also pre-populates fundamentals cache when fetching info,
        eliminating the redundant second info subprocess call.
        """
        results = {}
        now_ts = datetime.now(timezone.utc)
        missing_symbols = []
        # Consecutive failure counts carried forward onto any placeholder we end
        # up rewriting, so the retry backoff lengthens instead of resetting.
        prior_placeholder_attempts: Dict[str, int] = {}

        # 1. Check fragmented cache first
        for sym in yf_symbols:
            meta_path = self._get_symbol_metadata_path(sym)
            cached_meta = _safe_json_load(meta_path)

            if cached_meta:
                ts_str = cached_meta.get("timestamp")
                if ts_str:
                    try:
                        entry_ts = datetime.fromisoformat(ts_str)
                        if (now_ts - entry_ts).days <= METADATA_CACHE_DURATION_DAYS:
                            # --- 1.1 Cache Validation ---
                            # Entries below the current schema version are stale, UNLESS they
                            # already have all the v3-required keys (legacy entries get grandfathered).
                            # 'exchangeTimezoneName' (v4) is deliberately NOT required here:
                            # demanding it would invalidate every entry at once and stampede
                            # ~4k symbols back through yfinance, while a v3 entry without it
                            # falls back to _fallback_market_timezone() and re-fetches on its
                            # own within METADATA_CACHE_DURATION_DAYS anyway.
                            entry_version = cached_meta.get("schema_version", 0)
                            v3_keys = (
                                "exchange",
                                "country",
                                "sector",
                                "industry",
                                "quoteType",
                            )
                            if entry_version >= METADATA_SCHEMA_VERSION or all(
                                k in cached_meta for k in v3_keys
                            ):
                                # --- 1.2 Placeholder expiry ---
                                # Validity above is judged on key *presence*, so a
                                # failed-fetch placeholder (every value None) passes
                                # it and would be served for the full 30 days —
                                # parking each affected holding in the "Unknown"
                                # allocation bucket for a month. Retry those on a
                                # backoff instead, so a transient yfinance outage
                                # heals on the next portfolio load.
                                if placeholder_needs_retry(cached_meta, now_ts):
                                    prior_placeholder_attempts[sym] = (
                                        cached_meta.get("placeholder_attempts") or 1
                                    )
                                    logging.info(
                                        f"Metadata cache for {sym} carries no "
                                        f"classification (failed fetch placeholder). "
                                        f"Retrying."
                                    )
                                else:
                                    results[sym] = cached_meta
                                    continue
                            else:
                                logging.debug(
                                    f"Metadata cache for {sym} is schema v{entry_version} "
                                    f"(current v{METADATA_SCHEMA_VERSION}). Invalidating."
                                )
                    except ValueError:
                        pass

            missing_symbols.append(sym)

        if not missing_symbols:
            return results

        # 2. Fetch missing
        _ensure_yfinance()
        if not YFINANCE_AVAILABLE:
            return results

        logging.info(
            f"Metadata Cache: Fetching missing metadata for {len(missing_symbols)} symbols..."
        )
        try:
            # REDUCED: Was 50. Smaller chunks prevent "poison" tickers from failing large groups.
            chunk_size = 20
            for i in range(0, len(missing_symbols), chunk_size):
                # Randomized throttling between metadata batches (adaptive:
                # small when calm, full 2-5s only after a recent rate limit).
                if i > 0:
                    wait = _adaptive_throttle_seconds(0.3, 1.0, 2.0, 5.0)
                    logging.info(
                        f"Metadata Throttling: Waiting {wait:.1f}s before next chunk..."
                    )
                    time.sleep(wait)

                chunk = missing_symbols[i : i + chunk_size]
                logging.info(
                    f"Metadata Fetch: Processing batch {i // chunk_size + 1}. Symbols: {len(chunk)}"
                )

                info_batch = _run_isolated_fetch(chunk, task="info")

                for sym in chunk:
                    info = info_batch.get(sym)
                    meta_entry = None
                    if info:
                        name = info.get("shortName") or info.get("longName") or sym
                        meta_entry = {
                            "name": name,
                            "currency": info.get("currency"),
                            "sector": info.get("sector"),
                            "industry": info.get("industry"),
                            "country": info.get(
                                "country"
                            ),  # PERF FIX (BN-07): Added for batch sector enrichment
                            "exchange": info.get("exchange"),
                            "fullExchangeName": info.get("fullExchangeName"),
                            "exchangeTimezoneName": info.get("exchangeTimezoneName"),
                            "quoteType": info.get("quoteType"),
                            "timestamp": now_ts.isoformat(),
                            "schema_version": METADATA_SCHEMA_VERSION,
                        }
                        # Fallback: if yfinance left country/sector/industry empty,
                        # try FMP. Common for ADRs (ASML, TSM) and thin coverage.
                        _maybe_enrich_with_fmp(meta_entry, sym)

                        # PERF FIX (BN-05): Also pre-populate fundamentals cache from same info fetch.
                        # This eliminates the redundant second _run_isolated_fetch(task="info")
                        # that get_fundamental_data_batch would otherwise trigger.
                        try:
                            div_rate = info.get("dividendRate", 0.0)
                            fund_entry = {
                                "dividendRate": div_rate if div_rate else 0.0,
                                "trailingAnnualDividendRate": info.get(
                                    "trailingAnnualDividendRate"
                                )
                                or div_rate
                                or 0.0,
                                "dividendYield": info.get("dividendYield", 0.0) or 0.0,
                                "exDividendDate": info.get("exDividendDate"),
                                "lastDividendValue": info.get("lastDividendValue", 0.0),
                                "lastDividendDate": info.get("lastDividendDate"),
                                "timestamp": now_ts.isoformat(),
                                "ticker_info": info,
                            }
                            self._save_fundamentals_cache({sym: fund_entry})
                        except Exception:
                            pass  # Non-critical: fundamentals will be fetched on demand if needed
                    else:
                        logging.warning(
                            f"Failed to fetch metadata for {sym}. Using placeholders."
                        )
                        # Currency stays unknown rather than guessed: this entry
                        # is persisted for METADATA_CACHE_DURATION_DAYS, so a
                        # wrong guess here misvalues the position for a month.
                        # Quote assembly infers a fallback per fetch instead.
                        meta_entry = {
                            "name": sym,
                            "currency": None,
                            "sector": None,
                            "industry": None,
                            "country": None,
                            "exchange": None,
                            "fullExchangeName": None,
                            "exchangeTimezoneName": None,
                            "quoteType": None,
                            "timestamp": now_ts.isoformat(),
                            "schema_version": METADATA_SCHEMA_VERSION,
                            # Nth consecutive failure; drives the retry backoff.
                            "placeholder_attempts": prior_placeholder_attempts.get(
                                sym, 0
                            )
                            + 1,
                        }
                        # yfinance fully failed — try FMP from scratch
                        _maybe_enrich_with_fmp(meta_entry, sym)

                    if meta_entry:
                        results[sym] = meta_entry
                        # Save immediately to fragmented cache
                        try:
                            with open(self._get_symbol_metadata_path(sym), "w") as f:
                                json.dump(meta_entry, f, indent=2)
                        except Exception:
                            pass
        except Exception as e_batch:
            logging.error(f"Error in metadata batch fetch: {e_batch}")

        return results

    def _get_fundamentals_cache_path(self) -> str:
        """DEPRECATED: Returns the full path to the aggregate fundamentals cache file."""
        return os.path.join(self.fundamentals_cache_dir, "fundamentals_aggregate.json")

    def _get_symbol_fundamentals_path(self, yf_symbol: str) -> str:
        """Returns the full path for an individual symbol's fundamentals file."""
        safe_sym = "".join(
            c if c.isalnum() or c in [".", "_", "-"] else "_" for c in yf_symbol
        )
        return os.path.join(self.fundamentals_cache_dir, f"{safe_sym}.json")

    def _load_fundamentals_cache(self) -> Dict[str, Dict]:
        """Loads the aggregate fundamentals cache. Now returns empty to force per-symbol check."""
        return {}

    def _save_fundamentals_cache(self, cache: Dict[str, Dict]):
        """Saves fundamentals to disk. Now saves per-symbol files."""
        for sym, entry in cache.items():
            path = self._get_symbol_fundamentals_path(sym)
            try:
                ticker_info = (
                    entry.get("ticker_info") if isinstance(entry, dict) else None
                )

                # Skip persisting sparse yfinance responses — the detail reader
                # treats <=8-key "data" as poisoned and would purge this file on
                # the next read, creating perpetual warning/refetch churn.
                if not isinstance(ticker_info, dict) or len(ticker_info) <= 8:
                    continue

                # Merge with existing data if any (legacy compatibility)
                existing = _safe_json_load(path) or {}

                # If existing is a legacy format (raw data directly), wrap it
                if "data" not in existing:
                    existing = {
                        "data": existing,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    }

                # Mirror the full ticker info into "data" so the per-symbol detail
                # reader (which only looks at "data") sees substantive content
                # instead of the empty dict left from the legacy wrap step above.
                #
                # Carry the reported quarters across the overwrite. Batch writers
                # fetch with minimal=True and never carry `_earnings_history`, so
                # a screener sweep would otherwise strip the figures off a blob a
                # full fetch had just filled in — and the dashboard's Events panel
                # would go back to saying a company "reported" without saying what.
                # The rows are settled history keyed by report day, so an older
                # copy is never wrong, only shorter.
                previous_history = (existing.get("data") or {}).get("_earnings_history")
                if isinstance(previous_history, dict) and not ticker_info.get(
                    "_earnings_history"
                ):
                    ticker_info = {**ticker_info, "_earnings_history": previous_history}

                existing["data"] = ticker_info
                existing["ticker_info"] = ticker_info

                # Copy other fields
                for k, v in entry.items():
                    if k != "ticker_info":
                        existing[k] = v

                with open(path, "w") as f:
                    json.dump(existing, f, indent=2, cls=NpEncoder)
            except Exception as e:
                logging.warning(f"Error saving fundamentals for {sym}: {e}")

    def get_earnings_history(
        self, yf_symbol: str, quarters: int = EARNINGS_BACKFILL_QUARTERS
    ) -> Dict[str, dict]:
        """
        Reported quarters for one symbol, keyed by market-local report day, fetched
        from Yahoo now. Same shape as the `_earnings_history` the full info fetch
        stashes on the fundamentals blob.
        """
        try:
            df = _run_isolated_fetch(
                [yf_symbol], task="earnings_dates", limit=quarters, timeout=60
            )
            return _earnings_history_from_frame(df)
        except Exception as e:
            logging.warning(f"Earnings history fetch failed for {yf_symbol}: {e}")
            return {}

    def _stash_earnings_history(self, yf_symbol: str, history: Dict[str, dict]) -> None:
        """
        Write reported quarters onto the symbol's cached fundamentals blob, so the
        next reader gets them for free and every surface tells the same story.
        Leaves the blob's timestamp and expiry alone — the figures are the only
        thing that changed, and they do not make the rest of it any fresher.
        """
        path = self._get_symbol_fundamentals_path(yf_symbol)
        entry = _safe_json_load(path)
        if not isinstance(entry, dict) or not isinstance(entry.get("data"), dict):
            return
        try:
            entry["data"]["_earnings_history"] = history
            if isinstance(entry.get("ticker_info"), dict):
                entry["ticker_info"]["_earnings_history"] = history
            with open(path, "w", encoding="utf-8") as f:
                json.dump(entry, f, indent=2, cls=NpEncoder)
        except Exception as e:
            logging.debug(f"Could not stash earnings history for {yf_symbol}: {e}")

    def with_reported_earnings(
        self, yf_symbol: str, info: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        `info` with the figures for a just-reported quarter attached.

        The reported EPS normally rides along with the blob (`_earnings_history`),
        but a blob written *before* a report, or by a batch writer that fetched
        minimal info, carries nothing for it. Rather than let the calendar say a
        company reported without saying what it printed, fetch that one table on
        demand and stash it back on the blob.

        A no-op unless a report landed inside EARNINGS_BACKFILL_WINDOW_DAYS and the
        blob has no figures for it, and rate-limited per symbol so a table Yahoo
        has genuinely not filled in yet is not re-fetched on every request.
        """
        if not isinstance(info, dict) or not info:
            return info

        now = datetime.now(timezone.utc)
        window = timedelta(days=EARNINGS_BACKFILL_WINDOW_DAYS)
        past = [m for m in _earnings_moments(info) if m <= now and now - m <= window]
        if not past or _has_reported_eps(info, max(past)):
            return info

        with _EARNINGS_BACKFILL_LOCK:
            last_try = _EARNINGS_BACKFILL_ATTEMPTS.get(yf_symbol)
            if last_try and now - last_try < timedelta(
                minutes=EARNINGS_BACKFILL_COOLDOWN_MINUTES
            ):
                return info
            _EARNINGS_BACKFILL_ATTEMPTS.set(yf_symbol, now)

        history = self.get_earnings_history(yf_symbol)
        if not history:
            return info

        # Union rather than replace: the fetched table is the newer word on the
        # quarters it covers, but an older blob may reach further back.
        existing = info.get("_earnings_history")
        merged = {**existing, **history} if isinstance(existing, dict) else history
        self._stash_earnings_history(yf_symbol, merged)
        logging.info(
            f"Backfilled reported earnings for {yf_symbol} ({len(history)} quarters)."
        )
        return {**info, "_earnings_history": merged}

    def get_fundamental_data_batch(self, yf_symbols: Set[str]) -> Dict[str, Dict]:
        """
        Fetches fundamental data for the given symbols using fragmented caching.
        """
        results = {}
        now_ts = datetime.now(timezone.utc)
        missing_symbols = []

        # 1. Check fragmented cache
        for sym in yf_symbols:
            path = self._get_symbol_fundamentals_path(sym)
            entry = _safe_json_load(path)
            if entry:
                try:
                    data = entry.get("data") if "data" in entry else entry
                    ts_str = entry.get("timestamp")
                    if ts_str:
                        entry_ts = datetime.fromisoformat(ts_str)
                        if (now_ts - entry_ts).days < 1:
                            results[sym] = data
                            continue
                except Exception:
                    pass
            missing_symbols.append(sym)

        if not missing_symbols:
            return results

        # 2. Fetch missing
        _ensure_yfinance()
        if not YFINANCE_AVAILABLE:
            return results

        logging.info(
            f"Fundamentals: Fetching missing data for {len(missing_symbols)} symbols..."
        )
        try:
            # REDUCED: Was 50. Smaller chunks prevent "poison" tickers from failing large groups.
            chunk_size = 20
            for i in range(0, len(missing_symbols), chunk_size):
                chunk = list(missing_symbols)[i : i + chunk_size]
                logging.info(
                    f"Fundamentals Fetch: Processing batch {i // chunk_size + 1}. Symbols: {len(chunk)}"
                )

                info_batch = _run_isolated_fetch(chunk, task="info")

                market_closed_now = not is_market_open()
                for sym in chunk:
                    info = info_batch.get(sym)
                    if info:
                        div_rate = info.get("dividendRate", 0.0)
                        div_yield = info.get("dividendYield", 0.0)

                        entry = {
                            "dividendRate": div_rate if div_rate else 0.0,
                            "trailingAnnualDividendRate": info.get(
                                "trailingAnnualDividendRate"
                            )
                            or div_rate
                            or 0.0,
                            "dividendYield": div_yield if div_yield else 0.0,
                            "exDividendDate": info.get("exDividendDate"),
                            "lastDividendValue": info.get("lastDividendValue", 0.0),
                            "lastDividendDate": info.get("lastDividendDate"),
                            "timestamp": now_ts.isoformat(),
                            "ticker_info": info,  # Store full info if we fetched it anyway
                        }
                        results[sym] = entry
                        # Save fragmented
                        self._save_fundamentals_cache({sym: entry})
                    else:
                        # Reliable symbols after-hours: yfinance often returns no
                        # info during the data-refresh window. Cached entries (if
                        # any) are still used; demote the noise to INFO.
                        if market_closed_now and (
                            sym in RELIABLE_SYMBOLS or sym.startswith("^")
                        ):
                            logging.info(
                                f"Failed to fetch fundamentals for {sym} (isolated, after-hours — using cache)."
                            )
                        else:
                            logging.warning(
                                f"Failed to fetch fundamentals for {sym} (isolated)."
                            )
        except Exception as e_batch:
            logging.error(f"Error in fundamentals batch fetch: {e_batch}")

        return results

    def get_ticker_details_batch(self, yf_symbols: Set[str]) -> Dict[str, Dict]:
        """
        Fetches detailed ticker info (for screener) and caches it using fragmented files.
        """
        results = {}
        now_ts = datetime.now(timezone.utc)
        missing_symbols = []

        # 1. Check fragmented cache
        for sym in yf_symbols:
            path = self._get_symbol_fundamentals_path(sym)
            entry = _safe_json_load(path)
            if entry:
                try:
                    # Ticker info might be in "data" (singular fetch) or directly in entry (batch fetch)
                    info = entry.get("ticker_info") or entry.get("data")
                    ts_str = entry.get("timestamp")

                    if info and ts_str:
                        entry_ts = datetime.fromisoformat(ts_str)
                        if (now_ts - entry_ts).days < 1:
                            results[sym] = info
                            continue
                except Exception:
                    pass
            missing_symbols.append(sym)

        if missing_symbols:
            logging.info(
                f"TickerDetails: Fetching for {len(missing_symbols)} symbols..."
            )
            try:
                # Keep batch size small to avoid huge memory in result reconstruction
                chunk_size = 25
                yf_symbols_list = list(missing_symbols)
                for i in range(0, len(yf_symbols_list), chunk_size):
                    chunk = yf_symbols_list[i : i + chunk_size]
                    logging.info(
                        f"TickerDetails Fetch: Processing isolated batch {i // chunk_size + 1}. Symbols: {len(chunk)}"
                    )
                    # Use minimal=True to avoid OOM on large batches (skips analyst/ETF details)
                    info_batch = _run_isolated_fetch(chunk, task="info", minimal=True)

                    for sym in chunk:
                        info = info_batch.get(sym)
                        if info:
                            results[sym] = info
                            # Save to fragmented cache
                            entry = {
                                "ticker_info": info,
                                "timestamp": now_ts.isoformat(),
                                "trailingAnnualDividendRate": info.get(
                                    "dividendRate", 0.0
                                ),
                                "dividendYield": info.get("dividendYield", 0.0),
                            }
                            self._save_fundamentals_cache({sym: entry})
            except Exception as e:
                logging.error(f"Error in ticker details fetch: {e}")

        return results

    def get_financial_statements_batch(
        self, yf_symbols: List[str], frequency: str = "annual"
    ) -> Dict[str, Dict[str, pd.DataFrame]]:
        """
        Fetches Financials, Balance Sheet, and Cash Flow for a batch of symbols using consolidated isolated fetches.
        Returns a nested dictionary: {symbol: {'financials': df, 'balance_sheet': df, 'cashflow': df}}
        """
        results = {
            sym: {"financials": None, "balance_sheet": None, "cashflow": None}
            for sym in yf_symbols
        }

        # Ensure yfinance is available
        _ensure_yfinance()
        if not YFINANCE_AVAILABLE:
            return results

        period_type = "quarterly" if frequency == "quarterly" else "annual"
        logging.info(
            f"Batch fetching financial statements ({period_type}) for {len(yf_symbols)} symbols..."
        )

        # Chunking to keep memory manageable while reducing process startups
        chunk_size = 10  # Financials are large, keep chunks small
        yf_symbols_list = list(yf_symbols)

        for i in range(0, len(yf_symbols_list), chunk_size):
            chunk = yf_symbols_list[i : i + chunk_size]
            logging.info(
                f"Statements Fetch: Processing batch {i // chunk_size + 1}/{len(yf_symbols_list) // chunk_size + 1} (Size: {len(chunk)})"
            )

            try:
                # Use the new consolidated task
                batch_data = _run_isolated_fetch(
                    chunk, task="statements_batch", period_type=period_type
                )

                if batch_data:
                    for sym, sym_data in batch_data.items():
                        if sym_data:
                            processed_sym_data = {}
                            for stmt_type in [
                                "financials",
                                "balance_sheet",
                                "cashflow",
                            ]:
                                json_str = sym_data.get(stmt_type)
                                if json_str:
                                    try:
                                        from io import StringIO

                                        processed_sym_data[stmt_type] = pd.read_json(
                                            StringIO(json_str), orient="split"
                                        )
                                    except Exception as e_parse:
                                        logging.warning(
                                            f"Error parsing {stmt_type} for {sym}: {e_parse}"
                                        )
                                        processed_sym_data[stmt_type] = pd.DataFrame()
                                else:
                                    processed_sym_data[stmt_type] = pd.DataFrame()
                            results[sym] = processed_sym_data
            except Exception as e_batch:
                logging.error(
                    f"Error in statements batch {i // chunk_size + 1}: {e_batch}"
                )

        return results

    def _archive_closes_for_prev_close(
        self, yf_symbols: Set[str], now_utc: date
    ) -> Dict[str, List[Tuple[date, float]]]:
        """Recent archived daily closes, for repairing a gapped live download.

        Returns ``{yf_symbol: [(session_date, close), ...]}`` over the last two
        weeks. Read on the split-adjusted basis so the closes are comparable
        with the live quote, which Yahoo also serves split-adjusted; today's own
        bar is included and the caller discards it, since only sessions strictly
        before the quote's date can be its previous close.

        A failure here is never fatal — the caller falls back to the download's
        own second-to-last bar, which is what it used before.
        """
        if not yf_symbols:
            return {}

        window_start = now_utc - timedelta(days=14)
        out: Dict[str, List[Tuple[date, float]]] = {}
        try:
            frames = self.db.get_ohlcv_batch(
                sorted(yf_symbols),
                window_start,
                now_utc,
                interval="1d",
                adjust=ADJUST_SPLIT,
            )
        except Exception as e_archive:
            logging.warning(f"Archive previous-close lookup failed: {e_archive}")
            return {}

        for symbol, frame in frames.items():
            if frame is None or frame.empty or "Close" not in frame.columns:
                continue
            series = []
            for ts, close in frame["Close"].dropna().items():
                day = ts.date() if hasattr(ts, "date") else ts
                series.append((day, float(close)))
            if series:
                out[symbol] = series
        return out

    @profile
    def get_current_quotes(
        self,
        internal_stock_symbols: List[str],
        required_currencies: Set[str],
        user_symbol_map: Dict[str, str],
        user_excluded_symbols: Set[str],
    ) -> Tuple[Dict[str, Dict], Dict[str, float], bool, bool]:
        """
        Fetches current market quotes (price, change, currency) for given stock symbols
        and required FX rates against USD. Uses MarketDataProvider caching.
        OPTIMIZED: Uses batch fetching (yf.download) and metadata caching.
        """
        logging.info(
            f"Getting current quotes for {len(internal_stock_symbols)} symbols and FX for {len(required_currencies)} symbols."
        )

        # Ensure yfinance is available
        _ensure_yfinance()
        if not YFINANCE_AVAILABLE:
            return {}, {}, {}, True, True  # Treat as error

        has_warnings = False
        has_errors = False
        results = {}

        # --- 1. Map internal symbols to YF tickers ---
        yf_symbols_to_fetch = set()
        internal_to_yf_map_local = {}
        for internal_symbol in set(internal_stock_symbols):
            if is_cash_symbol(internal_symbol):
                continue
            yf_symbol = map_to_yf_symbol(
                internal_symbol, user_symbol_map, user_excluded_symbols
            )
            if yf_symbol:
                yf_symbols_to_fetch.add(yf_symbol)
                internal_to_yf_map_local[internal_symbol] = yf_symbol
            else:
                logging.debug(
                    f"Symbol '{internal_symbol}' excluded or unmappable. Skipping."
                )
                has_warnings = True

        if not yf_symbols_to_fetch:
            # Still process FX if needed, so don't return early
            pass

        # --- 2. Caching Logic for Current Quotes (Short-term Price Cache) ---
        # v11_1M_CACHE: Updated to v11 to force refresh for Exchange/Market data.
        cache_key = f"CURRENT_QUOTES_v11_1M_CACHE::{'_'.join(sorted(yf_symbols_to_fetch))}::{'_'.join(sorted(required_currencies))}"
        cached_quotes = None
        cached_fx = None
        cached_fx_prev = None
        cache_valid = False

        # Fast in-memory cache lookup.
        #
        # Freshness is judged HERE, against the market state right now — never
        # against the state at the moment the entry was written. An entry stored
        # while the market was shut carries the closed window (an hour), and
        # baking that into its expiry froze the whole portfolio on the previous
        # session's closes for up to an hour *into* the next open: every request
        # hit this fast path and returned yesterday's prices, so the total value
        # did not move while the tape did. The entry keeps the time it was
        # computed and is re-measured on every read, exactly as the file cache
        # below already does.
        in_memory_cached = self._current_quotes_memory_cache.get(cache_key)
        if in_memory_cached is not None:
            cached_quotes, cached_fx, cached_fx_prev, computed_at = in_memory_cached
            if time.time() - computed_at < _quote_cache_ttl_seconds():
                logging.debug(
                    f"Using in-memory cache for current quotes (Key: {cache_key[:30]}...)"
                )
                return cached_quotes, cached_fx, cached_fx_prev, False, has_warnings
            # The session opened under it: drop it and re-read/re-fetch.
            self._current_quotes_memory_cache.delete(cache_key)
            cached_quotes = cached_fx = cached_fx_prev = None

        if os.path.exists(self.current_cache_file):
            try:
                with open(self.current_cache_file, "r") as f:
                    cache_data = json.load(f)
                if cache_data.get("cache_key") == cache_key:
                    cache_timestamp_str = cache_data.get("timestamp")
                    if cache_timestamp_str:
                        cache_timestamp = datetime.fromisoformat(cache_timestamp_str)
                        cache_age = datetime.now(timezone.utc) - cache_timestamp
                        if (
                            cache_age.total_seconds()
                            < _quote_cache_ttl_seconds()  # BN-06: adaptive open/closed window
                        ):
                            cached_quotes = cache_data.get("quotes")
                            cached_fx = cache_data.get("fx_rates")
                            cached_fx_prev = cache_data.get("fx_prev_close")
                            if cached_quotes is not None and cached_fx is not None:
                                cache_valid = True
                                # Carry the file's own fetch time into memory, so
                                # the entry ages from when the quotes were taken
                                # rather than from when they were read.
                                self._current_quotes_memory_cache.set(
                                    cache_key,
                                    (
                                        cached_quotes,
                                        cached_fx,
                                        cached_fx_prev,
                                        time.time() - cache_age.total_seconds(),
                                    ),
                                    ttl=QUOTE_CACHE_TTL_CLOSED_SECONDS,
                                )
                                logging.info(
                                    f"Using valid cache for current quotes (Key: {cache_key[:30]}...). Age: {datetime.now(timezone.utc) - cache_timestamp}"
                                )
            except Exception as e:
                logging.warning(f"Error reading current quotes cache: {e}")

        if cache_valid:
            return cached_quotes, cached_fx, cached_fx_prev, False, has_warnings

        # --- 3. FETCHING FRESH DATA (Optimized) ---

        # 3a. Ensure Metadata (Name, Currency) - Long-lived cache
        # PERF FIX (BN-05): This now also pre-populates fundamentals cache,
        # so the separate get_fundamental_data_batch call below will find
        # all data already cached and skip its own subprocess fetch.
        metadata_map = self._ensure_metadata_batch(yf_symbols_to_fetch)

        # 3c. Fetch Fundamentals (Dividends) - Cached
        # After BN-05, this will mostly be cache hits (populated by metadata fetch above).
        fundamentals_map = self.get_fundamental_data_batch(yf_symbols_to_fetch)

        # 3b. Batch Fetch Prices using yf.download (Existing Logic)
        stock_data_yf = {}
        # Session date of the last usable DAILY bar, per internal symbol. The 1m
        # pass compares against this (not against the server/UTC date) to decide
        # whether its intraday price is fresher than the daily one.
        daily_session_dates: Dict[str, Any] = {}
        if yf_symbols_to_fetch:
            # --- 3b. Batch Fetch Sparklines (and fallback prices) using yf.download ---
            logging.info(
                f"Batch fetching sparklines/history for {len(yf_symbols_to_fetch)} symbols..."
            )
            try:
                # Use chunked download for reliability and to avoid process/memory limits with 500+ symbols
                all_dfs = []
                yf_symbols_list = list(yf_symbols_to_fetch)
                # UPDATED: Increased to 100 for better throughput on large universes like S&P 500
                # REDUCED: Was 100. Smaller chunk size to further limit peak memory spike per subprocess.
                # REDUCED: Was 50. Smaller chunks for better isolation of problematic tickers.
                chunk_size = 20

                for i in range(0, len(yf_symbols_list), chunk_size):
                    chunk = yf_symbols_list[i : i + chunk_size]
                    logging.info(
                        f"Batch Quote Fetch: Processing chunk {i // chunk_size + 1} ({len(chunk)} symbols)"
                    )

                    # A month of daily bars: enough for the one-month trend
                    # line the clients draw, and the price/previous-close logic
                    # below only ever looks at the tail.
                    df_chunk = _run_isolated_fetch(
                        chunk, period="1mo", interval="1d", task="history"
                    )

                    if not df_chunk.empty:
                        all_dfs.append(df_chunk)

                # During after-hours, sparkline empties for reliable symbols are
                # expected (yfinance often has gaps between session close and the
                # daily refresh) — log at INFO instead of WARN to keep logs clean.
                all_reliable_sparkline = all(
                    s in RELIABLE_SYMBOLS or s.startswith("^") for s in yf_symbols_list
                )
                quiet_empty = all_reliable_sparkline and not is_market_open()

                if not all_dfs:
                    msg = "Batch price fetch returned empty DataFrames for all chunks."
                    if quiet_empty:
                        logging.info(
                            f"{msg} (after-hours, reliable symbols — expected)"
                        )
                    else:
                        logging.warning(msg)
                    df = pd.DataFrame()
                else:
                    # Concatenate all chunks
                    # Note: axis=1 for columns (different symbols)
                    df = pd.concat(all_dfs, axis=1, sort=True)  # dates sorted, as pandas did by default before 4

                if df.empty:
                    msg = "Combined batch price fetch resulted in empty DataFrame."
                    if quiet_empty:
                        logging.info(
                            f"{msg} (after-hours, reliable symbols — expected)"
                        )
                    else:
                        logging.warning(msg)
                else:
                    # Current UTC date for filtering
                    now_utc = datetime.now(timezone.utc).date()

                    # Yahoo's live window drops whole sessions. On 2026-08-31
                    # the daily series for every US equity ran ...26, 27, 31 —
                    # Friday the 28th simply absent — so `vals[-2]` below, which
                    # trusts the download to be gap-free, priced the day against
                    # Thursday and reported a two-session move as today's. NOW
                    # read +5.1% against a real +0.6%, AMZN +1.6% against -2.3%,
                    # and a portfolio down $25.7k showed up $1.5k, with the
                    # index card beside it (a different fetch, which had the
                    # Friday bar) correctly red.
                    #
                    # The archive is the authority on which sessions exist: it
                    # is written from the same source but accumulated, so a bar
                    # missing from one window is still on disk. A row it holds
                    # between the download's last two dates is proof of a hole.
                    archive_closes = self._archive_closes_for_prev_close(
                        set(internal_to_yf_map_local.values()), now_utc
                    )

                    # Process results
                    for internal_sym, yf_sym in internal_to_yf_map_local.items():
                        try:
                            price = None
                            prev_close = None
                            sparkline = []
                            sparkline_1m = []
                            price_from_archive = False

                            # Handle yf.download structure using robust helper
                            sym_df = _extract_ticker_from_df(df, yf_sym)

                            if not sym_df.empty:
                                # Check for Close or Price column
                                col_name = (
                                    "Close"
                                    if "Close" in sym_df.columns
                                    else sym_df.columns[0]
                                )

                                valid_days = sym_df.dropna(subset=[col_name])
                                if not valid_days.empty:
                                    # 1. Determine Stable Previous Close (Always Yesterday or earlier)
                                    # Filter for dates strictly less than today (UTC)
                                    # Note: Determining 'Today' is tricky with timezones.
                                    # Ideally use the last available data point that is NOT today.
                                    # If the last point is today, use the one before it.
                                    # If the last point is older than today, use it? No, that's current price.

                                    # Let's simplify: Take the last 2 points.
                                    vals = valid_days[col_name].tolist()
                                    dates_idx = valid_days.index.to_list()

                                    # Build sparklines. Both windows come out of
                                    # the one fetch: `sparkline_7d` is what the
                                    # web table column and the watchlist read,
                                    # `sparkline_1m` is the trend line on the
                                    # holdings cards (~22 trading days).
                                    closes = [float(v) for v in vals]
                                    sparkline = closes[-7:]
                                    sparkline_1m = closes[-22:]

                                    if len(vals) > 0:
                                        last_val = float(vals[-1])
                                        last_date = dates_idx[-1]
                                        if hasattr(last_date, "date"):
                                            last_date = last_date.date()

                                        # Default assumptions
                                        price = last_val

                                        # To find prev_close, we look for the last point BEFORE last_date
                                        # OR if last_date is today, we definitely want the one before it.
                                        # If last_date is NOT today (stale), then that IS the close of that day,
                                        # and prev_close should be the one before THAT.

                                        # Logic:
                                        # If the last data point's date is strictly LESS than today (in UTC context),
                                        # it means we have NO data for today yet (market closed or delayed).
                                        # In this case, Price = YesterdayClose.
                                        # To avoid showing "Yesterday's Change" as "Today's Change", we set Change = 0.
                                        # This is done by setting prev_close = price.

                                        # However, if last_date == today, then:
                                        # Price = TodayCurrent.
                                        # PrevClose = The point before it (Yesterday).

                                        is_today = last_date == now_utc
                                        # Allow for timezone diffs (e.g. Asia vs UTC).
                                        # If last_date is AHEAD of now_utc (tomorrow?), treat as today.
                                        if last_date >= now_utc:
                                            is_today = True

                                        # Whether the last bar is today or a
                                        # stale close, the previous close is the
                                        # session before it: when the market is
                                        # shut the clients show the last open
                                        # day's move, not a flat zero.
                                        prev_date = None
                                        if len(vals) >= 2:
                                            prev_close = float(vals[-2])
                                            prev_date = dates_idx[-2]
                                            if hasattr(prev_date, "date"):
                                                prev_date = prev_date.date()
                                        else:
                                            prev_close = (
                                                last_val  # No history, change=0
                                            )

                                        # Repair a hole: if the archive holds a
                                        # session between the download's last two
                                        # bars, that session is the real previous
                                        # close and the download skipped it.
                                        earlier = [
                                            (d, c)
                                            for d, c in archive_closes.get(yf_sym, ())
                                            if d < last_date
                                        ]
                                        if earlier:
                                            arch_date, arch_close = max(earlier)
                                            if (
                                                prev_date is None
                                                or arch_date > prev_date
                                            ):
                                                logging.info(
                                                    f"{yf_sym}: download skipped {arch_date}; "
                                                    f"taking previous close {arch_close} from the archive "
                                                    f"instead of {prev_close} @ {prev_date}"
                                                )
                                                prev_close = float(arch_close)
                                                prev_date = arch_date

                                        # The other end of the window: Yahoo
                                        # sometimes serves the newest session
                                        # with OHLC and volume but a null Close,
                                        # and the dropna above discards the
                                        # whole row. The quote then falls back a
                                        # session, and over a weekend no 1m bar
                                        # is left to correct it: on Sunday
                                        # 2026-08-30, 63 of 77 symbols were
                                        # priced at Thursday's close, valuing
                                        # the portfolio at 1,916,092 against a
                                        # true 1,943,167. The archive already
                                        # held Friday's closes, so a session it
                                        # holds past the download's last one
                                        # is the price, and the day change is
                                        # measured against the session before
                                        # it.
                                        archived = archive_closes.get(yf_sym, ())
                                        newer = sorted(
                                            (d, c) for d, c in archived if d > last_date
                                        )
                                        if newer:
                                            new_date, new_close = newer[-1]
                                            before = [
                                                (d, c)
                                                for d, c in archived
                                                if last_date <= d < new_date
                                            ]
                                            logging.info(
                                                f"{yf_sym}: download ends {last_date} at {last_val}; "
                                                f"archive holds {new_date} at {new_close} — pricing from the archive"
                                            )
                                            prev_date, prev_close = (
                                                max(before)
                                                if before
                                                else (last_date, last_val)
                                            )
                                            prev_close = float(prev_close)
                                            price = float(new_close)
                                            last_date = new_date
                                            is_today = new_date >= now_utc
                                            price_from_archive = True
                                            sparkline = (
                                                sparkline + [float(c) for _, c in newer]
                                            )[-7:]
                                            sparkline_1m = (
                                                sparkline_1m
                                                + [float(c) for _, c in newer]
                                            )[-22:]

                                        daily_session_dates[internal_sym] = last_date

                                        logging.debug(
                                            f"{yf_sym} Download: LastDate={last_date}, IsToday={is_today}, Price={price}, Prev={prev_close}"
                                        )

                            # Retrieve metadata
                            meta = metadata_map.get(yf_sym, {})
                            currency = meta.get("currency") or _fallback_currency(
                                yf_sym
                            )
                            name = meta.get("name")

                            # Retrieve fundamentals
                            fund = fundamentals_map.get(yf_sym, {})

                            if price is not None and currency:
                                change = (
                                    (price - prev_close)
                                    if (price and prev_close)
                                    else 0.0
                                )
                                change_pct = (
                                    ((change / prev_close) * 100.0)
                                    if (change and prev_close)
                                    else 0.0
                                )
                                stock_data_yf[internal_sym] = {
                                    "price": price,
                                    "change": change,
                                    "changesPercentage": change_pct,
                                    "currency": currency.upper(),
                                    "name": name,
                                    "exchange": meta.get("exchange"),
                                    "fullExchangeName": meta.get("fullExchangeName"),
                                    "quoteType": meta.get("quoteType"),
                                    "source": "archive_daily_close"
                                    if price_from_archive
                                    else (
                                        "yf_batch_download_stale_safe"
                                        if not is_today
                                        else "yf_batch_download"
                                    ),
                                    "timestamp": datetime.now(timezone.utc).isoformat(),
                                    "dividendRate": fund.get("dividendRate", 0),
                                    "trailingAnnualDividendRate": fund.get(
                                        "trailingAnnualDividendRate", 0
                                    ),
                                    "lastDividendValue": fund.get(
                                        "lastDividendValue", 0
                                    ),
                                    "dividendYield": fund.get("dividendYield", 0),
                                    "sparkline_7d": sparkline,
                                    "sparkline_1m": sparkline_1m,
                                }
                            else:
                                # Don't warn yet, fast_info might fix it
                                pass

                        except Exception as e_sym:
                            logging.warning(
                                f"Error processing batch result for {yf_sym}: {e_sym}"
                            )

            except Exception as e_down:
                logging.error(f"Batch download failed: {e_down}")
                # Don't set error yet, try fast_info

            # --- 3c. Batch Real-Time Price Fetch (Optimized) ---
            # Replace sequential fast_info (slow/flakey) with batched 1m download
            logging.info(
                f"Batch fetching 1m intraday data for {len(yf_symbols_to_fetch)} symbols (Real-Time)..."
            )
            try:
                # Download 1m data for the last 1 day.
                # This gives us the very latest traded price (Close of last minute bar).
                # Much faster than 50 HTTP requests for fast_info.
                # Use isolated fetch for 1m intraday data
                # prepost: pre-market and after-hours bars too, so the price
                # keeps moving from 04:00 to 20:00 New York time. A pre-market
                # bar is dated the session it opens, so the rule below measures
                # it against the last regular close; an after-hours bar is dated
                # the session it follows, so it is measured against that
                # session's previous close, like the regular price it extends.
                df_rt = _run_isolated_fetch(
                    list(yf_symbols_to_fetch),
                    period="1d",
                    interval="1m",
                    task="history",
                    prepost=True,
                )

                if not df_rt.empty:
                    # Parse 1m results
                    for internal_sym, yf_sym in internal_to_yf_map_local.items():
                        try:
                            price_rt = None
                            last_rt_date = None

                            # Extract 1m Series — same helper as the daily leg, so
                            # both legs cope with every column shape yfinance
                            # returns (flat, MultiIndex either way round).
                            sym_df_rt = _extract_ticker_from_df(df_rt, yf_sym)

                            if not sym_df_rt.empty and "Close" in sym_df_rt.columns:
                                # Take the last bar this symbol actually TRADED, not
                                # the last row of the frame. The 1m frames of every
                                # market share one index, so a portfolio holding both
                                # US and Asian names ends on rows where the other
                                # market is all-NaN — reading iloc[-1] there dropped
                                # the intraday price and fell back to a stale daily bar.
                                valid_rt = sym_df_rt.dropna(subset=["Close"])
                                if valid_rt.empty:
                                    continue
                                last_row = valid_rt.iloc[-1]
                                price_rt = float(last_row["Close"])

                                # Only reject the intraday price when it is OLDER
                                # than the daily bar we already have. Comparing it
                                # against the server's UTC date instead threw away
                                # the newest session for every US symbol between
                                # 20:00 UTC and the next open — exactly when the
                                # daily bar for that session is often still missing
                                # from Yahoo — leaving the portfolio valued a full
                                # session behind. Market dates belong to the market,
                                # not to UTC or to the server's clock.
                                meta = metadata_map.get(yf_sym, {})
                                tz_name = meta.get(
                                    "exchangeTimezoneName"
                                ) or _fallback_market_timezone(yf_sym)
                                if (
                                    hasattr(last_row.name, "tz_convert")
                                    and last_row.name.tzinfo is not None
                                ):
                                    try:
                                        last_rt_date = last_row.name.tz_convert(
                                            tz_name
                                        ).date()
                                    except Exception:
                                        last_rt_date = last_row.name.date()
                                elif hasattr(last_row.name, "date"):
                                    last_rt_date = last_row.name.date()
                                else:
                                    last_rt_date = last_row.name
                                daily_date = daily_session_dates.get(internal_sym)
                                if daily_date is not None and last_rt_date < daily_date:
                                    # Genuinely stale 1m data — the daily bar is newer.
                                    price_rt = None

                            if price_rt and price_rt > 0:
                                entry = stock_data_yf.get(internal_sym)
                                if entry:
                                    # The entry from the daily download carries the
                                    # sparkline and metadata; the 1m price supersedes
                                    # its price. Which close the change is measured
                                    # against depends on the session the 1m bar came
                                    # from:
                                    #   same session as the daily bar -> that bar's own
                                    #     previous close (price - change)
                                    #   a LATER session than the daily bar (Yahoo has
                                    #     not published the daily bar yet) -> the daily
                                    #     bar itself IS the previous close
                                    daily_date = daily_session_dates.get(internal_sym)
                                    if (
                                        daily_date is not None
                                        and last_rt_date is not None
                                        and last_rt_date > daily_date
                                    ):
                                        prev_close_derived = entry["price"]
                                    else:
                                        prev_close_derived = (
                                            entry["price"] - entry["change"]
                                        )

                                    # Recalculate with New Price
                                    change_new = price_rt - prev_close_derived
                                    change_pct_new = (
                                        (change_new / prev_close_derived) * 100.0
                                        if prev_close_derived
                                        else 0.0
                                    )

                                    entry["price"] = price_rt
                                    entry["change"] = change_new
                                    entry["changesPercentage"] = change_pct_new
                                    entry["source"] = "yf_batch_1m_intraday"
                                    entry["timestamp"] = datetime.now(
                                        timezone.utc
                                    ).isoformat()

                                    stock_data_yf[internal_sym] = entry
                                else:
                                    # No daily entry? (Maybe failed daily but succeeded intraday)
                                    # Create entry from intraday price
                                    meta = metadata_map.get(yf_sym, {})
                                    curr = meta.get("currency") or _fallback_currency(
                                        yf_sym
                                    )
                                    if not curr:
                                        # Unknown currency: valuing a foreign
                                        # price as dollars is worse than having
                                        # no quote at all.
                                        continue
                                    stock_data_yf[internal_sym] = {
                                        "price": price_rt,
                                        "change": 0.0,
                                        "changesPercentage": 0.0,
                                        "currency": curr.upper(),
                                        "name": meta.get("name") or yf_sym,
                                        "exchange": meta.get("exchange"),
                                        "fullExchangeName": meta.get(
                                            "fullExchangeName"
                                        ),
                                        "quoteType": meta.get("quoteType"),
                                        "source": "yf_batch_1m_intraday_standalone",
                                        "timestamp": datetime.now(
                                            timezone.utc
                                        ).isoformat(),
                                        "sparkline_7d": [],
                                        "sparkline_1m": [],
                                    }

                        except Exception:
                            # logging.warning(f"Error extracting RT data for {internal_sym}: {e_sym_rt}")
                            pass

            except Exception as e_rt_batch:
                logging.warning(f"Batch real-time 1m fetch failed: {e_rt_batch}")

            # Legacy Fast Info Loop REMOVED (Replaced by Batch 1m)
            pass
            pass

        # --- 4. Fetch FX Rates ---
        fx_rates_vs_usd = {"USD": 1.0}
        fx_prev_close_vs_usd = {"USD": 1.0}

        if "USD" not in required_currencies:
            required_currencies.add("USD")

        # Map currencies to YF pairs
        # For THB, we fetch both USDTHB=X and THB=X for maximum reliability
        fx_pairs = []
        for c_raw in required_currencies:
            c = c_raw.upper().replace("=X", "").strip()
            if not c or c == "USD":
                continue
            if c == "THB":
                fx_pairs.extend(["USDTHB=X", "THB=X"])
            else:
                fx_pairs.append(f"{c}=X")

        if fx_pairs:
            logging.info(f"Fetching FX for {len(fx_pairs)} pairs using history...")
            try:
                # Use history fetch for FX as it is more reliable than info/metadata
                fx_history_df = _run_isolated_fetch(
                    fx_pairs,
                    period="5d",  # Fetch last 5 days to ensure we get a valid close (even over weekends)
                    interval="1d",
                    task="history",
                )

                if not fx_history_df.empty:
                    for yf_symbol in fx_pairs:
                        try:
                            price = None
                            prev = None

                            # Use robust helper for extraction
                            sym_df_fx = _extract_ticker_from_df(
                                fx_history_df, yf_symbol
                            )

                            if not sym_df_fx.empty:
                                close_col = (
                                    "Close"
                                    if "Close" in sym_df_fx.columns
                                    else (
                                        sym_df_fx.columns[0]
                                        if len(sym_df_fx.columns) > 0
                                        else None
                                    )
                                )

                                if close_col:
                                    # Get valid rows
                                    valid_rows = sym_df_fx[close_col].dropna()
                                    if not valid_rows.empty:
                                        # Use last available close as current price
                                        price = float(valid_rows.iloc[-1])

                                        # Try to get previous close
                                        if len(valid_rows) >= 2:
                                            prev = float(valid_rows.iloc[-2])
                                        else:
                                            prev = price  # Fallback

                            base_curr_from_symbol = yf_symbol.replace("=X", "").upper()
                            # Handle 6-char pairs like USDTHB=X
                            if len(
                                base_curr_from_symbol
                            ) == 6 and base_curr_from_symbol.startswith("USD"):
                                base_curr_from_symbol = base_curr_from_symbol[3:]

                            if price and price > 0:
                                # If this currency already has a rate (e.g. from USDTHB=X),
                                # we only update if this one is somehow better or the previous was missing.
                                # Actually, prioritize USDTHB=X if we got it.
                                if (
                                    base_curr_from_symbol not in fx_rates_vs_usd
                                    or "USD" in yf_symbol
                                ):
                                    fx_rates_vs_usd[base_curr_from_symbol] = price
                                    if prev and prev > 0:
                                        fx_prev_close_vs_usd[base_curr_from_symbol] = (
                                            prev
                                        )
                            else:
                                if base_curr_from_symbol not in fx_rates_vs_usd:
                                    # yfinance FX history often has gaps during after-hours;
                                    # persistent FX cache supplies the fallback rate below.
                                    if not is_market_open():
                                        logging.info(
                                            f"FX Fetch: Empty history for {yf_symbol} (after-hours — expected, using cache fallback)"
                                        )
                                    else:
                                        logging.warning(
                                            f"FX Fetch: Invalid/Empty history for {yf_symbol}"
                                        )
                                        has_warnings = True

                        except Exception as e_fx_sym:
                            logging.warning(
                                f"Error extracting FX for {yf_symbol}: {e_fx_sym}"
                            )

                else:
                    if not is_market_open():
                        logging.info(
                            "FX Fetch: History returned empty DataFrame (after-hours — expected, using cache fallback)."
                        )
                    else:
                        logging.warning("FX Fetch: History returned empty DataFrame.")
                        has_warnings = True

            except Exception as e_fx:
                logging.error(f"FX fetch error: {e_fx}")

            # Fallback to persistent cache for any missing currencies
            # Try fresh first, then allow stale
            persistent_fx, persistent_prev = self._load_persistent_fx_cache(
                allow_stale=True
            )
            if persistent_fx:
                for curr in required_currencies:
                    if curr not in fx_rates_vs_usd and curr in persistent_fx:
                        logging.info(f"FX Fallback: Using persistent cache for {curr}")
                        fx_rates_vs_usd[curr] = persistent_fx[curr]
                        if curr in persistent_prev:
                            fx_prev_close_vs_usd[curr] = persistent_prev[curr]

            # Save what we have to persistent cache if it's substantial (at least one non-USD currency)
            has_non_usd = any(curr != "USD" for curr in fx_rates_vs_usd.keys())
            if has_non_usd:
                self._save_persistent_fx_cache(fx_rates_vs_usd, fx_prev_close_vs_usd)

        # --- 5. Backfill and Save Cache ---
        if not has_errors:
            try:
                # Populate results from stock_data_yf
                for internal_sym, data in stock_data_yf.items():
                    results[internal_sym] = data

                # Read existing cache file if present to preserve other keys and backfill missing symbols
                existing_cache_data = {}
                if os.path.exists(self.current_cache_file):
                    try:
                        with open(self.current_cache_file, "r") as f_prev:
                            existing_cache_data = json.load(f_prev)
                    except Exception as e_read_prev:
                        logging.warning(
                            f"Error reading existing quotes cache: {e_read_prev}"
                        )

                prev_quotes = existing_cache_data.get("quotes", {})
                if not isinstance(prev_quotes, dict):
                    prev_quotes = {}

                # Backfill symbols this fetch missed from the last known quote,
                # so a transient yfinance failure doesn't drop the position back
                # to its transaction price. Bounded by the quote's own age: past
                # the cutoff the price no longer describes a recent session, and
                # serving it as current would be a quieter error than the
                # fallback it replaces. Backfilled entries are marked so callers
                # can tell them apart from a live quote.
                now_utc = datetime.now(timezone.utc)
                max_backfill_age = timedelta(hours=QUOTE_BACKFILL_MAX_AGE_HOURS)
                for sym in internal_stock_symbols:
                    if sym in results:
                        continue
                    prev_entry = prev_quotes.get(sym)
                    if not isinstance(prev_entry, dict) or not prev_entry.get("price"):
                        continue
                    age = _quote_entry_age(prev_entry, now_utc)
                    if age is None or age > max_backfill_age:
                        continue
                    backfilled = dict(prev_entry)
                    backfilled["source"] = "persistent_cache_backfill"
                    backfilled["stale"] = True
                    results[sym] = backfilled
                    logging.info(
                        f"Backfilled missing quote for {sym} from persistent cache: "
                        f"price={prev_entry.get('price')} age={age}"
                    )

                # Bounded at the closed-market window; the read above applies
                # the window that actually applies when the entry is used.
                self._current_quotes_memory_cache.set(
                    cache_key,
                    (results, fx_rates_vs_usd, fx_prev_close_vs_usd, time.time()),
                    ttl=QUOTE_CACHE_TTL_CLOSED_SECONDS,
                )

                # Retain quotes for symbols outside this batch so a later fetch
                # can still backfill from them, but drop anything already too old
                # to be eligible — otherwise the file grows without bound and
                # carries prices no caller may use.
                merged_quotes = {}
                for sym, entry in prev_quotes.items():
                    if not isinstance(entry, dict):
                        continue
                    entry_age = _quote_entry_age(entry, now_utc)
                    if entry_age is not None and entry_age > max_backfill_age:
                        continue
                    merged_quotes[sym] = entry
                merged_quotes.update(results)

                existing_cache_data.update(
                    {
                        "cache_key": cache_key,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "quotes": merged_quotes,
                        "fx_rates": fx_rates_vs_usd,
                        "fx_prev_close": fx_prev_close_vs_usd,
                    }
                )

                with open(self.current_cache_file, "w") as f:
                    json.dump(existing_cache_data, f, indent=2)
            except Exception as e:
                logging.warning(f"Error saving current quotes cache: {e}")

        # Return (fresh results)
        return results, fx_rates_vs_usd, fx_prev_close_vs_usd, has_errors, has_warnings

    def get_fundamentals_batch(
        self,
        symbols: List[str],
        user_symbol_map: Dict[str, str] = None,
        user_excluded_symbols: Set[str] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Fetches fundamental data (Market Cap, PE, Dividend Yield) for a batch of symbols.
        Uses a separate cache strategy (individual files) with longer duration.
        """
        _ensure_yfinance()
        if not yf:
            return {}

        user_symbol_map = user_symbol_map or {}
        user_excluded_symbols = user_excluded_symbols or set()

        # Cache version to ensure data compatibility/freshness
        CACHE_VERSION = 2

        results = {}
        symbols_to_fetch = []
        now = datetime.now(timezone.utc)

        # Check cache
        for sym in symbols:
            yf_sym = (
                map_to_yf_symbol(sym, user_symbol_map, user_excluded_symbols) or sym
            )
            cache_file = os.path.join(self.fundamentals_cache_dir, f"{yf_sym}.json")

            loaded = False
            if os.path.exists(cache_file):
                try:
                    with open(cache_file, "r") as f:
                        data = json.load(f)
                        ts = datetime.fromisoformat(data["timestamp"])
                        # Check version (default 0 if missing)
                        ver = data.get("version", 0)

                        # If valid (age check AND version check)
                        if (
                            ver == CACHE_VERSION
                            and (now - ts).total_seconds()
                            < config.FUNDAMENTALS_CACHE_DURATION_HOURS * 3600
                        ):
                            # Use FULL data directly for result (extract what we need)
                            info = data["data"]
                            results[sym] = {
                                "marketCap": info.get("marketCap"),
                                "trailingPE": info.get("trailingPE"),
                                "forwardPE": info.get("forwardPE"),
                                "dividendYield": info.get("dividendYield"),
                                "dividendRate": info.get("dividendRate"),
                                "currency": info.get("currency"),
                            }
                            loaded = True
                except Exception:
                    pass

            if not loaded:
                symbols_to_fetch.append(sym)

        # Fetch remaining
        if symbols_to_fetch:
            # Construct YF symbols
            yf_map = {
                (map_to_yf_symbol(s, user_symbol_map, user_excluded_symbols) or s): s
                for s in symbols_to_fetch
            }  # yf -> internal
            try:
                now_ts = datetime.now(timezone.utc)
                # Use isolated batch fetch for fundamentals (Tickers replacement)
                info_batch = _run_isolated_fetch(list(yf_map.keys()), task="info")
                for yf_sym, info in info_batch.items():
                    if info:
                        internal_sym = yf_map.get(yf_sym, yf_sym)

                        if is_cash_symbol(internal_sym):
                            continue

                        try:
                            # info is already the dict from _run_isolated_fetch

                            # Derive dividend yield (a fraction) from trustworthy
                            # fields rather than Yahoo's unreliable raw value.
                            try:
                                div_yield = robust_dividend_yield(info)
                            except Exception as e_norm:
                                logging.warning(
                                    f"Error normalizing yield for {yf_sym}: {e_norm}"
                                )
                                div_yield = info.get("dividendYield")

                            # Update info with normalized yield
                            if div_yield is not None:
                                info["dividendYield"] = div_yield

                            # Save FULL info to cache (Unified Cache)
                            with open(
                                os.path.join(
                                    self.fundamentals_cache_dir, f"{yf_sym}.json"
                                ),
                                "w",
                            ) as f:
                                json.dump(
                                    {
                                        "timestamp": now_ts.isoformat(),
                                        "version": CACHE_VERSION,
                                        "data": info,
                                    },
                                    f,
                                )

                            results[internal_sym] = {
                                "marketCap": info.get("marketCap"),
                                "trailingPE": info.get("trailingPE"),
                                "forwardPE": info.get("forwardPE"),
                                "dividendYield": div_yield,
                                "dividendRate": info.get("dividendRate"),
                                "currency": info.get("currency"),
                            }
                        except Exception as e_sym:
                            logging.warning(
                                f"Error processing fundamentals for {yf_sym}: {e_sym}"
                            )
            except Exception as e_batch:
                logging.error(f"Error in fundamentals batch fetch loop: {e_batch}")

        return results

    @profile
    def get_index_quotes(
        self,
        index_symbols: List[str] = DEFAULT_INDEX_QUERY_SYMBOLS,
        cache_only: bool = False,
    ) -> Dict[str, Dict]:
        """
        Fetches current market quotes for specified index symbols using yfinance.
        Includes caching and rate limit handling.

        Args:
            index_symbols (List[str], optional): List of index symbols (e.g., '.DJI', 'IXIC').
                                                 Defaults to DEFAULT_INDEX_QUERY_SYMBOLS.
            cache_only (bool): When True, never hit the network — return the last
                               cached quotes (even if slightly stale) or {} if none
                               exist. Used by latency-sensitive callers like
                               /summary so a slow upstream fetch can't block them.

        Returns:
            Dict[str, Dict]: Dictionary mapping index symbols to their quote data
                             (price, change, changesPercentage, name, source, timestamp).
                             Returns cached data or empty dict on failure/rate limit.
        """
        logging.debug(
            f"Fetching current quotes for {len(index_symbols)} index symbols..."
        )

        # Ensure yfinance is available
        _ensure_yfinance()
        if not YFINANCE_AVAILABLE:
            return {}

        results = {}
        cached_data_used = False
        cache_valid = False
        cached_results = None

        # --- Caching Logic for Index Quotes ---
        # Index quotes (Dow/Nasdaq/S&P) are not user-specific and sit on the
        # /summary critical path. A live yfinance fetch here costs ~7-8s and
        # blocks the dashboard's first paint, so cache them briefly. The frontend
        # already polls summary on its own cadence for freshness.
        cache_key = f"INDEX_QUOTES_v3::{'_'.join(sorted(index_symbols))}"
        cache_duration_minutes = 2

        # Fast in-memory cache check
        in_memory_index = self._index_quotes_memory_cache.get(cache_key)
        if in_memory_index is not None:
            results = in_memory_index
            cached_data_used = True
            cache_valid = True
            cached_results = in_memory_index

        if not cache_valid and os.path.exists(self.current_cache_file):
            try:
                with open(self.current_cache_file, "r") as f:
                    cache_data = json.load(f)
                # Check if the specific key for index quotes exists
                index_cache_entry = cache_data.get(cache_key)
                if index_cache_entry and isinstance(index_cache_entry, dict):
                    cache_timestamp_str = index_cache_entry.get("timestamp")
                    # Keep the cached payload regardless of age so the cache_only
                    # path can serve last-known values without a network fetch.
                    cached_results = index_cache_entry.get("data")
                    if cache_timestamp_str and cached_results is not None:
                        cache_timestamp = datetime.fromisoformat(cache_timestamp_str)
                        if datetime.now(timezone.utc) - cache_timestamp < timedelta(
                            minutes=cache_duration_minutes
                        ):
                            cache_valid = True
                            self._index_quotes_memory_cache.set(
                                cache_key,
                                cached_results,
                                ttl=cache_duration_minutes * 60,
                            )
                            logging.debug(
                                f"Using valid cache for index quotes (Key: {cache_key[:30]}...)."
                            )
                    elif not cache_timestamp_str:
                        logging.warning("Index quotes cache entry missing timestamp.")
                else:
                    # logging.info("Index quotes cache key not found in file.")
                    pass
            except (json.JSONDecodeError, IOError, Exception) as e:
                logging.warning(f"Error reading index quotes cache: {e}. Will refetch.")

        if cache_valid and cached_results is not None:
            results = cached_results
            cached_data_used = True
        else:
            # logging.info("Fetching fresh index quotes...")
            # Fetching logic will run if cache was invalid/missing
            pass  # Let the fetching logic below execute

        # cache_only callers (e.g. /summary) must never block on the network:
        # serve last-known quotes if we have any, otherwise return empty and let
        # a dedicated, threadpooled endpoint populate the header asynchronously.
        if cache_only and not cached_data_used:
            return cached_results or {}

        # --- Fetching Logic (Only runs if cache was invalid/missing) ---
        if not cached_data_used:
            results = {}  # Ensure results is empty before fresh fetch
            if not index_symbols:
                logging.warning("No index symbols provided to get_index_quotes.")
                return results

            # --- MODIFICATION: Use YFINANCE_INDEX_TICKER_MAP ---
            yf_tickers_to_fetch = []
            internal_to_yf_index_map = {}  # To map results back
            for internal_idx_sym in index_symbols:
                yf_idx_sym = YFINANCE_INDEX_TICKER_MAP.get(
                    internal_idx_sym, internal_idx_sym
                )  # Fallback to itself if not in map
                yf_tickers_to_fetch.append(yf_idx_sym)
                internal_to_yf_index_map[yf_idx_sym] = (
                    internal_idx_sym  # Store mapping YF -> Internal
                )

            if not yf_tickers_to_fetch:
                logging.warning("No valid YF index tickers to fetch after mapping.")
                return results

            yf_tickers_str = " ".join(yf_tickers_to_fetch)
            logging.debug(
                f"Fetching fresh index quotes for YF tickers: {yf_tickers_str}"
            )
            # --- END MODIFICATION ---

            try:
                # Use isolated fetch for index info. Short timeout: this can run
                # on a latency-sensitive path, so fail fast rather than hang.
                # minimal: indices have no fund data, estimates or earnings,
                # and fetching them anyway cost 10-13 s per index, past the timeout.
                index_info_batch = _run_isolated_fetch(
                    yf_tickers_to_fetch, task="info", timeout=30, minimal=True
                )

                # Fetch 7 days of history for sparklines
                index_hist_df = _run_isolated_fetch(
                    yf_tickers_to_fetch,
                    period="7d",
                    interval="1d",
                    task="history",
                    timeout=30,
                )

                # Loop over ALL requested tickers, not just those that returned info
                for yf_symbol in yf_tickers_to_fetch:
                    ticker_info = index_info_batch.get(yf_symbol, {})

                    # Initialize variables
                    price = None
                    change = None
                    change_pct = None
                    name = None

                    # 1. Try to get data from 'info' first
                    if ticker_info:
                        price = (
                            ticker_info.get("regularMarketPrice")
                            or ticker_info.get("currentPrice")
                            or ticker_info.get("previousClose")
                        )
                        change = ticker_info.get("regularMarketChange")
                        change_pct = ticker_info.get("regularMarketChangePercent")
                        name = (
                            INDEX_DISPLAY_NAMES.get(yf_symbol)
                            or ticker_info.get("shortName")
                            or ticker_info.get("longName")
                        )

                    # 2. Fallback to History if price is missing
                    if price is None and not index_hist_df.empty:
                        try:
                            # Use robust helper for extraction
                            sym_df = _extract_ticker_from_df(index_hist_df, yf_symbol)

                            if not sym_df.empty:
                                close_col = (
                                    "Close"
                                    if "Close" in sym_df.columns
                                    else sym_df.columns[0]
                                )
                                hist_series = sym_df[close_col].dropna()

                                if not hist_series.empty:
                                    # Get latest price
                                    price = float(hist_series.iloc[-1])

                                    # Calculate change if we have at least 2 days
                                    if len(hist_series) >= 2:
                                        prev_close = float(hist_series.iloc[-2])
                                        change = price - prev_close
                                        change_pct = (change / prev_close) * 100
                                    else:
                                        change = 0.0
                                        change_pct = 0.0

                                    logging.debug(
                                        f"Using history fallback for {yf_symbol}: Price={price}, Change={change}"
                                    )
                        except Exception as e_fallback:
                            logging.warning(
                                f"Error using history fallback for {yf_symbol}: {e_fallback}"
                            )

                    # 3. Finalize Name
                    if not name:
                        name = INDEX_DISPLAY_NAMES.get(yf_symbol, yf_symbol)

                    # 4. Construct Result
                    internal_result_key = internal_to_yf_index_map.get(
                        yf_symbol, yf_symbol
                    )

                    if price is not None:
                        results[internal_result_key] = {
                            "price": price,
                            "change": change if change is not None else 0.0,
                            "changesPercentage": (
                                change_pct if change_pct is not None else 0.0
                            ),
                            "name": name,
                            "source": "yf_info"
                            if ticker_info.get("regularMarketPrice")
                            else "yf_history_fallback",
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                        }

                        # Extract sparkline from history (same logic as before)
                        if not index_hist_df.empty:
                            try:
                                # Reuse the extraction logic or re-extract
                                # Simplified re-extraction for safety/clarity within this block scope
                                spk_df = pd.DataFrame()
                                has_multilevel = (
                                    getattr(index_hist_df.columns, "nlevels", 1) > 1
                                )
                                if len(yf_tickers_to_fetch) > 1:
                                    if (
                                        has_multilevel
                                        and yf_symbol
                                        in index_hist_df.columns.get_level_values(0)
                                    ):
                                        spk_df = index_hist_df[yf_symbol]
                                    elif not has_multilevel:
                                        cols_for_sym = [
                                            c
                                            for c in index_hist_df.columns
                                            if isinstance(c, (tuple, list))
                                            and c[0].upper() == yf_symbol.upper()
                                        ]
                                        if cols_for_sym:
                                            spk_df = index_hist_df[cols_for_sym]
                                            spk_df.columns = [
                                                c[1] for c in spk_df.columns
                                            ]
                                else:
                                    spk_df = index_hist_df

                                if not spk_df.empty:
                                    c_col = (
                                        "Close"
                                        if "Close" in spk_df.columns
                                        else spk_df.columns[0]
                                    )
                                    sparkline = spk_df[c_col].dropna().tolist()
                                    results[internal_result_key]["sparkline"] = (
                                        sparkline
                                    )
                            except Exception as e_hist:
                                logging.warning(
                                    f"Error extracting sparkline for {yf_symbol}: {e_hist}"
                                )

            except Exception as e_indices:
                logging.error(f"Error fetching index quotes batch: {e_indices}")
                return cached_results or {}

            # --- Save to Cache ---
            if results:  # Only save if we got some results
                self._index_quotes_memory_cache.set(
                    cache_key, results, ttl=cache_duration_minutes * 60
                )
                try:
                    # Load existing cache data (if any) to update it
                    full_cache_data = {}
                    if os.path.exists(self.current_cache_file):
                        with open(self.current_cache_file, "r") as f_read:
                            full_cache_data = json.load(f_read)

                    # Add/Update the index quote entry
                    full_cache_data[cache_key] = {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "data": results,
                    }
                    with open(self.current_cache_file, "w") as f_write:
                        json.dump(full_cache_data, f_write, indent=2)
                    logging.info(
                        f"Saved/Updated index quotes in cache: {self.current_cache_file}"
                    )
                except Exception as e_cache_write:
                    logging.warning(
                        f"Failed to write index quotes to cache: {e_cache_write}"
                    )

        return results

    def _get_invalid_symbols_cache_path(self) -> str:
        """Returns the full path to the invalid symbols cache file."""
        return os.path.join(
            self._get_historical_cache_dir(), INVALID_SYMBOLS_CACHE_FILE
        )

    def _load_invalid_symbols_cache(self) -> Dict[str, float]:
        """Loads the map of invalid symbols and their discovery timestamp."""
        path = self._get_invalid_symbols_cache_path()
        if not os.path.exists(path):
            return {}
        try:
            with open(path, "r") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            logging.warning(f"Error loading invalid symbols cache: {e}")
            return {}

    def _save_invalid_symbols_cache(self, invalid_map: Dict[str, float]):
        """Saves the map of invalid symbols."""
        path = self._get_invalid_symbols_cache_path()
        try:
            with open(path, "w") as f:
                json.dump(invalid_map, f)
        except OSError as e:
            logging.warning(f"Error saving invalid symbols cache: {e}")

    @profile
    def _fetch_yf_historical_data(
        self,
        symbols_yf: List[str],
        start_date: date,
        end_date: date,
        interval: str = "1d",
        use_cache: bool = True,
    ) -> Dict[str, pd.DataFrame]:
        """
        Internal helper to fetch historical 'Close' data (adjusted) using yfinance.download.
        (Replaces fetch_yf_historical)
        """
        # Normalize interval for yfinance
        if interval == "D":
            interval = "1d"

        def fetch_tiingo(symbols):
            if interval != "1d":
                return {}
            from tiingo_daily import daily_fallback

            return daily_fallback.fetch(
                symbols, pd.Timestamp(start_date).date(), pd.Timestamp(end_date).date()
            )

        # NORMALIZATION HELPER
        def normalize_df(df_raw, sym):
            if df_raw is None or df_raw.empty:
                return df_raw
            df_clean = df_raw.copy()

            # Always prefer raw 'Close' (the actual historical price). The
            # worker fetches with auto_adjust=False so 'Close' is unadjusted,
            # which is what portfolio valuation needs. 'Adj Close' folds in
            # future dividends and creates phantom day-1 losses on every buy
            # of a dividend-paying asset. Use 'Adj Close' only as a fallback
            # when 'Close' is missing or all-NaN.
            is_intraday_local = any(x in interval for x in ["m", "h", "min"])
            _ = is_intraday_local  # kept for diagnostic logging below
            primary = "Close"
            secondary = "Adj Close"

            if primary in df_clean.columns and df_clean[primary].notna().any():
                df_clean["price"] = df_clean[primary]
            elif secondary in df_clean.columns and df_clean[secondary].notna().any():
                df_clean["price"] = df_clean[secondary]
            elif primary in df_clean.columns:  # fallback if all NaN but column exists
                df_clean["price"] = df_clean[primary]
            elif secondary in df_clean.columns:
                df_clean["price"] = df_clean[secondary]

            # --- SMART ANCHOR: Keep 'Open' for intraday initialization ---
            if "Open" in df_clean.columns:
                df_clean["open_price"] = df_clean["Open"]
            # --- END SMART ANCHOR ---

            num_nans = (
                df_clean["price"].isna().sum() if "price" in df_clean.columns else "N/A"
            )
            logging.info(
                f"Hist Fetch Helper: Normalized symbol {sym} (Intraday={is_intraday_local}) with {len(df_clean)} rows. NaNs: {num_nans}. Source: {primary if 'price' in df_clean.columns and df_clean['price'].equals(df_clean.get(primary)) else secondary}"
            )
            return df_clean

        _ensure_yfinance()
        if not YFINANCE_AVAILABLE:
            logging.info("Yahoo unavailable; trying the configured daily-price fallback.")
            return fetch_tiingo(symbols_yf)
        historical_data: Dict[str, pd.DataFrame] = {}
        if not symbols_yf:
            logging.warning("Hist Fetch Helper: No symbols provided.")
            return historical_data

        logging.info(
            f"Hist Fetch Helper: Fetching historical data (auto-adjusted) for {len(symbols_yf)} symbols ({start_date} to {end_date})..."
        )

        # Ensure start_date and end_date are date objects for downstream comparisons
        if isinstance(start_date, pd.Timestamp):
            start_date = start_date.date()
        if isinstance(end_date, pd.Timestamp):
            end_date = end_date.date()

        # --- OPTIMIZATION: Filter out known invalid symbols ---
        invalid_cache = self._load_invalid_symbols_cache()
        now_ts = time.time()
        symbols_to_fetch = []
        filtered_count = 0
        cache_needs_update = False

        for s in symbols_yf:
            if s in invalid_cache:
                timestamp = invalid_cache[s]
                if now_ts - timestamp < INVALID_SYMBOLS_DURATION:
                    logging.debug(
                        f"Hist Fetch Helper: Skipping cached invalid symbol: {s}"
                    )
                    filtered_count += 1
                    # This cache describes Yahoo failures, not Tiingo coverage.
                    historical_data.update(fetch_tiingo([s]))
                    continue  # Skip Yahoo for this symbol
                else:
                    # Expired, retry fetching
                    del invalid_cache[s]
                    cache_needs_update = True
            symbols_to_fetch.append(s)

        if cache_needs_update:
            self._save_invalid_symbols_cache(invalid_cache)

        if filtered_count > 0:
            logging.info(
                f"Hist Fetch Helper: Skipped {filtered_count} known invalid/delisted symbols (cache active)."
            )

        symbols_yf = symbols_to_fetch  # Update the list to process
        # --- END OPTIMIZATION ---

        # Ensure inputs are normalized to date objects first
        if isinstance(start_date, str):
            start_date = pd.to_datetime(start_date).date()
        elif isinstance(start_date, pd.Timestamp):
            start_date = start_date.date()

        if isinstance(end_date, str):
            end_date = pd.to_datetime(end_date).date()
        elif isinstance(end_date, pd.Timestamp):
            end_date = end_date.date()

        yf_end_date = max(start_date, end_date) + timedelta(days=1)
        yf_start_date = min(start_date, end_date)

        # --- FIX: Prevent fetching future dates which causes YFPricesMissingError ---
        # Historical data implies "past" data. Real-time is handled elsewhere.
        # But for intraday (1m, 5m), we NEED to fetch 'today' to see the chart update.
        today = get_est_today()
        is_intraday = interval in ["1m", "2m", "5m", "15m", "30m", "60m", "90m", "1h"]
        # Intraday bars cover the whole trading day, pre-market (04:00) to the
        # end of after hours (20:00), so the 1D/5D charts follow the same
        # extended-hours prices as the live quotes. The intraday archive keeps
        # them under their own key: bars written before this change hold the
        # regular session only and would otherwise pass for a complete day.
        prepost = is_intraday
        db_interval = f"{interval}{INTRADAY_EXTENDED_SUFFIX}" if is_intraday else interval

        def filter_date_range(frame):
            index = frame.index
            if is_intraday:
                try:
                    if index.tz is None:
                        index = index.tz_localize("UTC")
                    index = index.tz_convert("America/New_York")
                except Exception as exc:
                    logging.debug("Hist Fetch Helper: Timezone conversion skipped: %s", exc)
            mask = (index.date >= start_date) & (index.date <= end_date)
            return frame.loc[mask]

        # --- CACHE READ (Overnight/Weekend) ---
        # While no session is trading, load from local DB to avoid API latency.
        # Pre-market and after hours fetch live, as the regular session does.
        if use_cache and is_intraday and not is_extended_session_open():
            logging.info(
                f"Hist Fetch Helper: Market closed. Checking Intraday DB Cache for {len(symbols_yf)} symbols..."
            )
            symbols_to_fetch_remote = []

            # Use timestamps for DB query
            # yf_start_date is date, need datetime. Combine with min/max time.
            ts_start = datetime.combine(yf_start_date, datetime.min.time())
            ts_end = datetime.combine(
                yf_end_date, datetime.min.time()
            )  # yf_end_date is usually exclusive/next day, effectively covers full range

            for s in symbols_yf:
                cached_df = self.db.get_intraday(s, ts_start, ts_end, db_interval)

                is_cache_valid = False
                if not cached_df.empty:
                    # VALIDATION: Check if cache covers the latest trading session
                    last_trading = get_chart_session_date()

                    # Convert max timestamp to EST date/time for comparison
                    max_ts_utc = cached_df.index.max()
                    if max_ts_utc.tzinfo:
                        max_ts_est = max_ts_utc.tz_convert("America/New_York")
                    else:
                        max_ts_est = max_ts_utc.replace(tzinfo=timezone.utc).astimezone(
                            timezone(timedelta(hours=-5))
                        )

                    # 1. Date check
                    if max_ts_est.date() > last_trading:
                        # Future data or error in clock, refetch
                        is_cache_valid = False
                    elif max_ts_est.date() < last_trading:
                        # Stale (old day), refetch
                        is_cache_valid = False
                    else:
                        # Same day as last_trading. Now check for SESSION COMPLETENESS.
                        if last_trading < today:
                            # It's a past trading day (e.g. yesterday).
                            # Session must extend near its end to be "complete":
                            # past 19:45 when the symbol traded after hours, else
                            # past 15:45 (a thinly traded symbol may print no
                            # after-hours bar at all). A cache that stops in the
                            # middle of after hours was saved mid-session.
                            last_hm = (max_ts_est.hour, max_ts_est.minute)
                            if last_hm >= (19, 45) or (15, 45) <= last_hm <= (16, 15):
                                is_cache_valid = True
                            else:
                                logging.info(
                                    f"Hist Fetch Helper: Cache for {s} is Jan 20 but incomplete (ends {max_ts_est.time()}). Refetching."
                                )
                        else:
                            # It's today's trading day. Refetch if cache is older than 15 mins.
                            # We check the actual retrieval time (sync_metadata) or just the max point
                            # Usually, we want real-time-ish data for today.
                            time_diff = datetime.now(timezone.utc) - max_ts_utc
                            if time_diff.total_seconds() < 900:  # 15 mins
                                is_cache_valid = True
                            else:
                                logging.info(
                                    f"Hist Fetch Helper: Cache for {s} is today but {time_diff.total_seconds() / 60:.1f}m old. Refetching."
                                )

                    if is_cache_valid and not _intraday_archive_covers(
                        cached_df, yf_start_date
                    ):
                        is_cache_valid = False

                    if is_cache_valid:
                        historical_data[s] = normalize_df(cached_df, s)

                if not is_cache_valid:
                    symbols_to_fetch_remote.append(s)

            if len(historical_data) > 0:
                logging.info(
                    f"Hist Fetch Helper: Loaded {len(historical_data)} symbols from Intraday DB Cache."
                )

            if not symbols_to_fetch_remote:
                logging.info(
                    "Hist Fetch Helper: All symbols found in cache. Skipping remote fetch."
                )
                return historical_data

            # Update list to only fetch missing
            symbols_yf = symbols_to_fetch_remote

        if not is_intraday and yf_start_date > today:
            logging.info(
                f"Hist Fetch Helper: Requested start date {yf_start_date} is in the future. Skipping fetch."
            )
            return {}

        # --- FIX: Prevent fetching future dates (Intraday) ---
        # If we ask for intraday data starting AFTER the latest trading session, it's definitely future or pre-market gap.
        if is_intraday:
            latest_trading = get_chart_session_date()
            if yf_start_date > latest_trading:
                logging.info(
                    f"Hist Fetch Helper: Requested start date {yf_start_date} is after latest trading date {latest_trading}. Market not open yet. Skipping."
                )
                return {}

        # --- SAFETY CLIP: YFinance 1h data limit is 730 days ---
        if interval == "1h":
            limit_start = today - timedelta(days=729)
            if yf_start_date < limit_start:
                logging.warning(
                    f"Hist Fetch Helper: Clipping 1h start date from {yf_start_date} to {limit_start} (YF limit)."
                )
                yf_start_date = limit_start
                if yf_start_date >= yf_end_date:
                    return {}
        elif interval == "1m":  # 1-minute data limit is 30 days
            limit_start = today - timedelta(days=29)  # Safe buffer
            if yf_start_date < limit_start:
                logging.warning(
                    f"Hist Fetch Helper: Clipping 1m start date from {yf_start_date} to {limit_start} (YF limit)."
                )
                yf_start_date = limit_start
                if yf_start_date >= yf_end_date:
                    return {}

        # --- END FIX ---

        # --- FIX: Stop clamping end_date to today for daily data ---
        # We want to allow yfinance to return today's partially closed bar
        # so that TWR and YTD metrics can update during the day.
        # We only clamp if we are truly in the future (e.g. asking for next month).
        if not is_intraday and yf_end_date > today + timedelta(days=1):
            yf_end_date = today + timedelta(days=1)
        # --- END FIX ---

        # --- FIX: Check for business days to avoid YFPricesMissingError on weekends ---
        # This check happens AFTER clamping to today, to ensure we don't try to fetch
        # ranges that become Saturday-Sunday after clamping.
        try:
            # Use the holiday-aware calendar for counting business days
            # --- FIX: Ensure end_date for schedule is at least start_date ---
            schedule_end = yf_end_date - timedelta(days=1)
            if schedule_end < yf_start_date:
                # If the range is empty (e.g. today is Sunday, end_date=Sunday, start_date=Sunday)
                # then we technically have 0 business days in the requested (exclusive) range.
                bus_days = 0
            else:
                schedule = nyse_schedule(yf_start_date, schedule_end)
                bus_days = len(schedule)

            if bus_days == 0:
                # FIX: If 0 business days (e.g. holiday/weekend) but we want intraday data,
                # shift START date back to include the last trading session.
                if "m" in interval or "h" in interval:
                    # For intraday, we want to see the last session's chart
                    last_trading = get_chart_session_date()
                    if yf_start_date > last_trading:
                        logging.info(
                            f"Hist Fetch Helper: 0 bus days for {yf_start_date}-{yf_end_date}. Shifting start to {last_trading} to capture last session."
                        )
                        yf_start_date = last_trading
                    else:
                        # Already at/before last trading but still 0 bus days?
                        # Maybe it's a long holiday. Back up more.
                        yf_start_date = yf_start_date - timedelta(days=3)
                else:
                    logging.info(
                        f"Hist Fetch Helper: Skipping fetch for {yf_start_date} to {yf_end_date} (0 business days)."
                    )
                    return {}

        except Exception as e_bus:
            logging.warning(
                f"Hist Fetch Helper: Error in business day check: {e_bus}. Find logic fallthrough."
            )
        # --- END FIX ---
        # --- END FIX ---
        # Reduce batch size for intraday data to prevent OOM/Crash
        if "m" in interval or "h" in interval:
            fetch_batch_size = 5
        else:
            fetch_batch_size = 25  # Reduced from 50 to avoid being flagged as robot

        # --- ADDED: Retry logic parameters for increased network robustness ---
        # --- ADDED: Retry logic parameters for increased network robustness ---
        retries = 4  # Increased to 4 to handle potential DNS flakiness
        # --- END ADDED ---

        all_missing_symbols = []

        for i in range(0, len(symbols_yf), fetch_batch_size):
            # Randomized throttling between history batches. Small delay when
            # Yahoo is calm; full 3-10s delay only if we were recently rate
            # limited (see _adaptive_throttle_seconds).
            if i > 0:
                wait = _adaptive_throttle_seconds(0.5, 1.5, 3.0, 10.0)
                logging.info(
                    f"Historical Throttling: Waiting {wait:.1f}s before next chunk..."
                )
                time.sleep(wait)

            batch_symbols = symbols_yf[i : i + fetch_batch_size]
            data = pd.DataFrame()  # Initialize empty DataFrame for the batch

            # --- Attempt Batch Fetch ---
            for attempt in range(retries):
                try:
                    t0 = time.time()
                    # --- CHUNKING LOGIC FOR 1m INTERVAL ---
                    # Yahoo Finance limits 1m data to 7 days per request.
                    if interval == "1m" and (yf_end_date - yf_start_date).days > 7:
                        chunk_dfs = []
                        curr_chunk_start = yf_start_date
                        while curr_chunk_start < yf_end_date:
                            curr_chunk_end = min(
                                curr_chunk_start + timedelta(days=7), yf_end_date
                            )
                            if curr_chunk_start >= curr_chunk_end:
                                break

                            try:
                                chunk_df = _run_isolated_fetch(
                                    tickers=batch_symbols,
                                    start=curr_chunk_start,
                                    end=curr_chunk_end,
                                    interval=interval,
                                    task="history",  # Added task
                                    prepost=prepost,
                                )
                                if not chunk_df.empty:
                                    chunk_dfs.append(chunk_df)
                            except Exception as e_chunk:
                                logging.warning(
                                    f"  Hist Fetch Helper WARN (Chunk {curr_chunk_start}): {e_chunk}"
                                )

                            curr_chunk_start = curr_chunk_end

                        if chunk_dfs:
                            data = pd.concat(chunk_dfs).sort_index()
                        else:
                            data = pd.DataFrame()
                    else:
                        # Standard fetch for other intervals or short 1m ranges
                        data = _run_isolated_fetch(
                            tickers=batch_symbols,
                            start=yf_start_date,
                            end=yf_end_date,
                            interval=interval,
                            task="history",  # Added task
                            prepost=prepost,
                        )

                    logging.info(
                        f"  Hist Fetch Helper: Batch result for {batch_symbols[:3]}...: Shape={data.shape}, Columns={list(data.columns[:5])}, Types={type(data.columns)}"
                    )
                    if not data.empty:
                        logging.info(
                            f"  Hist Fetch Helper: Index Range: {data.index[0]} to {data.index[-1]}"
                        )

                    elapsed = time.time() - t0
                    logging.debug(
                        f"  Batch fetch took {elapsed:.2f}s for {len(batch_symbols)} symbols (Attempt {attempt + 1})."
                    )
                    # yfinance prints its own errors for failed tickers. If the whole batch fails,
                    # it might return an empty DataFrame.
                    if data.empty and len(batch_symbols) > 0:
                        # yfinance returns empty for non-trading days without raising.
                        # If we have 0 bus days (double check here), don't retry.
                        try:
                            # Check if at least one day in the range was a trading day
                            # yf_end_date is exclusive, so we check up to yf_end_date - 1d
                            sch_check = nyse_schedule(
                                yf_start_date, yf_end_date - timedelta(days=1)
                            )
                            is_trading_range = not sch_check.empty
                        except Exception:
                            is_trading_range = (
                                True  # Assume it might be trading if calendar fails
                            )

                        if not is_trading_range:
                            logging.info(
                                f"  Hist Fetch Helper: No trading days in range {yf_start_date} to {yf_end_date}. Avoiding retries."
                            )
                            break  # Exit retry loop, return empty

                        # --- IMPROVED: Check if all symbols in batch are reliable and market is closed ---
                        is_all_reliable = all(
                            s in RELIABLE_SYMBOLS for s in batch_symbols
                        )
                        market_closed = not is_market_open()

                        if is_all_reliable and market_closed:
                            # If we are closed and it's a reliable symbol, an empty result is likely
                            # just yfinance not having the 'today' data yet. No need for alarm or heavy retries.
                            logging.info(
                                f"  Hist Fetch Helper: Reliable batch {batch_symbols[:3]} returned empty during after-hours. Skipping further retries."
                            )
                            break

                        logging.warning(
                            f"  Hist Fetch Helper WARN (Attempt {attempt + 1}/{retries}) for symbols {batch_symbols[:3]}...: yf.download returned empty DataFrame. Retrying (Potential transient error)..."
                        )
                        time.sleep(1)
                        continue  # FORCE RETRY

                    # If we get here, the download was successful for at least some symbols.
                    logging.info(
                        f"  Hist Fetch Helper: Successfully fetched batch starting with {batch_symbols[0]} on attempt {attempt + 1}."
                    )
                    break  # Exit retry loop on success
                except Exception as e_batch:
                    # Skip noise for 429 errors which are handled by global cooldown
                    if "429" in str(e_batch):
                        logging.error(
                            "  Hist Fetch Helper: Rate limited (429). Stopping batch retries."
                        )
                        break

                    logging.warning(
                        f"  Hist Fetch Helper WARN (Attempt {attempt + 1}/{retries}) during yf.download for batch starting with {batch_symbols[0]}: {e_batch}"
                    )
                    if attempt < retries - 1:
                        time.sleep(2)  # Wait 2 seconds before retrying
                    else:
                        logging.error(
                            f"  Hist Fetch Helper ERROR: All {retries} attempts failed for batch starting with {batch_symbols[0]}."
                        )
                        # data will remain an empty DataFrame if all retries fail

            # --- Process Batch Results & Identify Missing ---
            missing_symbols_in_batch = []

            market_closed = not is_market_open()

            # Check if we broke out due to valid empty result
            is_valid_empty_batch = False
            if data.empty and len(batch_symbols) > 0:
                is_all_reliable = all(s in RELIABLE_SYMBOLS for s in batch_symbols)
                if is_all_reliable and market_closed:
                    is_valid_empty_batch = True
                    logging.info(
                        f"  Hist Fetch Helper: Batch {batch_symbols[:3]} identified as validly empty (Closed Market + Reliable). Skipping recovery."
                    )

            if data.empty:
                if not is_valid_empty_batch:
                    # If batch failed completely and isn't a known 'valid empty' case,
                    # queue for individual recovery to isolate potential ticker issues.
                    logging.info(
                        f"  Hist Fetch Helper: Batch returned empty (potential error). Queueing for recovery: {', '.join(batch_symbols[:5])}..."
                    )
                    missing_symbols_in_batch = batch_symbols
                else:
                    # Valid empty: we don't treat them as 'missing' for recovery
                    missing_symbols_in_batch = []
            else:
                for symbol in batch_symbols:
                    try:
                        df_symbol = None
                        found_in_batch = False

                        # Symbols to try (original and stripped caret)
                        symbols_to_try = [symbol]
                        if symbol.startswith("^"):
                            symbols_to_try.append(symbol[1:])

                        # Use robust helper for extraction
                        df_symbol = _extract_ticker_from_df(data, symbol)
                        if not df_symbol.empty:
                            found_in_batch = True
                        elif symbol.startswith("^"):
                            # Try without caret
                            stripped_sym = symbol[1:]
                            df_symbol = _extract_ticker_from_df(data, stripped_sym)
                            if not df_symbol.empty:
                                found_in_batch = True
                        if not found_in_batch:
                            # Flat Index matching fallback
                            for s_to_try in symbols_to_try:
                                matching_cols = []
                                for c in data.columns:
                                    if isinstance(c, (list, tuple)):
                                        if len(c) > 1 and c[1] == s_to_try:
                                            matching_cols.append(c)
                                        elif c[0] == s_to_try:
                                            matching_cols.append(c)
                                    elif isinstance(c, str):
                                        # Match stringified tuple or simple name
                                        if s_to_try in c:
                                            matching_cols.append(c)

                                if matching_cols:
                                    df_symbol = data[matching_cols]
                                    # Rename columns
                                    new_cols = []
                                    for c in df_symbol.columns:
                                        if isinstance(c, (list, tuple)):
                                            new_cols.append(
                                                c[1] if c[1] != s_to_try else c[0]
                                            )
                                        elif (
                                            isinstance(c, str) and "(" in c and "," in c
                                        ):
                                            parts = (
                                                c.replace("(", "")
                                                .replace(")", "")
                                                .replace("'", "")
                                                .replace('"', "")
                                                .split(",")
                                            )
                                            p0, p1 = parts[0].strip(), parts[1].strip()
                                            new_cols.append(
                                                p0 if p1 == s_to_try else p1
                                            )
                                        else:
                                            new_cols.append(c)
                                    df_symbol.columns = new_cols
                                    found_in_batch = True
                                    break

                        if not found_in_batch or df_symbol is None or df_symbol.empty:
                            logging.warning(
                                f"  Hist Fetch Helper: {symbol} NOT found or empty in batch result."
                            )
                            missing_symbols_in_batch.append(symbol)
                            continue

                        # --- NORMALIZATION & CLEANING ---
                        # 1. Ensure 'price' column exists
                        df_norm = normalize_df(df_symbol, symbol)
                        if df_norm is None or "price" not in df_norm.columns:
                            logging.warning(
                                f"  Hist Fetch Helper: Could not normalize {symbol}. Columns: {list(df_norm.columns if df_norm is not None else [])}"
                            )
                            missing_symbols_in_batch.append(symbol)
                            continue

                        # Daily indexes label exchange sessions; converting midnight
                        # to NY moves Asian/UTC daily bars to the previous date.
                        # Intraday bars still use the portfolio's NY day boundary.
                        df_filtered = filter_date_range(df_norm).copy()

                        # 3. Final cleanup (numeric, NaNs, zero-prices)
                        if not df_filtered.empty and "price" in df_filtered.columns:
                            df_filtered["price"] = pd.to_numeric(
                                df_filtered["price"], errors="coerce"
                            )
                            df_filtered = df_filtered.dropna(subset=["price"])
                            df_filtered = df_filtered[df_filtered["price"] > 1e-6]

                        if not df_filtered.empty:
                            historical_data[symbol] = df_filtered.sort_index()
                            logging.info(
                                f"  Hist Fetch Helper: Successfully extracted & cleaned {symbol} ({len(df_filtered)} rows)."
                            )
                        else:
                            # After-hours empties for reliable symbols are expected
                            # (yfinance often returns sparse intraday between sessions).
                            if symbol in RELIABLE_SYMBOLS and market_closed:
                                logging.info(
                                    f"  Hist Fetch Helper: {symbol} empty after date filter/cleanup (after-hours, reliable — expected)."
                                )
                            else:
                                logging.warning(
                                    f"  Hist Fetch Helper: {symbol} empty after date filter/cleanup."
                                )
                            missing_symbols_in_batch.append(symbol)

                    except Exception as e_sym:
                        logging.error(
                            f"  Hist Fetch Helper ERROR: Failed to process {symbol}: {e_sym}"
                        )
                        missing_symbols_in_batch.append(symbol)

            # --- Collect Missing Symbols for Final Cleanup ---
            if missing_symbols_in_batch:
                all_missing_symbols.extend(missing_symbols_in_batch)

        # --- Final Cleanup: Isolated Batch Fetch for all Missing Symbols ---
        if all_missing_symbols:
            # Deduplicate
            all_missing_symbols = list(set(all_missing_symbols))
            logging.info(
                f"  Hist Fetch Helper: Attempting final isolated recovery for {len(all_missing_symbols)} missing symbols..."
            )

            # Use smaller chunks for recovery to maximize success
            recovery_batch_size = 5
            for i in range(0, len(all_missing_symbols), recovery_batch_size):
                rec_batch = all_missing_symbols[i : i + recovery_batch_size]
                try:
                    data_rec = _run_isolated_fetch(
                        tickers=rec_batch,
                        start=yf_start_date,
                        end=yf_end_date,
                        interval=interval,
                        task="history",
                        prepost=prepost,
                    )

                    if not data_rec.empty:
                        for symbol in rec_batch:
                            df_rec = None
                            found_rec = False
                            if isinstance(data_rec.columns, pd.MultiIndex):
                                if symbol in data_rec.columns.get_level_values(1):
                                    df_rec = data_rec.xs(
                                        symbol, axis=1, level=1, drop_level=True
                                    )
                                    found_rec = True
                                elif symbol in data_rec.columns.get_level_values(0):
                                    df_rec = data_rec[symbol]
                                    found_rec = True
                            else:
                                matching_cols = [
                                    c
                                    for c in data_rec.columns
                                    if (isinstance(c, (list, tuple)) and c[0] == symbol)
                                    or (
                                        isinstance(c, str) and c.startswith(f"{symbol}")
                                    )
                                ]
                                if matching_cols:
                                    df_rec = data_rec[matching_cols]
                                    if isinstance(matching_cols[0], (list, tuple)):
                                        df_rec.columns = [c[1] for c in df_rec.columns]
                                    found_rec = True
                                elif symbol in data_rec.columns:
                                    df_rec = data_rec[[symbol]].rename(
                                        columns={symbol: "Close"}
                                    )
                                    found_rec = True
                                elif len(rec_batch) == 1:
                                    df_rec = data_rec
                                    found_rec = True

                            if found_rec and df_rec is not None and not df_rec.empty:
                                if (
                                    "Close" not in df_rec.columns
                                    and len(df_rec.columns) == 1
                                ):
                                    df_rec.columns = ["Close"]

                                if "Close" in df_rec.columns:
                                    df_filt = filter_date_range(df_rec)
                                    if not df_filt.empty:
                                        df_cln = df_filt[["Close"]].copy()
                                        df_cln = df_cln.rename(columns={"Close": "price"})
                                        df_cln["price"] = pd.to_numeric(
                                            df_cln["price"], errors="coerce"
                                        )
                                        df_cln = df_cln.dropna(subset=["price"])
                                        df_cln = df_cln[df_cln["price"] > 1e-6]
                                        if not df_cln.empty:
                                            historical_data[symbol] = (
                                                df_cln.sort_index()
                                            )

                except Exception as e_rec:
                    logging.warning(
                        f"  Hist Fetch Helper recovery failed for {rec_batch[0]}...: {e_rec}"
                    )

            # Yahoo's normal fetch and isolated recovery have both run. Use
            # Tiingo only for missing daily series; never replace Yahoo successes.
            tiingo_missing = [s for s in all_missing_symbols if s not in historical_data]
            historical_data.update(fetch_tiingo(tiingo_missing))

            # --- IDENTIFY STILL MISSING SYMBOLS & MARK INVALID ---
            final_missing = [s for s in all_missing_symbols if s not in historical_data]
            if final_missing:
                all_reliable_missing = all(
                    s in RELIABLE_SYMBOLS or s.startswith("^") for s in final_missing
                )
                market_closed_now = not is_market_open()

                # Quiet expected after-hours empties for reliable symbols; otherwise warn.
                if all_reliable_missing and market_closed_now:
                    logging.info(
                        f"  Hist Fetch Helper: {len(final_missing)} reliable symbols returned no data (after-hours, expected): {final_missing[:10]}..."
                    )
                else:
                    logging.warning(
                        f"  Hist Fetch Helper: {len(final_missing)} symbols failed recovery: {final_missing[:10]}..."
                    )

                # --- SAFETY: High failure rate protection ---
                # If a large percentage of symbols fail at once, it's likely a systematic issue (rate limit, API down, network, or market closed)
                # rather than all of them actually being invalid symbols.
                if len(final_missing) > len(symbols_yf) * 0.5 and len(symbols_yf) > 5:
                    if all_reliable_missing and market_closed_now:
                        logging.info(
                            f"  Hist Fetch Helper: Systematic absence of data for {len(final_missing)} reliable symbols during after-hours. This is expected."
                        )
                    else:
                        logging.warning(
                            f"  Hist Fetch Helper: High failure rate detected ({len(final_missing)}/{len(symbols_yf)}). Skipping cache invalidation to avoid false positives."
                        )

                    final_missing = []  # Emptying this prevents the loop below from marking them as invalid

                # Check for rate limit indicators in logs of current execution
                # If we were rate limited, don't mark anything as invalid.
                rate_limit_detected = any(
                    "429" in msg or "Too Many Requests" in msg
                    for msg in str(all_missing_symbols)
                )  # Heuristic
                if rate_limit_detected:
                    logging.info(
                        "  Hist Fetch Helper: Rate limit detected in batch. Skipping cache invalidation."
                    )
                    final_missing = []

                for s in final_missing:
                    # SAFETY: Don't mark reliable symbols as invalid based on a transient failure
                    if s.upper() in RELIABLE_SYMBOLS or s.startswith("^"):
                        logging.info(
                            f"  Hist Fetch Helper: {s} is in RELIABLE_SYMBOLS whitelist. Skipping invalidation."
                        )
                        continue

                    # SAFETY: Don't mark as invalid if rate limiting was detected earlier in the loop
                    # Note: all_missing_symbols was built from responses that might have 429s.

                    logging.warning(
                        f"  Hist Fetch Helper: Marking {s} as invalid (cached for {INVALID_SYMBOLS_DURATION // 3600}h)."
                    )
                    invalid_cache[s] = now_ts
                    cache_needs_update = True

        if cache_needs_update:
            logging.info(
                f"Hist Fetch Helper: Saving updated invalid symbols cache (Total: {len(invalid_cache)})."
            )
            self._save_invalid_symbols_cache(invalid_cache)

        # --- CACHE WRITE (Intraday) ---
        # A window of months is saved once the session has ended: the archive is
        # only read then, and saving that many bars takes longer than fetching
        # them, on every refresh of the graph.
        long_window = (yf_end_date - yf_start_date).days > 40
        if (
            is_intraday
            and historical_data
            and not (long_window and is_extended_session_open())
        ):
            # Save fetched data to DB for future after-hours use
            # We do this specifically for intraday because daily is handled by history cache file
            try:
                # logging.info(f"Hist Fetch Helper: Saving {len(historical_data)} symbols to Intraday DB Cache...")
                for sym, df in historical_data.items():
                    self.db.upsert_intraday(sym, df, db_interval)
            except Exception as e_db_save:
                logging.error(
                    f"Hist Fetch Helper: Error saving to Intraday DB: {e_db_save}"
                )

        # --- SMART ANCHOR: Inject Daily Open into Intraday gaps ---
        if is_intraday and historical_data:
            logging.info(
                f"Hist Fetch Helper: Applying Smart Anchor (Daily-Open Injection) for {len(historical_data)} symbols..."
            )
            try:
                # Fetch daily data (1d) for the same symbols and period to get official Open prices
                # We use recursion but with interval="1d" to bypass this block.
                # We also force use_cache=True to make it as fast as possible.
                daily_data = self._fetch_yf_historical_data(
                    symbols_yf=list(historical_data.keys()),
                    start_date=start_date,
                    end_date=end_date,
                    interval="1d",
                    use_cache=True,
                )

                inject_count = 0
                for sym, df_intra in historical_data.items():
                    if df_intra.empty:
                        continue

                    # Process each day in the intraday range
                    intra_dates = df_intra.index.normalize().unique()
                    for d in intra_dates:
                        # NY Market Open Time: 09:30 AM
                        anchor_ts = (
                            pd.Timestamp(
                                datetime.combine(
                                    d, datetime.strptime("09:30", "%H:%M").time()
                                )
                            )
                            .tz_localize("America/New_York")
                            .tz_convert("UTC")
                        )

                        if anchor_ts not in df_intra.index:
                            open_val = None

                            # 1. Try to get from daily_data fetch
                            if sym in daily_data:
                                df_daily = daily_data[sym]
                                daily_date_mask = (
                                    df_daily.index.normalize()
                                    == pd.Timestamp(d).normalize()
                                )
                                if daily_date_mask.any():
                                    row_daily = df_daily[daily_date_mask]
                                    if "open_price" in row_daily.columns and pd.notna(
                                        row_daily["open_price"].iloc[0]
                                    ):
                                        open_val = row_daily["open_price"].iloc[0]
                                    else:
                                        open_val = row_daily["price"].iloc[0]

                            # 2. Fallback to Ticker.info for 'today' if daily fetch failed (common for active sessions)
                            if open_val is None and d.date() == today:
                                try:
                                    t_obj = yf.Ticker(sym)
                                    open_val = t_obj.info.get(
                                        "regularMarketOpen"
                                    ) or t_obj.info.get("open")
                                except Exception:
                                    pass

                            # 3. Inject if found
                            if open_val:
                                if "price" not in df_intra.columns:
                                    df_intra["price"] = np.nan
                                df_intra.at[anchor_ts, "price"] = open_val
                                inject_count += 1

                if inject_count > 0:
                    logging.info(
                        f"Hist Fetch Helper: Injected {inject_count} anchor points (Daily Open) into intraday series."
                    )
                    # Re-sort after injection
                    for sym in historical_data:
                        historical_data[sym] = historical_data[sym].sort_index()
            except Exception as e_anchor:
                logging.warning(
                    f"Hist Fetch Helper: Smart Anchor injection failed: {e_anchor}"
                )

        logging.info(
            f"Hist Fetch Helper: Finished fetching ({len(historical_data)} symbols successful)."
        )
        return historical_data

    def _load_historical_manifest_and_data(
        self,
        expected_cache_key: str,
        symbols_to_load: List[str],
        data_type: str = "price",  # "price" or "fx"
    ) -> Tuple[Dict[str, pd.DataFrame], bool]:
        """
        Loads historical data for specified symbols by first checking a manifest file
        and then loading individual symbol data files.

        Args:
            expected_cache_key (str): The cache key expected for the current data request.
            symbols_to_load (List[str]): List of YF tickers to load data for.
            data_type (str): "price" for stock/benchmark prices, "fx" for FX rates.

        Returns:
            Tuple[Dict[str, pd.DataFrame], bool]:
                - loaded_symbol_data (Dict): DataFrames loaded, keyed by symbol.
                - manifest_is_valid_and_complete (bool): True if manifest was valid and all
                                                        requested symbols were found and loaded.
        """
        loaded_symbol_data: Dict[str, pd.DataFrame] = {}
        manifest_path = self._get_historical_manifest_path()
        # manifest_data_section_key is still relevant for organizing within "sections"
        manifest_data_section_key = (
            "historical_prices" if data_type == "price" else "historical_fx_rates"
        )

        logging.info(
            f"Hist Cache Load ({data_type}): Attempting to load manifest. File='{manifest_path}', Expected Key='{expected_cache_key[:50]}...'"
        )

        if not os.path.exists(manifest_path):
            logging.info(
                f"Hist Cache Load ({data_type}): Manifest MISS (file not found)."
            )
            return loaded_symbol_data, False

        # Initialize manifest with the new structure in mind if it's being created
        # or to ensure "sections" key exists if loading an old manifest (though version check should handle this)
        manifest = {"global_version": "1.2", "sections": {}}

        loaded_manifest_content = _safe_json_load(manifest_path)
        if loaded_manifest_content:
            if (
                not isinstance(loaded_manifest_content, dict)
                or loaded_manifest_content.get("global_version") != "1.2"
            ):  # Check for new version
                logging.warning(
                    f"Hist Cache Load ({data_type}): Manifest file '{manifest_path}' is old version or invalid structure. Ignoring cache and rebuilding."
                )
                # Optionally, delete the old manifest here to force a clean save later
                return loaded_symbol_data, False
            manifest = loaded_manifest_content
        else:
            # If manifest exists but safe_load failed (corrupt), delete it
            if os.path.exists(manifest_path):
                logging.error(
                    f"Hist Cache Load ({data_type}): Manifest '{manifest_path}' is corrupt. Deleting."
                )
                try:
                    os.remove(manifest_path)
                except Exception:
                    pass
            return loaded_symbol_data, False
        # Global version check passed, manifest is valid

        # New logic: Access the specific cache key entry within the data type section
        sections = manifest.get("sections", {})
        data_type_entries = sections.get(manifest_data_section_key, {})
        section_metadata_for_key = data_type_entries.get(expected_cache_key)

        if section_metadata_for_key is None:
            logging.info(
                f"Hist Cache Load ({data_type}): Manifest MISS (expected cache key '{expected_cache_key[:50]}...' not found in '{manifest_data_section_key}' section). Ignoring cache."
            )
            return loaded_symbol_data, False

        logging.info(
            f"Hist Cache Load ({data_type}): Manifest HIT (key '{expected_cache_key[:50]}...' found). Loading individual symbol files..."
        )
        # Files are listed under 'files' within the section
        symbol_files_in_manifest = section_metadata_for_key.get("files", {})
        all_symbols_found_and_loaded = True

        for yf_symbol in symbols_to_load:
            if (
                yf_symbol in symbol_files_in_manifest
            ):  # Check if symbol is listed in manifest
                symbol_file_path = self._get_historical_symbol_data_path(
                    yf_symbol, data_type
                )
                if os.path.exists(symbol_file_path):
                    try:
                        with open(symbol_file_path, "r", encoding="utf-8") as sf:
                            symbol_data_json_str = sf.read()  # Read as string
                        # Deserialize this single symbol's data
                        df_symbol = self._deserialize_single_historical_df(
                            symbol_data_json_str
                        )
                        if not df_symbol.empty:
                            loaded_symbol_data[yf_symbol] = df_symbol
                        else:
                            logging.warning(
                                f"Hist Cache Load ({data_type}): Empty data after deserializing {symbol_file_path} for {yf_symbol}."
                            )
                            all_symbols_found_and_loaded = (
                                False  # Mark as incomplete if a file is empty
                            )
                    except Exception as e_sym_load:
                        logging.error(
                            f"Hist Cache Load ({data_type}): Error loading/deserializing file {symbol_file_path} for {yf_symbol}: {e_sym_load}"
                        )
                        all_symbols_found_and_loaded = False
                else:
                    logging.warning(
                        f"Hist Cache Load ({data_type}): Symbol file {symbol_file_path} for {yf_symbol} listed in manifest but not found."
                    )
                    all_symbols_found_and_loaded = False
            else:
                logging.info(
                    f"Hist Cache Load ({data_type}): Symbol {yf_symbol} not listed in manifest's '{manifest_data_section_key}.files' section."
                )
                all_symbols_found_and_loaded = False  # Symbol not in manifest means cache is incomplete for this request

        if all_symbols_found_and_loaded:
            logging.info(
                f"Hist Cache Load ({data_type}): Successfully loaded all {len(symbols_to_load)} requested symbols from individual files."
            )
        else:
            logging.warning(
                f"Hist Cache Load ({data_type}): Not all requested symbols were successfully loaded from cache."
            )

        return loaded_symbol_data, all_symbols_found_and_loaded

    def _save_historical_data_and_manifest(
        self,
        cache_key_to_save: str,
        data_to_save_map: Dict[str, pd.DataFrame],
        data_type: str = "price",
        interval: str = "1d",
    ):
        """Saves individual symbol historical data files and updates the manifest.json."""
        manifest_path = self._get_historical_manifest_path()
        manifest_data_section_key = (
            "historical_prices" if data_type == "price" else "historical_fx_rates"
        )

        logging.info(
            f"Hist Cache Save ({data_type}): Saving {len(data_to_save_map)} symbols and updating manifest. Key='{cache_key_to_save[:50]}...'"
        )

        current_manifest_symbol_entries = {}
        for yf_symbol, df_data in data_to_save_map.items():
            if df_data.empty:
                logging.debug(
                    f"Hist Cache Save ({data_type}): Skipping empty DataFrame for {yf_symbol}."
                )
                continue
            symbol_file_path = self._get_historical_symbol_data_path(
                yf_symbol, data_type, interval=interval
            )
            try:
                # Serialize DataFrame to JSON string
                json_str = df_data.to_json(orient="split", date_format="iso")

                # ATOMIC WRITE: Write to UNIQUE temp file first, then rename
                # Use tempfile.NamedTemporaryFile in the same directory to ensure atomic move
                target_dir = os.path.dirname(symbol_file_path)
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=target_dir, delete=False
                ) as tf:
                    temp_file_path = tf.name
                    tf.write(json_str)
                    tf.flush()
                    os.fsync(tf.fileno())  # Ensure write to disk

                # Atomic replace
                os.replace(temp_file_path, symbol_file_path)

                current_manifest_symbol_entries[yf_symbol] = (
                    True  # Could store mtime or hash here later
                )
            except Exception as e_sym_save:
                logging.error(
                    f"Hist Cache Save ({data_type}): Error saving data for {yf_symbol} to {symbol_file_path}: {e_sym_save}"
                )

        # Load existing manifest to update it, or create new if not exists
        full_manifest_content = {
            "global_version": "1.2",  # Use new version
            "sections": {},  # Initialize sections
        }
        if os.path.exists(manifest_path):
            try:
                with open(manifest_path, "r", encoding="utf-8") as f_m:
                    loaded_content = json.load(f_m)
                    # Check if loaded content is new version and valid structure
                    if (
                        isinstance(loaded_content, dict)
                        and loaded_content.get("global_version") == "1.2"
                        and isinstance(loaded_content.get("sections"), dict)
                    ):
                        full_manifest_content = loaded_content
                    else:
                        logging.warning(
                            f"Hist Cache Save ({data_type}): Existing manifest '{manifest_path}' is old version or invalid. Creating new one."
                        )
                        # full_manifest_content remains as the new default structure
            except Exception as e_read_manifest:
                logging.warning(
                    f"Hist Cache Save ({data_type}): Could not read existing manifest '{manifest_path}', creating new one: {e_read_manifest}"
                )
                # full_manifest_content remains as the new default structure

        # Ensure the data type section exists in "sections"
        if manifest_data_section_key not in full_manifest_content["sections"]:
            full_manifest_content["sections"][manifest_data_section_key] = {}

        # Update or add the entry for the specific cache_key_to_save within its data type section
        full_manifest_content["sections"][manifest_data_section_key][
            cache_key_to_save
        ] = {
            "_timestamp": datetime.now(timezone.utc).isoformat(),
            "files": current_manifest_symbol_entries,  # List of symbol files under this key
        }
        full_manifest_content["global_timestamp"] = datetime.now(
            timezone.utc
        ).isoformat()  # Overall manifest timestamp
        try:
            # ATOMIC WRITE: Write to UNIQUE temp file first, then rename
            target_dir = os.path.dirname(manifest_path)
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=target_dir, delete=False
            ) as tf:
                temp_manifest_path = tf.name
                json.dump(full_manifest_content, tf, indent=2)
                tf.flush()
                os.fsync(tf.fileno())  # Ensure write to disk

            os.replace(temp_manifest_path, manifest_path)

            # CORRECTED: Use full_manifest_content (Logic preserved from original block)
            logging.info(
                f"Hist Cache Save ({data_type}): Manifest updated at {manifest_path}"
            )
        except Exception as e_manifest_save:
            logging.error(
                f"Hist Cache Save ({data_type}): Error writing manifest file '{manifest_path}': {e_manifest_save}"
            )

    def _deserialize_single_historical_df(self, data_json_str: str) -> pd.DataFrame:
        """Deserializes a single historical DataFrame from its JSON string representation."""
        df = pd.DataFrame()
        if not data_json_str:
            return df
        try:
            # Using StringIO as pd.read_json expects a file-like object or path for string input
            df_temp = pd.read_json(StringIO(data_json_str), orient="split", dtype=None)
            df_temp.index = pd.to_datetime(df_temp.index, errors="coerce", utc=True)

            # --- FIX: Support legacy cache keys (Close/Adj Close) ---
            if "price" not in df_temp.columns and not df_temp.empty:
                if "Close" in df_temp.columns:
                    df_temp = df_temp.rename(columns={"Close": "price"})
                elif "Adj Close" in df_temp.columns:
                    df_temp = df_temp.rename(columns={"Adj Close": "price"})
                elif len(df_temp.columns) == 1:
                    # Fallback to first column
                    df_temp = df_temp.rename(columns={df_temp.columns[0]: "price"})

            if "price" in df_temp.columns:
                df_temp["price"] = pd.to_numeric(df_temp["price"], errors="coerce")
                df_temp = df_temp.dropna(
                    subset=["price"]
                )  # Ensure 'price' column has valid data
            df_temp = df_temp[pd.notnull(df_temp.index)]  # Ensure index is valid dates
            if not df_temp.empty:
                df = df_temp.sort_index()
        except Exception as e_deser:
            logging.debug(
                f"DEBUG: Error deserializing single historical DataFrame: {e_deser}"
            )
        return df

    def _deserialize_historical_data(  # This method might become less used or simplified
        self, cached_data: Dict, key_name: str, expected_keys: List[str]
    ) -> Dict[str, pd.DataFrame]:
        """
        Deserializes cached historical data (prices or FX) from JSON strings.
        NOTE: With per-symbol files, this is mostly for the old cache format or specific internal uses.
        Logs detailed information about the cache loading attempt.
        """
        logging.info(
            f"Hist Cache Deserialize (old format): Section='{key_name}', Expected Keys='{len(expected_keys)}'"
        )
        deserialized_dict = {}
        data_section = cached_data.get(key_name, {})
        if not isinstance(data_section, dict):
            logging.warning(
                f"Hist Cache Deserialize: Section '{key_name}' is not a dict or missing."
            )
            return {}  # Invalid section

        for expected_key in expected_keys:
            data_json = data_section.get(expected_key)
            df = pd.DataFrame()  # Default to empty
            if data_json:
                try:
                    df = self._deserialize_single_historical_df(data_json)
                except Exception as e_deser:
                    logging.debug(
                        f"DEBUG: Error deserializing cached {key_name} for {expected_key}: {e_deser}"
                    )
            # Log success or failure of deserialization for this key
            status_msg = (
                "successfully" if not df.empty else "as empty DataFrame (or failed)"
            )
            logging.debug(
                f"Hist Cache Deserialize: Deserialized '{expected_key}' from section '{key_name}' {status_msg}."
            )
            deserialized_dict[expected_key] = df  # Store df (even if empty)
        return deserialized_dict

    def _store_daily_history(self, symbol: str, frame: pd.DataFrame, interval: str):
        source = frame.attrs.get("market_data_source", "yahoo")
        if source == "tiingo" and self.db.get_price_basis([symbol]).get(symbol) == BASIS_RAW:
            # Fallback readers receive split-only prices. In a converted archive
            # store their inverse under its EXISTING actions, so a subsequent
            # split-adjusted read reproduces the fallback exactly. Do not import
            # a second provider's action dates into the archive automatically.
            frame = self.db._adjust_frame(
                frame.copy(), symbol, BASIS_SPLIT_ADJ, ADJUST_NONE,
                self.db.get_actions([symbol]).get(symbol),
            )
        self.db.upsert_ohlcv(symbol, frame, interval=interval, source=source)

    @profile
    def _sync_to_db(
        self,
        symbols: List[str],
        start_date: date,
        end_date: date,
        data_type: str = "price",
        interval: str = "1d",
        integrity_check_symbols: Optional[Set[str]] = None,
    ):
        """
        Internal helper to synchronize YF data to the persistent DB.
        Implements the 'Overlapping Refresh' logic for data integrity.
        """
        is_fx = data_type == "fx"
        if interval != "1d":
            # Extra safety, though caller should handle this
            return self._fetch_yf_historical_data(
                symbols, start_date, end_date, interval=interval
            )

        # 0. Sync Throttling (Batched)
        now_est = get_est_now()
        now = now_est.to_pydatetime()
        now_date = now.date()
        # Rows written before the market-clock migration carry a naive,
        # server-local timestamp. Localize those to the server's zone so the
        # comparisons below measure a real elapsed duration instead of the
        # offset between two clocks — a naive Bangkok stamp read as EST reports
        # ~11 hours less than has actually passed, and the symbol never resyncs.
        server_tz = datetime.now().astimezone().tzinfo
        sync_needed = []

        if not symbols:
            return

        # Batch 1: Get Last Synced Times
        last_synced_map = self.db.get_sync_metadata_batch(symbols)

        # Determine which symbols *might* need sync based on time threshold
        potential_sync = []
        for sym in symbols:
            last_ts_str = last_synced_map.get(sym)
            if last_ts_str:
                try:
                    last_ts = datetime.fromisoformat(last_ts_str)
                    if last_ts.tzinfo is None:
                        last_ts = last_ts.replace(tzinfo=server_tz)
                    elapsed = now - last_ts
                    # The market date the last sync landed on, so the day
                    # comparisons below stay on the same clock as now_date.
                    last_sync_date = last_ts.astimezone(now.tzinfo).date()
                    is_stale = elapsed >= timedelta(hours=4)

                    # RELAXATION: If synced today, allow 15-min staleness during market hours
                    # to keep the 'Today' daily bar fresh for TWR/YTD calculations.
                    if not is_stale and last_sync_date == now_date and is_market_open():
                        if elapsed >= timedelta(minutes=15):
                            is_stale = True

                    # If synced yesterday but market is now open today, force a sync to get 'Today' row
                    if not is_stale and last_sync_date < now_date and is_market_open():
                        is_stale = True

                    if not is_stale:
                        continue
                except (ValueError, TypeError):
                    pass  # Corrupt timestamp, sync anyway
            potential_sync.append(sym)

        if not potential_sync:
            return

        # Batch 2: Get edge dates in DB
        table_name = "daily_ohlcv" if not is_fx else "daily_fx"
        last_db_dates_map = self.db.get_last_dates(potential_sync, table=table_name)
        first_db_dates_map = self.db.get_first_dates(potential_sync, table=table_name)

        for sym in potential_sync:
            last_db_date = last_db_dates_map.get(sym)
            first_db_date = first_db_dates_map.get(sym)

            fetch_start = start_date
            needs_sync = False

            if not last_db_date:
                needs_sync = True
            else:
                # Check for Forward Gap (New data)
                if last_db_date < end_date:
                    needs_sync = True
                    # 5-day overlap for integrity
                    fetch_start = min(start_date, last_db_date - timedelta(days=5))

                # Check for Backward Gap (Missing older history)
                if first_db_date and start_date < first_db_date:
                    needs_sync = True
                    # Ensure we fetch from the earliest requested point
                    fetch_start = min(fetch_start, start_date)

            if needs_sync:
                sync_needed.append((sym, fetch_start))

        if not sync_needed:
            return

        # 2. Perform fetches
        from collections import defaultdict

        by_start = defaultdict(list)
        for s, start in sync_needed:
            by_start[start].append(s)

        for start, syms in by_start.items():
            logging.info(
                f"Syncing {len(syms)} {data_type} symbols to DB from {start} to {end_date}..."
            )
            if not is_fx:
                fetched = self._fetch_yf_historical_data(
                    syms, start, end_date, interval=interval
                )
                for s, df in fetched.items():
                    if not df.empty:
                        # Integrity is checked for EVERY symbol, not just held
                        # ones. The old gate skipped anything absent from
                        # `integrity_check_symbols` — sold positions, benchmarks,
                        # every screener symbol — so a split in an unwatched
                        # symbol spliced two price bases together silently.
                        # `integrity_check_symbols` now only prioritises the
                        # expensive repair, it no longer gates detection.
                        consistent, reason = self.db.check_integrity(s, df)

                        if not consistent:
                            # Repair from the symbol's own earliest stored date,
                            # not a hardcoded year. A fixed 2000-01-01 floor left
                            # everything before it (AAPL, SPGI and the indices
                            # reach back to 1980) stranded on the old basis,
                            # turning one seam into two.
                            earliest = self.db.get_first_dates([s]).get(s)
                            inception = (
                                min(earliest, date(2000, 1, 1))
                                if earliest
                                else date(2000, 1, 1)
                            )
                            logging.warning(
                                f"Market DB Integrity: {reason}. "
                                f"Triggering full re-fetch for {s} from {inception}."
                            )
                            full_df_map = self._fetch_yf_historical_data(
                                [s], inception, end_date, interval=interval
                            )
                            if s in full_df_map:
                                self._store_daily_history(s, full_df_map[s], interval)
                        else:
                            self._store_daily_history(s, df, interval)
            else:
                fetched_fx = self._fetch_yf_historical_data(
                    syms, start, end_date, interval=interval
                )
                for s, df in fetched_fx.items():
                    if not df.empty:
                        self.db.upsert_fx(s, df, interval=interval)

        # 3. Update metadata.
        # INSERT OR REPLACE deletes the existing row and re-inserts it, so every
        # column not named here reverts to its default — which would silently
        # reset a converted symbol's price_basis back to the legacy basis on the
        # next sync. Touch only last_synced.
        with self.db._get_connection() as conn:
            sql_store.touch_sync_metadata(conn, symbols, now.isoformat())
            conn.commit()

    def get_historical_data(
        self,
        symbols_yf: List[str],
        start_date: date,
        end_date: date,
        interval: str = "1d",
        use_cache: bool = True,
        cache_key: Optional[str] = None,
        cache_file: Optional[str] = None,
        integrity_check_symbols: Optional[Set[str]] = None,
    ) -> Tuple[Dict[str, pd.DataFrame], bool]:
        """Loads/fetches ADJUSTED historical price data using persistent DB and YF."""
        if isinstance(start_date, pd.Timestamp):
            start_date = start_date.date()
        if isinstance(end_date, pd.Timestamp):
            end_date = end_date.date()
        if interval == "D":
            interval = "1d"

        logging.info(
            f"Hist Prices (DB): Fetching {len(symbols_yf)} symbols ({start_date} to {end_date})..."
        )

        # 0. Bypass DB for intraday data
        if interval != "1d":
            return self._fetch_yf_historical_data(
                symbols_yf, start_date, end_date, interval=interval, use_cache=use_cache
            ), False

        # 0.5 Check for Static Prices (User overrides)
        static_data: Dict[str, pd.DataFrame] = {}
        non_static_symbols = []
        for sym in symbols_yf:
            df_static = self._load_static_prices(sym)
            if df_static is not None:
                # Mask to requested range
                mask = (df_static.index.date >= start_date) & (
                    df_static.index.date <= end_date
                )
                static_data[sym] = df_static.loc[mask]
                logging.info(
                    f"Hist Prices: Loaded {len(static_data[sym])} rows from STATIC price table for {sym}"
                )
            else:
                non_static_symbols.append(sym)

        # 1. Sync missing range to DB (with 5-day overlap for integrity)
        if use_cache and non_static_symbols:
            try:
                self._sync_to_db(
                    symbols_yf,
                    start_date,
                    end_date,
                    data_type="price",
                    interval=interval,
                    integrity_check_symbols=integrity_check_symbols,
                )
            except Exception as e:
                logging.error(f"Error syncing to Market DB: {e}")
                # Continue anyway, we'll try to pull from DB what we have or YF directly if needed

        # 2. Pull everything from DB (Batched)
        historical_prices_yf_adjusted: Dict[str, pd.DataFrame] = {}

        db_results = self.db.get_ohlcv_batch(
            symbols_yf, start_date, end_date, interval=interval
        )
        if db_results:
            # Normalize columns to match expected 'price' format
            for sym, df_db in db_results.items():
                if df_db.empty:
                    continue

                # Prefer raw Close (the historical price the user saw). Adj
                # Close folds in future dividends and produces phantom
                # day-1 losses on every buy of a dividend-paying asset.
                price_series = None
                if "Close" in df_db.columns:
                    price_series = df_db["Close"]
                elif "Adj Close" in df_db.columns:
                    price_series = df_db["Adj Close"]

                if price_series is not None:
                    df_clean = price_series.to_frame(name="price")
                    if "Volume" in df_db.columns:
                        df_clean["Volume"] = df_db["Volume"]
                    # Normalize index to UTC once at the source so downstream
                    # code (valuation, standardization) doesn't repeat this.
                    if not isinstance(df_clean.index, pd.DatetimeIndex):
                        df_clean.index = pd.to_datetime(df_clean.index, utc=True)
                    elif df_clean.index.tz is None:
                        # The same index to_datetime(..., utc=True) builds for a
                        # naive DatetimeIndex, without its ~3 ms per call.
                        df_clean.index = df_clean.index.tz_localize("UTC")
                    historical_prices_yf_adjusted[sym] = df_clean

        # Merge static data back in
        historical_prices_yf_adjusted.update(static_data)

        # 3. Validation and fallback
        fetch_failed = False
        missing = [
            s
            for s in symbols_yf
            if s not in historical_prices_yf_adjusted
            or historical_prices_yf_adjusted[s].empty
        ]

        if missing:
            logging.warning(
                f"Hist Prices: {len(missing)} symbols missing from DB after sync: {missing}"
            )
            # Try direct fetch as fallback
            # We fetch directly using the helper which bypasses DB read but does standard processing
            if use_cache:
                logging.info(
                    f"Hist Prices: Triggering direct fallback fetch for {len(missing)} missing symbols..."
                )
                fallback_data = self._fetch_yf_historical_data(
                    missing, start_date, end_date, interval=interval
                )

                # Merge fallback results
                for sym, df in fallback_data.items():
                    if not df.empty:
                        historical_prices_yf_adjusted[sym] = df
                        # Optional: could update DB here, but _sync_to_db already tried and presumably failed or skipped
                        # Maybe we don't spam attempts to write if it just failed.

                # Re-check missing
                still_missing = [
                    s
                    for s in missing
                    if s not in historical_prices_yf_adjusted
                    or historical_prices_yf_adjusted[s].empty
                ]
                if still_missing:
                    fetch_failed = True
                    logging.warning(
                        f"Hist Prices: Still missing {len(still_missing)} symbols after fallback: {still_missing}"
                    )
                else:
                    fetch_failed = False  # Recovered
            else:
                fetch_failed = True

        return historical_prices_yf_adjusted, fetch_failed

    def _save_files_only(self, data_map, data_type, interval="1d"):
        """Saves individual symbol data files without updating a global manifest."""
        for yf_symbol, df in data_map.items():
            if df is None or df.empty:
                continue
            symbol_file_path = self._get_historical_symbol_data_path(
                yf_symbol, data_type=data_type, interval=interval
            )
            try:
                df.to_json(symbol_file_path, orient="split", date_format="iso")
            except Exception as e:
                logging.error(f"Error saving file for {yf_symbol}: {e}")

    def get_historical_fx_rates(
        self,
        fx_pairs_yf: List[str],
        start_date: date,
        end_date: date,
        interval: str = "1d",
        use_cache: bool = True,
        cache_key: Optional[str] = None,
        cache_file: Optional[str] = None,
    ) -> Tuple[Dict[str, pd.DataFrame], bool]:
        """Loads/fetches historical FX rates (vs USD). Persists daily rates to DB."""
        if isinstance(start_date, pd.Timestamp):
            start_date = start_date.date()
        if isinstance(end_date, pd.Timestamp):
            end_date = end_date.date()
        if interval == "D":
            interval = "1d"

        if interval != "1d":
            return self._fetch_yf_historical_data(
                fx_pairs_yf,
                start_date,
                end_date,
                interval=interval,
                use_cache=use_cache,
            ), False

        logging.info(
            f"Hist FX (DB): Fetching {len(fx_pairs_yf)} pairs ({start_date} to {end_date})..."
        )

        # 1. Sync missing range to DB
        if use_cache:
            try:
                self._sync_to_db(
                    fx_pairs_yf, start_date, end_date, data_type="fx", interval=interval
                )
            except Exception as e:
                logging.error(f"Error syncing FX to Market DB: {e}")

        # 2. Pull from DB
        historical_fx_yf: Dict[str, pd.DataFrame] = {}
        for pair in fx_pairs_yf:
            df = self.db.get_fx(pair, start_date, end_date, interval=interval)
            if not df.empty:
                historical_fx_yf[pair] = df

        # 3. Validation
        fetch_failed = False
        missing = [
            p
            for p in fx_pairs_yf
            if p not in historical_fx_yf or historical_fx_yf[p].empty
        ]
        if missing:
            logging.warning(
                f"Hist FX: {len(missing)} pairs missing from DB after sync: {missing}"
            )
            fetch_failed = True

        return historical_fx_yf, fetch_failed

    @profile
    def get_fundamental_data(
        self, yf_symbol: str, force_refresh: bool = False
    ) -> Optional[Dict[str, Any]]:
        """
        Fetches fundamental data (ticker.info) for a given Yahoo Finance symbol.
        Uses a directory of JSON files for caching (one file per symbol).

        Args:
            yf_symbol (str): The Yahoo Finance ticker symbol (e.g., "AAPL").
            force_refresh (bool): If True, bypasses cache and forces a fresh fetch.

        Returns:
            Optional[Dict[str, Any]]: A dictionary containing the fundamental data,
                                      or None if fetching fails or symbol is invalid.
        """
        _ensure_yfinance()
        if not YFINANCE_AVAILABLE:
            logging.error("yfinance not available. Cannot fetch fundamental data.")
            return None
        if not yf_symbol or not isinstance(yf_symbol, str) or not yf_symbol.strip():
            logging.warning(f"Invalid yf_symbol provided for fundamentals: {yf_symbol}")
            return None

        logging.debug(
            f"Requesting fundamental data for YF symbol: {yf_symbol} (force_refresh={force_refresh})"
        )

        # --- Construct cache file path for this specific symbol ---
        # Ensure the cache directory exists (already done in __init__, but safe to repeat)
        os.makedirs(self.fundamentals_cache_dir, exist_ok=True)
        # Create the file path for this symbol's data
        symbol_cache_file = os.path.join(
            self.fundamentals_cache_dir, f"{yf_symbol}.json"
        )

        # --- Caching Logic (per symbol file) ---
        cached_data = None
        cache_valid = False  # Flag for the *specific symbol's file*

        if not force_refresh and os.path.exists(symbol_cache_file):
            symbol_cache_entry = _safe_json_load(symbol_cache_file)
            if symbol_cache_entry:
                # Check timestamp within the loaded entry
                if symbol_cache_entry and isinstance(symbol_cache_entry, dict):
                    cache_timestamp_str = symbol_cache_entry.get("timestamp")
                    if cache_timestamp_str:
                        cache_timestamp = datetime.fromisoformat(cache_timestamp_str)

                        # --- SMART CACHING ---
                        # Expiry is re-derived from the entry itself rather than
                        # read back from `valid_until`. That stored value is only
                        # ever as good as the build that wrote it: an earlier one
                        # parked expiry 24h *after* the next report, which pinned
                        # some blobs months out (a name reporting in October was
                        # served pre-report until October). Recomputing makes the
                        # read agree with the write by construction, and applies
                        # any policy change to entries already on disk.
                        entry_data = symbol_cache_entry.get("data") or {}
                        valid_until = fundamentals_valid_until(
                            entry_data,
                            cache_timestamp,
                            cache_timestamp
                            + timedelta(hours=FUNDAMENTALS_CACHE_DURATION_HOURS),
                        )
                        is_valid = datetime.now(timezone.utc) < valid_until
                        if not is_valid:
                            logging.info(
                                f"Fundamentals cache expired for {yf_symbol} (valid until {valid_until.isoformat()})"
                            )

                        if is_valid:
                            cached_data = symbol_cache_entry.get("data")
                            # CRITICAL: Reject "empty" or "poisoned" cache entries
                            is_poisoned = cached_data is None or len(cached_data) <= 8
                            if (
                                cached_data
                                and cached_data.get("quoteType", "").upper() == "EQUITY"
                            ):
                                # If missing both identifiers, it's likely a poisoned lookup
                                if not cached_data.get(
                                    "lastFiscalYearEnd"
                                ) and not cached_data.get("mostRecentQuarter"):
                                    is_poisoned = True

                            if not is_poisoned:
                                cache_valid = True
                                logging.debug(
                                    f"Using valid fundamentals cache for {yf_symbol} from file"
                                )
                            else:
                                logging.info(
                                    f"Rejecting poisoned/empty/incomplete fundamentals cache for {yf_symbol} (Keys: {len(cached_data) if cached_data else 0}). PURGING FILE."
                                )
                                cache_valid = False
                                try:
                                    os.remove(symbol_cache_file)
                                    logging.info(
                                        f"Purged corrupt cache file: {symbol_cache_file}"
                                    )
                                except Exception as e_del:
                                    logging.error(
                                        f"Failed to purge corrupt cache file {symbol_cache_file}: {e_del}"
                                    )

                    # --- ETF CACHE FRESHNESS CHECK ---
                    if cache_valid and cached_data:
                        qt = str(cached_data.get("quoteType", "")).upper()
                        if (
                            qt in ("ETF", "MUTUALFUND")
                            and "etf_data" not in cached_data
                        ):
                            # If cache is valid (within 24h) but missing ETF data, force refresh
                            age = datetime.now(timezone.utc) - cache_timestamp
                            if age > timedelta(minutes=5):
                                logging.info(
                                    f"Cache valid but missing ETF data for {yf_symbol} ({qt}). Forcing refresh (age: {age})."
                                )
                                cache_valid = False
                    # ---------------------------------
                    else:
                        if not cache_valid:
                            logging.info(
                                f"Fundamentals cache file for {yf_symbol} missing timestamp or invalid. Treating as expired: {symbol_cache_file}"
                            )

        if cache_valid and cached_data is not None:
            # Recompute dividendYield on read too — cached entries may hold
            # Yahoo's raw value (inconsistent fraction/percent, and stale after
            # a dividend change). robust_dividend_yield derives it from the
            # forward indicated rate / price for consistency with projections.
            try:
                _ry = robust_dividend_yield(cached_data)
                if _ry is not None:
                    cached_data["dividendYield"] = _ry
            except Exception as _e_ry:
                logging.debug(
                    f"robust_dividend_yield (cache hit) failed for {yf_symbol}: {_e_ry}"
                )
            return cached_data

        # --- Isolated Fetching Logic ---
        logging.info(
            f"Fetching fresh fundamental data for {yf_symbol} (isolated/cache miss)..."
        )
        try:
            # Use isolated fetch for single symbol info
            info_result = _run_isolated_fetch([yf_symbol], task="info")
            data = info_result.get(yf_symbol, {})

            if not data:
                logging.warning(
                    f"No fundamental data returned by isolated fetch for {yf_symbol}."
                )
                data = {}

            # --- ETF DATA EXTRACTION (Isolated) ---
            # _run_isolated_fetch for 'info' now returns etf_data inside the 'info' dict.
            # No need for direct Ticker instantiation here.
            etf_data = data.get("etf_data")
            if etf_data:
                logging.info(f"Using ETF data from isolated fetch for {yf_symbol}")
            # --- END ETF DATA EXTRACTION ---

            # --- NORMALIZE YIELD IN PLACE (Consistency with Watchlist) ---
            # Define CACHE_VERSION here too if needed, or import. Using 2.
            CACHE_VERSION = 2
            try:
                div_yield = robust_dividend_yield(data)
                if div_yield is not None:
                    data["dividendYield"] = div_yield
            except Exception as e_norm_detail:
                logging.warning(
                    f"Error normalizing yield in detail fetch for {yf_symbol}: {e_norm_detail}"
                )
            # --- END NORMALIZATION ---

            # --- FIX: Populate expenseRatio from netExpenseRatio if missing ---
            # yfinance often returns expenseRatio as None for ETFs, but netExpenseRatio acts as the value.
            if (
                data.get("expenseRatio") is None
                and data.get("netExpenseRatio") is not None
            ):
                data["expenseRatio"] = data.get("netExpenseRatio")

            # --- SMART CACHING CALCULATION ---
            # Expire at the report, not after it — see fundamentals_valid_until.
            now_ts = datetime.now(timezone.utc)
            default_until = now_ts + timedelta(hours=FUNDAMENTALS_CACHE_DURATION_HOURS)
            try:
                valid_until = fundamentals_valid_until(data, now_ts, default_until)
                if valid_until < default_until:
                    logging.info(
                        f"Smart Caching {yf_symbol}: earnings-aware expiry {valid_until.isoformat()} "
                        f"(standard would be {default_until.isoformat()})"
                    )
            except Exception as e_smart:
                logging.warning(
                    f"Error calculating smart cache expiry for {yf_symbol}: {e_smart}"
                )
                valid_until = default_until

            # Use data.get('_fetch_timestamp') if provided, else use now.
            # In this isolated fetch context, we just fetched it.
            data["_fetch_timestamp"] = now_ts.isoformat()

            # Save to cache (only this symbol's file)
            # CRITICAL: Validate data before saving to prevent cache poisoning
            # A valid info dict should have at least a few keys like 'symbol', 'quoteType', 'longName'
            if data and len(data) > 3:
                try:
                    # MODIFIED: Save only the specific symbol's data to its file
                    symbol_cache_content = {
                        "timestamp": now_ts.isoformat(),
                        "valid_until": valid_until.isoformat(),
                        "version": CACHE_VERSION,
                        "data": data,
                    }
                    # Ensure the directory exists before writing (redundant but safe)
                    os.makedirs(self.fundamentals_cache_dir, exist_ok=True)
                    with open(symbol_cache_file, "w", encoding="utf-8") as f_write:
                        json.dump(
                            symbol_cache_content, f_write, indent=2, cls=NpEncoder
                        )  # Use NpEncoder for numpy types
                    logging.debug(
                        f"Saved fundamentals for {yf_symbol} to cache file: {symbol_cache_file}"
                    )
                except Exception as e_cache_write:
                    logging.warning(
                        f"Failed to write fundamentals cache file for {yf_symbol} ('{symbol_cache_file}'): {e_cache_write}"
                    )
            else:
                logging.warning(
                    f"Not saving fundamentals for {yf_symbol} - insufficient data (poison check failed)"
                )

            return data
        except Exception as e_fetch:
            logging.error(f"Error fetching fundamental data for {yf_symbol}: {e_fetch}")
            # traceback.print_exc()
            return None

    def _get_cached_statement_data(
        self, yf_symbol: str, statement_type: str, period_type: str = "annual"
    ) -> Optional[pd.DataFrame]:
        """
        Helper to load a specific financial statement (financials, balance_sheet, cashflow)
        for a symbol from its dedicated cache file.

        Args:
            yf_symbol (str): The Yahoo Finance ticker symbol.
            statement_type (str): Type of statement ("financials", "balance_sheet", "cashflow").
            period_type (str): "annual" or "quarterly".

        Returns:
            Optional[pd.DataFrame]: The cached DataFrame, or None if not found/valid.
        """
        if not yf_symbol or not statement_type or not period_type:
            return None

        statement_cache_file = os.path.join(
            self.fundamentals_cache_dir,
            f"{yf_symbol}_{statement_type}_{period_type}.json",
        )

        cached_entry = _safe_json_load(statement_cache_file)
        if cached_entry:
            cache_timestamp_str = cached_entry.get("timestamp")
            if cache_timestamp_str:
                cache_timestamp = datetime.fromisoformat(cache_timestamp_str)
                data_json_str = cached_entry.get("data_df_json")

                # Determine cache duration based on data content
                # If data is empty, use a short cache (15 mins) to allow retries
                is_empty_data = False
                if (
                    not data_json_str
                    or data_json_str == "{}"
                    or '"data":[]' in data_json_str
                ):
                    is_empty_data = True

                cache_duration = timedelta(hours=FUNDAMENTALS_CACHE_DURATION_HOURS)
                if is_empty_data:
                    cache_duration = timedelta(minutes=15)

                if datetime.now(timezone.utc) - cache_timestamp < cache_duration:
                    if data_json_str:
                        # Deserialize DataFrame from JSON string
                        df = pd.read_json(StringIO(data_json_str), orient="split")
                        logging.debug(
                            f"Using valid cache for {period_type} {statement_type} of {yf_symbol} from {statement_cache_file} (Age: {datetime.now(timezone.utc) - cache_timestamp})"
                        )
                        return df
                    elif is_empty_data:
                        # return empty DF if within short cache window
                        return pd.DataFrame()
                else:
                    logging.debug(
                        f"Cache expired for {period_type} {statement_type} of {yf_symbol} (Empty: {is_empty_data})"
                    )
        return None

    def _save_statement_data_to_cache(
        self,
        yf_symbol: str,
        statement_type: str,
        period_type: str,
        data_df: pd.DataFrame,
    ):
        """
        Helper to save a specific financial statement DataFrame to its dedicated cache file.
        """
        if (  # Allow saving empty df if that's what yf returns
            not yf_symbol or not statement_type or not period_type or data_df is None
        ):
            return

        statement_cache_file = os.path.join(
            self.fundamentals_cache_dir,
            f"{yf_symbol}_{statement_type}_{period_type}.json",
        )
        try:
            # Serialize DataFrame to JSON string
            data_df_json_str = data_df.to_json(
                orient="split", date_format="iso", default_handler=str
            )

            cache_content = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "data_df_json": data_df_json_str,
            }
            os.makedirs(self.fundamentals_cache_dir, exist_ok=True)
            with open(statement_cache_file, "w", encoding="utf-8") as f:
                json.dump(
                    cache_content, f, indent=2
                )  # No NpEncoder needed if df is stringified
            logging.debug(
                f"Saved {period_type} {statement_type} for {yf_symbol} to cache: {statement_cache_file}"
            )
        except Exception as e:
            logging.warning(
                f"Failed to write {period_type} {statement_type} cache for {yf_symbol} to {statement_cache_file}: {e}"
            )

    def _fetch_statement_data(
        self,
        yf_symbol: str,
        statement_type: str,
        period_type: str = "annual",
        force_refresh: bool = False,
    ) -> Optional[pd.DataFrame]:
        """
        Generic helper to fetch statement data, checking cache first (unless forced).
        """
        # --- Check Cache (Skip if force_refresh is True) ---
        if not force_refresh:
            cached_df = self._get_cached_statement_data(
                yf_symbol, statement_type, period_type
            )
            if (
                cached_df is not None
            ):  # Check if it's not None (could be empty DataFrame from cache)
                return cached_df

        logging.info(
            f"Fetching fresh {period_type} {statement_type} for {yf_symbol} (isolated)..."
        )
        try:
            _ensure_yfinance()
            if not YFINANCE_AVAILABLE:
                return None

            cached_df = self._get_cached_statement_data(
                yf_symbol, statement_type, period_type
            )
            if (
                cached_df is not None
            ):  # Check if it's not None (could be empty DataFrame from cache)
                return cached_df

            logging.info(
                f"Fetching fresh {period_type} {statement_type} for {yf_symbol} (isolated)..."
            )
            try:
                # Use isolated fetch for statements
                df = _run_isolated_fetch(
                    [yf_symbol],
                    task="statement",
                    statement_type=statement_type,
                    period_type=period_type,
                )

                if df is None:
                    df = pd.DataFrame()

                self._save_statement_data_to_cache(
                    yf_symbol, statement_type, period_type, df
                )
                return df
            except Exception as e:
                logging.error(
                    f"Error fetching {period_type} {statement_type} for {yf_symbol}: {e}"
                )
                # Cache empty to prevent retry loop
                self._save_statement_data_to_cache(
                    yf_symbol, statement_type, period_type, pd.DataFrame()
                )
                return pd.DataFrame()
        except Exception as e:
            logging.error(
                f"Error fetching {period_type} {statement_type} for {yf_symbol}: {e}"
            )
            # Cache empty to prevent retry loop
            self._save_statement_data_to_cache(
                yf_symbol, statement_type, period_type, pd.DataFrame()
            )
            return pd.DataFrame()

    @profile
    def get_financials(
        self, yf_symbol: str, period_type: str = "annual", force_refresh: bool = False
    ) -> Optional[pd.DataFrame]:
        """Income Statement, extended with SEC-filed history for annual periods."""
        df = self._fetch_statement_data(
            yf_symbol, "financials", period_type, force_refresh
        )
        return _with_edgar_history(yf_symbol, "financials", period_type, df)

    @profile
    def get_balance_sheet(
        self, yf_symbol: str, period_type: str = "annual", force_refresh: bool = False
    ) -> Optional[pd.DataFrame]:
        """Balance Sheet, extended with SEC-filed history for annual periods."""
        df = self._fetch_statement_data(
            yf_symbol, "balance_sheet", period_type, force_refresh
        )
        return _with_edgar_history(yf_symbol, "balance_sheet", period_type, df)

    @profile
    def get_cashflow(
        self, yf_symbol: str, period_type: str = "annual", force_refresh: bool = False
    ) -> Optional[pd.DataFrame]:
        """Cash Flow Statement, extended with SEC-filed history for annual periods."""
        df = self._fetch_statement_data(
            yf_symbol, "cashflow", period_type, force_refresh
        )
        return _with_edgar_history(yf_symbol, "cashflow", period_type, df)

    def get_exchange_for_symbol(self, yf_symbol: str) -> Optional[str]:
        """
        Fetches the exchange short name for a given symbol using cached fundamental data.

        Args:
            yf_symbol (str): The Yahoo Finance ticker symbol.

        Returns:
            Optional[str]: The exchange short name (e.g., "NMS", "SET") or None.
        """
        # This leverages the existing caching of get_fundamental_data (ticker.info)
        fundamental_data = self.get_fundamental_data(yf_symbol)
        if fundamental_data and isinstance(fundamental_data, dict):
            exchange_name = fundamental_data.get("exchange")
            logging.debug(
                f"Found exchange '{exchange_name}' for symbol '{yf_symbol}' from fundamental data."
            )
            return exchange_name
        logging.warning(f"Could not determine exchange for symbol '{yf_symbol}'.")
        return None

    def get_intraday_data(
        self, yf_symbol: str, period: str = "5d", interval: str = "1m"
    ) -> Optional[pd.DataFrame]:
        """
        Fetches intraday historical data for a given Yahoo Finance symbol.

        Note: Intraday data has limitations. e.g., 1-minute data is only available for
        the last 7 days. Data for intervals < 1h is only available for the last 60 days.
        `auto_adjust` is automatically set to False for intraday data.

        Args:
            yf_symbol (str): The Yahoo Finance ticker symbol (e.g., "AAPL").
            period (str): The period to fetch data for (e.g., "1d", "5d", "1mo").
                          See yfinance documentation for valid periods.
            interval (str): The data interval (e.g., "1m", "5m", "15m", "1h").
                            See yfinance documentation for valid intervals.

        Returns:
            Optional[pd.DataFrame]: A DataFrame containing the intraday data,
                                      or None if fetching fails.
        """
        _ensure_yfinance()
        if not YFINANCE_AVAILABLE:
            logging.error("yfinance not available. Cannot fetch intraday data.")
            return None
        if not yf_symbol or not isinstance(yf_symbol, str) or not yf_symbol.strip():
            logging.warning(
                f"Invalid yf_symbol provided for intraday data: {yf_symbol}"
            )
            return None

        logging.info(
            f"Fetching intraday data for {yf_symbol} (period: {period}, interval: {interval})"
        )

        try:
            # For intraday data, auto_adjust must be False.
            # yfinance handles this automatically for intervals less than 1d.
            # If '1d' is requested, fetch '2d' to ensure the full current day's data is available,
            # as yfinance can be inconsistent with timezones. We'll trim it later.
            fetch_period = "2d" if period == "1d" else period
            data = _run_isolated_fetch(
                tickers=[yf_symbol],
                period=fetch_period,
                interval=interval,
                task="history",
            )

            if data.empty:
                logging.warning(
                    f"No intraday data returned by yfinance for {yf_symbol} with period='{period}' and interval='{interval}'."
                )
                return None

            # --- ADDED: Flatten multi-level columns if they exist ---
            # yfinance can return multi-level columns even for a single ticker.
            # This simplifies the column structure (e.g., from ('Close', 'AAPL') to 'Close').
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.droplevel(1)

            # --- ADDED: Trim 1d data to the most recent trading day ---
            # This fixes a timezone issue where yfinance might not return the full
            # current day's data when '1d' is requested from a different timezone.
            # By fetching '2d' and trimming, we ensure the full session is present.
            # The period is adjusted to '2d' if '1d' is requested.
            if (
                period == "1d"
                and not data.empty
                and isinstance(data.index, pd.DatetimeIndex)
            ):
                # --- MODIFIED: More robust way to get the last trading day ---
                # .last('1D') can be unreliable across timezones. Instead, we find
                # the date with the most data points, which is the most recent
                # complete trading session.
                if not data.index.tz:
                    logging.warning(
                        "Intraday data is not timezone-aware. Cannot reliably determine last trading day."
                    )
                else:
                    # Group by calendar date and find the date with the most rows
                    day_counts = data.groupby(data.index.date).size()
                    if not day_counts.empty:
                        last_trading_day = day_counts.idxmax()
                        data = data[data.index.date == last_trading_day]

            return data

        except Exception as e_fetch:
            logging.error(f"Error fetching intraday data for {yf_symbol}: {e_fetch}")
            traceback.print_exc()
            return None


# --- END OF FILE market_data.py ---

_SHARED_MDP = None
_MDP_LOCK = threading.Lock()


def get_shared_mdp(hist_data_cache_dir_name="historical_data_cache"):
    """
    Returns a singleton instance of MarketDataProvider.
    """
    global _SHARED_MDP
    with _MDP_LOCK:
        if _SHARED_MDP is None:
            # Import here to avoid circular imports if any
            _SHARED_MDP = MarketDataProvider(
                hist_data_cache_dir_name=hist_data_cache_dir_name
            )
    return _SHARED_MDP

"""Portfolio summary/history calculation engine shared by the route modules.

Owns the in-process result caches (LRU, bounded) and the background
pre-calculation pool. Route modules import the public helpers; nothing here
imports from server.api, so route modules can depend on this freely.
"""

# ruff: noqa: E402
import asyncio
import hashlib
import json
import logging
import os
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, date, timedelta
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from fastapi import HTTPException
from starlette.concurrency import run_in_threadpool

import config
from config import BENCHMARK_MAPPING, YFINANCE_INDEX_TICKER_MAP
from db_utils import get_db_connection
import sql_store
from portfolio_logic import (
    CURRENT_HIST_VERSION,
    calculate_historical_performance,
    calculate_portfolio_summary,
)
from server.auth import User
from server.dependencies import get_config_manager, reload_data, resolve_user_db_path
from server.route_utils import (
    SWRCache,
    ComputationPending,
    _lru_get,
    _lru_put,
    _lru_invalidate,
    clean_nans,
    get_mdp,
)
from server.routes.market import clear_market_history_cache
from utils_time import (
    get_chart_session_date,
    get_est_today,
    is_extended_session_open,
    session_window,
)

INTRADAY_INTERVALS = frozenset(
    {"1m", "2m", "5m", "15m", "30m", "60m", "90m", "1h"}
)


def _session_bounds(day: date) -> Optional[Tuple[pd.Timestamp, pd.Timestamp]]:
    """`day`'s trading session as (start, end) instants, or None if the NYSE is shut."""
    window = session_window(day)
    if window is None:
        return None
    return (
        pd.Timestamp(window["session_start"]),
        pd.Timestamp(window["session_end"]),
    )


_PRECALC_POOL = ThreadPoolExecutor(max_workers=2)
_PRECALC_IN_FLIGHT: set = set()
_PORTFOLIO_SUMMARY_CACHE: OrderedDict = OrderedDict()
_CACHE_REVISIONS: dict[Optional[str], int] = {}
# The two heavy computations use stale-while-revalidate: a rolled-over cache
# window serves the previous result instantly and refreshes in the background,
# instead of blocking the request for the full 11–50s recompute. Freshness is
# tracked per entry, so their keys no longer embed a time bucket.
_RAW_CALC_CACHE = SWRCache()
_PORTFOLIO_HISTORY_CACHE = SWRCache()
# Return available figures before the frontend's proxy deadline. The shared
# computation keeps running, so subsequent polls reuse its eventual result.
_RAW_SUMMARY_WAIT_SECONDS = 20.0
_SUMMARY_HISTORY_WAIT_SECONDS = 1.0


def configuration_key(*values) -> str:
    """Stable revision of calculation inputs; independent of display preferences."""
    payload = json.dumps(
        values,
        sort_keys=True,
        default=lambda v: sorted(v) if isinstance(v, set) else str(v),
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:20]


def _evict_user_summary_cache(username: str):
    """Remove only the given user's entries from _PORTFOLIO_SUMMARY_CACHE.

    The summary cache key has db_path at index 2, which is unique per user.
    """
    user_path = resolve_user_db_path(username)
    _lru_invalidate(
        _PORTFOLIO_SUMMARY_CACHE, lambda key: len(key) > 2 and key[2] == user_path
    )


def _evict_user_history_cache(username: str):
    """Remove only the given user's entries from _PORTFOLIO_HISTORY_CACHE."""
    user_path = resolve_user_db_path(username)
    _PORTFOLIO_HISTORY_CACHE.invalidate(
        lambda k: isinstance(k, tuple) and len(k) > 0 and k[0] == user_path
    )


def _evict_user_raw_cache(username: str):
    """Remove only the given user's entries from _RAW_CALC_CACHE.

    The raw key is (currency, accounts_key, db_path, db_mtime) — db_path at
    index 2, as in the summary cache.
    """
    user_path = resolve_user_db_path(username)
    _RAW_CALC_CACHE.invalidate(
        lambda k: isinstance(k, tuple) and len(k) > 2 and k[2] == user_path
    )


def reload_data_and_clear_cache(current_user: Optional[User] = None):
    """Clear only the current user's cached data, leaving other users' caches intact."""
    username = current_user.username if current_user else None
    reload_data(username)
    if username:
        path = resolve_user_db_path(username)
        _CACHE_REVISIONS[path] = _CACHE_REVISIONS.get(path, 0) + 1
        _evict_user_summary_cache(username)
        _evict_user_history_cache(username)
        _evict_user_raw_cache(username)
        # Market history is shared benchmark data — safe to clear entirely on a write
        clear_market_history_cache()
    else:
        clear_portfolio_caches()
    logging.info(f"Caches cleared for user '{username or 'all'}'.")
    if current_user:
        trigger_background_precalculation(current_user)


def clear_portfolio_caches(username: Optional[str] = None):
    """Clears calculated caches (Summary, Raw, History) without wiping the transaction dataframe cache.

    Preference-only writes do not call this. Calculation inputs are fingerprinted;
    the revision additionally prevents old requests from publishing reusable entries
    after an explicit invalidation (including changes to global provider credentials).
    """
    if username:
        path = resolve_user_db_path(username)
        _CACHE_REVISIONS[path] = _CACHE_REVISIONS.get(path, 0) + 1
        _evict_user_summary_cache(username)
        _evict_user_history_cache(username)
        _evict_user_raw_cache(username)
        return
    for path in list(_CACHE_REVISIONS):
        _CACHE_REVISIONS[path] += 1
    _lru_invalidate(_PORTFOLIO_SUMMARY_CACHE)
    clear_market_history_cache()
    _PORTFOLIO_HISTORY_CACHE.clear()
    _RAW_CALC_CACHE.clear()
    logging.info(
        "Portfolio Summary, Raw, Market History, and Portfolio History caches cleared (Transaction cache retained)."
    )


def trigger_background_precalculation(current_user: User):
    """Triggers background task to calculate and store portfolio snapshots."""
    if current_user.username in _PRECALC_IN_FLIGHT:
        logging.debug(
            f"Precalc already in flight for {current_user.username}, skipping duplicate submission."
        )
        return
    _PRECALC_IN_FLIGHT.add(current_user.username)

    def run_precalc():
        try:
            logging.info(
                f"Starting background metric pre-calculation for user {current_user.username}"
            )
            from server.dependencies import get_transaction_data

            # retrieve user transaction data manually
            df, manual, user_map, excluded, acc_curr, cash_mode, path, mtime = (
                get_transaction_data(current_user)
            )
            if df.empty:
                logging.info("Skip precalc: dataframe is empty")
                return

            from portfolio_logic import (
                calculate_portfolio_summary,
                calculate_historical_performance,
            )
            from config import DEFAULT_CURRENCY
            import config
            from datetime import datetime

            today = get_est_today()

            # Call synchronous summary generator
            (
                overall_metrics,
                summary_df,
                holdings_dict,
                account_metrics,
                _,
                _,
                status,
            ) = calculate_portfolio_summary(
                all_transactions_df_cleaned=df,
                original_transactions_df_for_ignored=df,
                ignored_indices_from_load=set(),
                ignored_reasons_from_load={},
                display_currency="USD",
                account_currency_map=acc_curr,
                default_currency=DEFAULT_CURRENCY,
                include_accounts=None,  # ALL accounts
                manual_overrides_dict=manual,
                user_symbol_map=user_map,
                user_excluded_symbols=excluded,
                account_cash_mode_map=cash_mode,  # account_cash_mode_map from get_transaction_data
            )

            # Calculate TWR synchronously for ALL account
            overall_twr = 0.0
            min_date = df["Date"].min().date()
            if not df.empty:
                _, _, _, hist_status = calculate_historical_performance(
                    all_transactions_df_cleaned=df,
                    original_transactions_df_for_ignored=df,
                    ignored_indices_from_load=set(),
                    ignored_reasons_from_load={},
                    start_date=min_date,
                    end_date=today,
                    interval="1d",
                    benchmark_symbols_yf=[],
                    display_currency="USD",
                    account_currency_map=acc_curr,
                    default_currency=DEFAULT_CURRENCY,
                    use_raw_data_cache=True,
                    num_processes=None,
                    include_accounts=None,
                    worker_signals=None,
                    user_symbol_map=user_map,
                    manual_overrides_dict=manual,
                    user_excluded_symbols=excluded,
                    original_csv_file_path=path,
                    account_cash_mode_map=cash_mode,  # account_cash_mode_map
                    calc_method=None,  # Use configured HISTORICAL_CALC_METHOD
                )
                if "|||TWR_FACTOR:" in hist_status:
                    try:
                        twr_part = hist_status.split("|||TWR_FACTOR:")[1].strip()
                        if twr_part != "NaN":
                            overall_twr = float(twr_part)
                    except (ValueError, IndexError) as e:
                        logging.debug(f"TWR factor parse error: {e}")

            # Note: For simplicity and performance, we only pre-calculate TWR for the overall portfolio right now.
            # We can calculate for individual accounts if needed.

            # Store in portfolio_snapshots table
            user_data_dir = os.path.join(
                config.get_app_data_dir(), config.USERS_DIR, current_user.username
            )
            db_path = os.path.join(user_data_dir, config.PORTFOLIO_DB_FILENAME)

            conn = get_db_connection(db_path, use_cache=False)
            if not conn:
                logging.error(
                    f"Failed to connect to user database for precalculation: {db_path}"
                )
                return

            def sf(val):
                if val is None:
                    return 0.0
                try:
                    import math

                    return 0.0 if math.isnan(float(val)) else float(val)
                except (TypeError, ValueError):
                    return 0.0

            try:
                # Use connection as context manager so any failure rolls back atomically.
                with conn:
                    rows = []
                    if overall_metrics:
                        rows.append(
                            (
                                today.isoformat(),
                                "ALL",
                                sf(overall_metrics.get("market_value")),
                                sf(overall_metrics.get("total_buy_cost")),
                                sf(overall_metrics.get("total_gain")),
                                sf(overall_metrics.get("total_return_pct")),
                                sf(overall_twr),
                                sf(overall_metrics.get("portfolio_mwr")),
                                datetime.now().isoformat(),
                            )
                        )
                    if account_metrics:
                        for acc, acc_data in account_metrics.items():
                            rows.append(
                                (
                                    today.isoformat(),
                                    acc,
                                    sf(acc_data.get("total_market_value_display")),
                                    sf(acc_data.get("total_buy_cost_display")),
                                    sf(acc_data.get("total_gain_display")),
                                    sf(acc_data.get("total_return_pct")),
                                    sf(acc_data.get("twr", 0.0)),
                                    sf(acc_data.get("mwr")),
                                    datetime.now().isoformat(),
                                )
                            )
                    sql_store.replace_portfolio_snapshots(conn, today.isoformat(), rows)
            finally:
                conn.close()
            logging.info(
                f"Finished background metric pre-calculation for user {current_user.username}"
            )
        except Exception as e:
            logging.error(
                f"Error in background metric pre-calculation: {e}", exc_info=True
            )
        finally:
            _PRECALC_IN_FLIGHT.discard(current_user.username)

    _PRECALC_POOL.submit(run_precalc)


async def warm_summary_caches(max_users: int = 2) -> None:
    """Pre-compute the heavy dashboard/performance queries for recent users.

    Runs once from the server lifespan so the first page loads after a
    restart don't pay the cold-cache cost (transaction load, price fetches,
    full portfolio math). Covers the summary plus the Performance tab's
    1y history (with the user's saved benchmarks) and periodic returns,
    which otherwise leave its charts empty for ~30s. "Most recently active"
    is judged by portfolio.db mtime. Even after the summary cache's TTL
    window expires, the underlying transaction/FIFO/market-data caches stay
    warm, so later requests remain far cheaper than a true cold start.
    Disable with INVESTA_WARM_CACHE=0.
    """
    if os.getenv("INVESTA_WARM_CACHE", "1") == "0":
        return
    from server.dependencies import get_transaction_data

    app_dir = config.get_app_data_dir()
    users_root = os.path.join(app_dir, config.USERS_DIR)
    global_db_path = os.path.join(app_dir, config.DB_DIR, config.GLOBAL_DB_FILENAME)
    try:
        candidates = sorted(
            (
                (os.path.getmtime(db_path), name)
                for name in os.listdir(users_root)
                if os.path.isfile(
                    db_path := os.path.join(
                        users_root, name, config.PORTFOLIO_DB_FILENAME
                    )
                )
            ),
            reverse=True,
        )
    except OSError as e:
        logging.warning(f"Summary warm-up skipped: cannot list users dir: {e}")
        return

    for _, username in candidates[:max_users]:
        try:
            conn = get_db_connection(global_db_path, use_cache=False)
            if not conn:
                return
            try:
                row = sql_store.user_record(conn, username)
            finally:
                conn.close()
            if not row or not row[2]:
                continue
            user = User(
                id=row[0],
                username=row[1],
                is_active=True,
                created_at=row[3],
                alias=row[4],
            )

            data = await run_in_threadpool(get_transaction_data, user)
            if data[0].empty:
                continue
            gui_config = get_config_manager(user).gui_config
            currency = gui_config.get("display_currency", "USD")
            benchmarks = gui_config.get(
                "benchmarks", ["S&P 500", "Dow Jones", "NASDAQ"]
            )
            t0 = time.perf_counter()
            await _calculate_portfolio_summary_internal(
                currency=currency,
                include_accounts=None,
                show_closed_positions=True,
                data=data,
                current_user=user,
                wait_for_completion=True,
            )
            # Performance tab queries, called exactly as the frontend does so
            # the warmed cache entries match the real request keys. Imported
            # here: routes.portfolio imports this module at load time.
            from server.routes.portfolio import get_asset_change, get_history

            await get_history(
                currency=currency,
                accounts=None,
                period="1y",
                benchmarks=benchmarks,
                interval="1d",
                from_date=None,
                to_date=None,
                force=False,
                data=data,
                current_user=user,
            )
            await get_asset_change(
                currency=currency, accounts=None, benchmarks=benchmarks, data=data
            )
            logging.info(
                f"Warmed summary/history/returns caches for {username} ({currency}) in {time.perf_counter() - t0:.1f}s"
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            logging.exception(f"Summary warm-up failed for {username}")


async def _get_historical_performance_cached(
    df: pd.DataFrame,
    manual_overrides_dict: Dict,
    user_symbol_map: Dict,
    user_excluded_symbols: set,
    account_currency_map: Dict,
    original_csv_file_path: Optional[str],
    start_date: date,
    end_date: date,
    interval: str,
    benchmark_symbols_yf: List[str],
    display_currency: str,
    include_accounts: Optional[List[str]],
    account_cash_mode_map: Dict[str, str],  # NEW
    db_mtime: float,
    force: bool = False,
    wait_timeout: float | None = None,
) -> Tuple[pd.DataFrame, Dict, Dict, str]:
    """
    Wrapper for calculate_historical_performance that uses a shared in-memory
    stale-while-revalidate cache: a rolled-over freshness window serves the
    previous result instantly and refreshes in the background, while concurrent
    callers coalesce onto one computation (prevents the thundering-herd effect).

    `force` skips the in-memory SWR entry, so the golden gate (two runs on the
    same day) is never handed the same frame twice.

    The on-disk daily-results feather is not used on this path at all. Its key
    is built from the transactions, the dates and the display settings, with no
    component of the market data the series is computed from, so a rate or a bar
    corrected in the archive today stayed invisible until `end_date` rolled the
    key tomorrow: it is how a 999.0 exchange rate produced a bit-identical
    portfolio value, and how the summary's YTD read 7.2543% against a fresh
    7.2641% on 10 Nov 2026. The replay it saved costs ~0.13 s; the ~10 s of a
    history run is the price sync, which runs either way.
    """
    # Create a unique key for the request parameters and data state. Freshness is
    # tracked per entry by the SWR cache, so no time bucket goes in the key; a
    # transaction write changes db_mtime, which evicts via a new key.
    accounts_key = tuple(sorted(include_accounts)) if include_accounts else "ALL"
    benchmarks_key = tuple(sorted(benchmark_symbols_yf)) if benchmark_symbols_yf else ()

    # While a session is trading (pre-market, regular or after hours), refresh
    # intraday history every 60s to match live headline/summary polling; daily
    # history keeps the 5-minute window.
    is_intraday_interval = interval in {
        "1m",
        "2m",
        "5m",
        "15m",
        "30m",
        "60m",
        "90m",
        "1h",
    }
    if is_extended_session_open():
        # A window of months is not a live tape: its bars are half an hour or an
        # hour long, and every holding's is downloaded again.
        live_tape = is_intraday_interval and (end_date - start_date).days <= 40
        ttl_seconds = 60 if live_tape else (5 * 60)
    else:
        ttl_seconds = 60 * 60

    cache_key = (
        original_csv_file_path,
        display_currency,
        accounts_key,
        benchmarks_key,
        start_date,
        end_date,
        interval,
        db_mtime,
        CURRENT_HIST_VERSION,
        configuration_key(
            manual_overrides_dict,
            user_symbol_map,
            user_excluded_symbols,
            account_currency_map,
            account_cash_mode_map,
            _CACHE_REVISIONS.setdefault(original_csv_file_path, 0),
        ),
    )

    async def compute():
        logging.info(
            f"Calculating historical performance (SWR) for key {cache_key[:3]}..."
        )

        # Since calculate_historical_performance is CPU-bound, run in threadpool
        def run_calc():
            return calculate_historical_performance(
                all_transactions_df_cleaned=df,
                original_transactions_df_for_ignored=df,
                ignored_indices_from_load=set(),
                ignored_reasons_from_load={},
                start_date=start_date,
                end_date=end_date,
                interval=interval,
                benchmark_symbols_yf=benchmark_symbols_yf,
                display_currency=display_currency,
                account_currency_map=account_currency_map,
                default_currency=config.DEFAULT_CURRENCY,
                include_accounts=include_accounts,
                manual_overrides_dict=manual_overrides_dict,
                user_symbol_map=user_symbol_map,
                user_excluded_symbols=user_excluded_symbols,
                original_csv_file_path=original_csv_file_path,
                account_cash_mode_map=account_cash_mode_map,  # PASSING IT HERE
                # Never the on-disk daily-results cache: see
                # calculate_historical_performance.
                use_daily_results_cache=False,
            )

        return await run_in_threadpool(run_calc)

    if force:
        return await compute()

    return await _PORTFOLIO_HISTORY_CACHE.get_or_compute(
        cache_key, ttl_seconds, compute, wait_timeout=wait_timeout
    )


# Periods whose finer-stepped graph starts from the daily graph's own baseline.
_FINE_STEP_PERIODS = frozenset({"1m", "3m", "6m"})


def _fx_scale(
    currency: str,
    daily_fx: Optional[Dict[str, pd.DataFrame]],
    intraday_fx: Optional[Dict[str, pd.DataFrame]],
    close: pd.Timestamp,
) -> Optional[float]:
    """The rate in force at `close` over the daily table's rate for that day;
    1 in US dollars, None when either rate is missing."""
    code = currency.upper()
    if code == "USD":
        return 1.0

    def rate(tables: Optional[Dict[str, pd.DataFrame]], stamp: pd.Timestamp):
        for pair in (f"{code}=X", f"USD{code}=X"):
            table = (tables or {}).get(pair)
            if table is None or table.empty or "price" not in table.columns:
                continue
            quotes = table["price"].dropna()
            quotes.index = pd.to_datetime(quotes.index, utc=True)
            quotes = quotes.sort_index()
            quotes = quotes[quotes.index <= stamp]
            if not quotes.empty and quotes.iloc[-1] > 0:
                return float(quotes.iloc[-1])
        return None

    day = pd.Timestamp(close.tz_convert("America/New_York").date(), tz="UTC")
    # A bar is stamped with its start: the one begun at the close is later.
    at_close = rate(intraday_fx, close - pd.Timedelta(seconds=1))
    of_the_day = rate(daily_fx, day)
    return at_close / of_the_day if at_close and of_the_day else None


def _anchor_at_daily_close(
    bars: pd.DataFrame,
    daily: Optional[pd.DataFrame],
    session_day: date,
    close: pd.Timestamp,
    benchmarks: List[str],
    fx_scale: Optional[float] = 1.0,
) -> Optional[pd.DataFrame]:
    """The baseline row for an intraday frame: `session_day`'s official close.

    The last bar begun before the close misses the closing auction, so a graph
    anchored on it would disagree with the daily graph of the same period about
    every return it shows. This row carries the daily frame's figures for that
    day, with the accumulated gains restated on the bars' own scale. Returns
    None when either frame has nothing usable for the day.

    `fx_scale` is the exchange rate behind the last bar over the one behind the
    daily row, 1 in US dollars. Yahoo's daily rate is quoted near the start of
    the day (UTC), some twenty hours before a 16:00 New York close, and without
    the correction the graph would open with that day's currency move as a gain
    or a loss. When it is unknown the portfolio's figures stay the last bar's.
    """
    if daily is None or daily.empty:
        return None
    before = bars[bars.index < close]
    if before.empty:
        return None
    last_bar = before.iloc[-1]
    if before.index[-1].tz_convert("America/New_York").date() != session_day:
        return None

    stamps = pd.to_datetime(daily.index, utc=True).tz_convert("America/New_York")
    rows = daily[stamps.date == session_day]
    if rows.empty:
        return None
    row = rows.iloc[-1]

    def ratio(column: str) -> Optional[float]:
        official, seen = row.get(column), last_bar.get(column)
        if pd.isna(official) or pd.isna(seen) or official <= 0 or seen <= 0:
            return None
        return float(official) / float(seen)

    anchor = last_bar.copy()
    if fx_scale is not None:
        value_ratio = ratio("Portfolio Value")
        if value_ratio is None:
            return None
        value_ratio *= fx_scale
        prices = {f"{ticker} Price" for ticker in benchmarks}
        for column in bars.columns:
            if (
                column in daily.columns
                and column not in prices
                and not column.endswith("Accumulated Gain")
            ):
                money = column in ("Portfolio Value", "Portfolio Daily Gain")
                anchor[column] = row[column] * (fx_scale if money else 1.0)
        if fx_scale != 1.0 and "Absolute Gain ($)" in anchor:
            # The money put in was converted when it moved; only the value isn't.
            gain = row["Absolute Gain ($)"] + row["Portfolio Value"] * (fx_scale - 1)
            if row["Absolute Gain ($)"]:
                anchor["Absolute ROI (%)"] *= gain / row["Absolute Gain ($)"]
            anchor["Absolute Gain ($)"] = gain
        if "Portfolio Accumulated Gain" in bars.columns:
            anchor["Portfolio Accumulated Gain"] = (
                last_bar["Portfolio Accumulated Gain"] * value_ratio
            )
    for ticker in benchmarks:
        gain = f"{ticker} Accumulated Gain"
        price_ratio = ratio(f"{ticker} Price")
        if gain in bars.columns and price_ratio is not None:
            anchor[gain] = last_bar[gain] * price_ratio
            anchor[f"{ticker} Price"] = row[f"{ticker} Price"]
    return pd.DataFrame([anchor], index=pd.DatetimeIndex([close]))


def ytd_twr_return(daily_df: Optional[pd.DataFrame], today: date) -> Optional[float]:
    """Year-to-date time-weighted return, as a fraction, from a daily history.

    The TWR index at its newest point over its value at the last session of
    the previous market year; an account opened this year is measured from
    its first point. This is the figure the 2026 annual bar and the compounded
    monthly returns agree on, and the one `/risk_metrics` ("YTD Return") and
    the summary (`ytd_return`, in percent) both ship, so neither can drift
    from the other. None when the series is missing or unusable.
    """
    if daily_df is None or daily_df.empty:
        return None
    if "Portfolio Accumulated Gain" not in daily_df.columns:
        return None
    twr = daily_df["Portfolio Accumulated Gain"]
    index = daily_df.index
    if not pd.api.types.is_datetime64_any_dtype(index):
        index = pd.to_datetime(index)
    prior = twr[index.year < today.year]
    current = twr.iloc[-1]
    base = prior.iloc[-1] if not prior.empty else twr.iloc[0]
    if not base or not base > 0 or pd.isna(current):
        return None
    return float(current / base - 1.0)


def _previous_trading_day(d: date) -> date:
    """The last NYSE session strictly before ``d`` (falls back to the prior day)."""
    try:
        from utils_time import nyse_schedule

        schedule = nyse_schedule(d - timedelta(days=10), d - timedelta(days=1))
        if not schedule.empty:
            return schedule.index[-1].date()
    except Exception as e_cal:
        logging.warning(f"Could not resolve the previous trading day for {d}: {e_cal}")
    return d - timedelta(days=1)


def _filter_closed_positions(
    result: Dict[str, Any], show_closed_positions: bool
) -> Dict[str, Any]:
    """Filter out closed positions from a portfolio summary result if requested.

    The cache always stores results with show_closed_positions=True (BN-01).
    This helper applies the filter on cache retrieval when the caller requests
    show_closed_positions=False.
    """
    if show_closed_positions:
        return result

    sdf = result.get("summary_df")
    if sdf is None or (hasattr(sdf, "empty") and sdf.empty):
        return result

    from portfolio_logic import STOCK_QUANTITY_CLOSE_TOLERANCE

    # Only filter if the DataFrame has a Quantity column
    if hasattr(sdf, "columns") and "Quantity" in sdf.columns:
        mask = (
            (sdf["Quantity"].abs() >= STOCK_QUANTITY_CLOSE_TOLERANCE)
            | (sdf.get("is_total", False))
            | (sdf["Symbol"] == "Total")
        )
        filtered_result = result.copy()
        filtered_result["summary_df"] = sdf[mask].copy()
        return filtered_result

    return result


def compute_account_closure_state(
    include_accounts: Optional[List[str]],
    closure_dates: Dict[str, str],
    today_date: date,
) -> Tuple[List[str], bool]:
    """Given a slice of accounts + the user's account_closure_dates map, return
    (closed_in_slice, all_selected_closed). `all_selected_closed` is True only
    when every account in `include_accounts` has a closure date <= today_date.

    Unparseable date strings are ignored (treated as open). An empty / None
    `include_accounts` (the all-accounts view) is never considered closed.
    """
    closed_in_slice: List[str] = []
    if not include_accounts:
        return closed_in_slice, False
    for acc in include_accounts:
        d_str = closure_dates.get(acc)
        if not d_str:
            continue
        try:
            closure_date = datetime.strptime(str(d_str), "%Y-%m-%d").date()
        except (ValueError, TypeError):
            continue
        if closure_date <= today_date:
            closed_in_slice.append(acc)
    all_selected_closed = bool(closed_in_slice) and len(closed_in_slice) == len(
        include_accounts
    )
    return closed_in_slice, all_selected_closed


async def _compute_raw_summary(
    currency: str,
    include_accounts: Optional[List[str]],
    data: tuple,
    account_interest_rates: dict,
    interest_free_thresholds: dict,
    wait_for_completion: bool = False,
):
    """Run (and cache) the heavy calculate_portfolio_summary.

    Returns ``(overall_summary_metrics, summary_df, holdings_dict,
    account_level_metrics)``. The result is cached in ``_RAW_CALC_CACHE`` and
    shared between ``/summary`` and ``/summary/headline`` so the expensive math
    runs at most once per cache window. Always computes with
    ``show_closed_positions=True`` so a single cache entry serves both views.
    """
    (
        df,
        manual_overrides,
        user_symbol_map,
        user_excluded_symbols,
        account_currency_map,
        account_cash_mode_map,
        db_path,
        db_mtime,
    ) = data

    accounts_key = tuple(sorted(include_accounts)) if include_accounts else "ALL"
    # Freshness is tracked by SWRCache, so the key carries no time bucket; a
    # transaction write changes db_mtime, which evicts via a new key. One
    # minute while quotes move (04:00-20:00 New York time, pre-market and
    # after-hours included), five once they cannot.
    cache_ttl_seconds = 60 if is_extended_session_open() else 300
    raw_key = (
        currency,
        accounts_key,
        db_path,
        db_mtime,
        configuration_key(
            data[1:6],
            account_interest_rates,
            interest_free_thresholds,
            _CACHE_REVISIONS.setdefault(db_path, 0),
        ),
    )

    async def compute():
        logging.info("Calculating raw summary (SWR).")
        mdp = get_mdp()

        # Offload heavy synchronous calculation to threadpool
        from fastapi.concurrency import run_in_threadpool

        def run_calc():
            return calculate_portfolio_summary(
                all_transactions_df_cleaned=df,
                original_transactions_df_for_ignored=df,
                ignored_indices_from_load=set(),
                ignored_reasons_from_load={},
                fmp_api_key=getattr(config, "FMP_API_KEY", None),
                display_currency=currency,
                show_closed_positions=True,  # ALWAYS compute all for cache sharing (BN-01)
                manual_overrides_dict=manual_overrides,
                user_symbol_map=user_symbol_map,
                user_excluded_symbols=user_excluded_symbols,
                include_accounts=include_accounts,
                account_currency_map=account_currency_map,
                default_currency=config.DEFAULT_CURRENCY,
                market_provider=mdp,
                account_interest_rates=account_interest_rates,
                interest_free_thresholds=interest_free_thresholds,
                account_cash_mode_map=account_cash_mode_map,
                db_mtime=db_mtime,  # BN-08: pass db_mtime for FIFO cache
            )

        try:
            (
                overall_summary_metrics,
                summary_df,
                holdings_dict,
                account_level_metrics,
                _,
                _,
                _,
            ) = await run_in_threadpool(run_calc)
        except Exception as e_calc:
            logging.error(
                f"Error in calculate_portfolio_summary: {e_calc}", exc_info=True
            )
            raise HTTPException(
                status_code=500, detail="Failed to calculate portfolio summary"
            )

        return (
            overall_summary_metrics,
            summary_df,
            holdings_dict,
            account_level_metrics,
        )

    try:
        return await _RAW_CALC_CACHE.get_or_compute(
            raw_key,
            cache_ttl_seconds,
            compute,
            wait_timeout=None if wait_for_completion else _RAW_SUMMARY_WAIT_SECONDS,
        )
    except ComputationPending:
        raise HTTPException(
            status_code=503,
            detail="Portfolio calculation is still running. Please retry shortly.",
            headers={"Retry-After": "2"},
        ) from None


async def _calculate_portfolio_summary_internal(
    currency: str = "USD",
    include_accounts: Optional[List[str]] = None,
    show_closed_positions: bool = True,
    data: tuple = None,
    current_user: User = None,
    wait_for_completion: bool = False,
) -> Dict[str, Any]:
    """Internal helper to calculate portfolio summary data."""
    (
        df,
        manual_overrides,
        user_symbol_map,
        user_excluded_symbols,
        account_currency_map,
        account_cash_mode_map,
        db_path,
        db_mtime,
    ) = data

    if df.empty:
        return {"metrics": {}, "rows": []}

    # Extract interest settings - RELOAD FRESH TO AVOID STALE CACHE
    # Extract interest settings - RELOAD FRESH TO AVOID STALE CACHE
    if current_user:
        config_manager = get_config_manager(current_user)
    else:
        # Fallback if no user passed (should not happen in protected routes)
        # We rely on default behavior of get_config_manager ONLY if called via dependency injection context which is not here.
        # So we must raise error or handle it.
        # But wait, get_config_manager default IS Depends(get_current_user).
        # We cannot call it without arguments here.
        logging.error("Missing current_user in _calculate_portfolio_summary_internal")
        # Attempt to recover or fail?
        # Let's try to get it from data if possible? No.
        # We will assume callers always pass it. But for safety, we return empty config if missing.
        account_interest_rates = {}
        interest_free_thresholds = {}
        config_manager = None

    if config_manager:
        config_manager.load_manual_overrides()
        account_interest_rates = config_manager.manual_overrides.get(
            "account_interest_rates", {}
        )
        interest_free_thresholds = config_manager.manual_overrides.get(
            "interest_free_thresholds", {}
        )

    # --- Caching Logic ---
    # Create a unique key for this request configuration + data state
    accounts_key = tuple(sorted(include_accounts)) if include_accounts else "ALL"

    # PERF FIX (BN-03): Adaptive cache TTL — 60s while quotes move (the regular
    # session plus pre-market and after-hours), 300s once they cannot.
    # The previous 5-second bucket caused near-constant recalculation, even though the
    # frontend only refetches every 60s (market open) or 5min (staleTime).
    # Cache invalidation on data changes is handled by db_mtime in the key.
    cache_ttl_seconds = 60 if is_extended_session_open() else 300
    time_key = int(time.time() / cache_ttl_seconds)

    cache_key = (
        currency,
        accounts_key,
        db_path,
        db_mtime,
        time_key,
        configuration_key(
            data[1:6],
            account_interest_rates,
            interest_free_thresholds,
            config_manager.gui_config.get("account_closure_dates", {})
            if config_manager
            else {},
            _CACHE_REVISIONS.setdefault(db_path, 0),
        ),
    )

    cached = _lru_get(_PORTFOLIO_SUMMARY_CACHE, cache_key)
    if cached is not None and not cached.get("_history_pending", False):
        logging.info(f"Using cached portfolio summary for key: {cache_key[:3]}...")
        raw_key = (
            currency,
            accounts_key,
            db_path,
            db_mtime,
            configuration_key(
                data[1:6],
                account_interest_rates,
                interest_free_thresholds,
                _CACHE_REVISIONS.setdefault(db_path, 0),
            ),
        )
        current_freshness = _RAW_CALC_CACHE.freshness(raw_key)
        if current_freshness["calculated_at"] is not None and current_freshness[
            "calculated_at"
        ] == (cached.get("freshness") or {}).get("calculated_at"):
            return _filter_closed_positions(
                {**cached, "freshness": current_freshness}, show_closed_positions
            )

    logging.info(f"Summary Cache Miss. Time key: {time_key}")

    # Heavy portfolio math — shared with /summary/headline via _RAW_CALC_CACHE so
    # it runs at most once per cache window.
    (
        overall_summary_metrics,
        summary_df,
        holdings_dict,
        account_level_metrics,
    ) = await _compute_raw_summary(
        currency=currency,
        include_accounts=include_accounts,
        data=data,
        account_interest_rates=account_interest_rates,
        interest_free_thresholds=interest_free_thresholds,
        wait_for_completion=wait_for_completion,
    )
    # Copy before we enrich with TWR/dividend fields so the shared raw cache
    # entry stays a clean calculate_portfolio_summary output.
    if overall_summary_metrics is not None:
        overall_summary_metrics = dict(overall_summary_metrics)

    # --- Closed-account gating ---
    # If every account in `include_accounts` has a closure date on or before today,
    # rate-of-return metrics (TWR / IRR / yields) are unreliable due to residual
    # dividends arriving on a near-zero capital base. Skip TWR computation and gate
    # the affected response fields to None. Absolute-dollar metrics stay populated.
    closure_dates_map: Dict[str, str] = {}
    if config_manager:
        closure_dates_map = (
            config_manager.gui_config.get("account_closure_dates", {}) or {}
        )
    closed_accounts_in_slice, all_selected_closed = compute_account_closure_state(
        include_accounts, closure_dates_map, get_est_today()
    )

    # --- Calculate Annualized TWR and include in metrics ---
    # FIX: Always use live computation via _get_historical_performance_cached.
    # Previously, this used pre-calculated snapshots from portfolio_snapshots table
    # for "ALL" and single-account views. However, those snapshots were computed with
    # calc_method="STANDARD" (old worker path), while the performance graph uses
    # "numba_chrono" (from config). This caused a TWR mismatch between the dashboard
    # card and the performance graph. The live computation uses the same engine as the
    # graph and is already cached in-memory, so it's fast after first load.
    annualized_twr = None
    cumulative_twr = None
    ytd_return = None
    history_pending = False
    if not df.empty and not all_selected_closed:
        try:
            df_for_twr = df
            if include_accounts:
                df_for_twr = df[df["Account"].isin(include_accounts)]
            if not df_for_twr.empty:
                hist_min_date = df_for_twr["Date"].min().date()
                hist_end_date = get_est_today()
                (
                    hist_daily_df,
                    _,
                    _,
                    hist_status,
                ) = await _get_historical_performance_cached(
                    df=df,
                    manual_overrides_dict=manual_overrides,
                    user_symbol_map=user_symbol_map,
                    user_excluded_symbols=user_excluded_symbols,
                    account_currency_map=account_currency_map,
                    original_csv_file_path=db_path,
                    start_date=hist_min_date,
                    end_date=hist_end_date,
                    interval="1d",
                    benchmark_symbols_yf=[],
                    display_currency=currency,
                    include_accounts=include_accounts,
                    account_cash_mode_map=account_cash_mode_map,
                    db_mtime=db_mtime,
                    wait_timeout=_SUMMARY_HISTORY_WAIT_SECONDS,
                )
                final_twr_factor = None
                if "|||TWR_FACTOR:" in hist_status:
                    twr_part = hist_status.split("|||TWR_FACTOR:")[1].strip()
                    if twr_part.upper() != "NAN":
                        try:
                            final_twr_factor = float(twr_part)
                        except ValueError:
                            final_twr_factor = None
                ytd_return = ytd_twr_return(hist_daily_df, hist_end_date)
                if final_twr_factor is not None and final_twr_factor > 0:
                    days = (hist_end_date - hist_min_date).days
                    cumulative_twr = (final_twr_factor - 1) * 100.0
                    if days > 0:
                        annualized_factor = final_twr_factor ** (365.25 / days)
                        annualized_twr = (annualized_factor - 1) * 100.0
                    logging.info(
                        f"Summary Metrics: Live TWR computed for {len(include_accounts) if include_accounts else 'ALL'} accounts: factor={final_twr_factor:.4f}"
                    )
        except ComputationPending:
            history_pending = True
        except Exception as e_live_twr:
            logging.warning(f"Live-TWR computation failed: {e_live_twr}")

    if overall_summary_metrics:
        overall_summary_metrics["annualized_twr"] = annualized_twr
        overall_summary_metrics["cumulative_twr"] = cumulative_twr
        overall_summary_metrics["ytd_return"] = (
            ytd_return * 100.0 if ytd_return is not None else None
        )

        if not all_selected_closed:
            # --- NEW: Calculate Historical Dividend Metrics ---
            # Similar to TWR, these are based on total history (since inception)
            total_dividends = overall_summary_metrics.get("dividends", 0.0)
            total_buy_cost = overall_summary_metrics.get("total_buy_cost", 0.0)

            # We need 'days' since inception for the annualized calculation.
            # Recalculate 'days' if not already in scope from one of the TWR branches.
            days_since_inception = 0
            try:
                df_for_days = df
                if include_accounts:
                    df_for_days = df[df["Account"].isin(include_accounts)]
                if not df_for_days.empty:
                    min_date_val = df_for_days["Date"].min().date()
                    days_since_inception = (get_est_today() - min_date_val).days
            except Exception:
                pass

            if abs(total_buy_cost) > 1e-9:
                # 1. Cumulative Historical Dividend Return % (Yield on Cost)
                div_cum = (total_dividends / total_buy_cost) * 100.0
                overall_summary_metrics["dividend_return_cumulative"] = div_cum

                # 2. Annualized Historical Dividend Return %
                if days_since_inception > 0:
                    # Geometric annualization: (1 + total_div/total_cost)^(365.25/days) - 1
                    div_factor = 1.0 + (total_dividends / total_buy_cost)
                    if div_factor > 0:
                        annual_div_factor = div_factor ** (
                            365.25 / days_since_inception
                        )
                        overall_summary_metrics["dividend_return_annualized"] = (
                            annual_div_factor - 1
                        ) * 100.0
            # --- END NEW ---

        # Gate all rate-of-return metrics for closed-account slices. Absolute-dollar
        # metrics (cash balance, realized gain, dividends, fees, taxes, ...) keep
        # their historical values.
        if all_selected_closed:
            for key in (
                "annualized_twr",
                "cumulative_twr",
                "portfolio_mwr",
                "ytd_return",
                "dividend_return_cumulative",
                "dividend_return_annualized",
                "total_return_pct",
            ):
                overall_summary_metrics[key] = None

        overall_summary_metrics["all_selected_closed"] = all_selected_closed
        overall_summary_metrics["closed_accounts"] = closed_accounts_in_slice

        # Base calculator now correctly includes cash interest (due to fresh config load).
        # We verified 'est_annual_income_display' matches user expectations (~$5237).
        pass

        logging.info(
            f"Summary calculated. Total Value: {overall_summary_metrics.get('market_value')}, Day Change: {overall_summary_metrics.get('day_change_display')}"
        )
    else:
        logging.error("Summary calculation returned None metrics")

    raw_key = (
        currency,
        accounts_key,
        db_path,
        db_mtime,
        configuration_key(
            data[1:6],
            account_interest_rates,
            interest_free_thresholds,
            _CACHE_REVISIONS.setdefault(db_path, 0),
        ),
    )
    freshness = _RAW_CALC_CACHE.freshness(raw_key)
    freshness["refreshing"] = freshness["refreshing"] or history_pending
    result = {
        "_history_pending": history_pending,
        "freshness": freshness,
        "metrics": overall_summary_metrics,
        "summary_df": summary_df,
        "holdings_dict": holdings_dict,
        "account_metrics": account_level_metrics,
    }

    _lru_put(_PORTFOLIO_SUMMARY_CACHE, cache_key, result)

    return _filter_closed_positions(result, show_closed_positions)


async def _calculate_historical_performance_internal(
    currency: str,
    period: str,
    accounts: Optional[List[str]],
    benchmarks: List[str],
    data: tuple,
    return_df: bool = False,
    interval: str = "1d",
    from_date_str: Optional[str] = None,
    to_date_str: Optional[str] = None,
    force: bool = False,
    end_date_cap: Optional[date] = None,
):
    (
        df,
        manual_overrides,
        user_symbol_map,
        user_excluded_symbols,
        account_currency_map,
        account_cash_mode_map,
        original_csv_path,
        _,
    ) = data

    if df.empty:
        return pd.DataFrame() if return_df else []

    # Determine date range
    from_date_custom = None
    to_date_custom = None
    if from_date_str:
        try:
            from_date_custom = datetime.strptime(from_date_str, "%Y-%m-%d").date()
        except Exception:
            logging.warning(f"Invalid from_date_str: {from_date_str}")
    if to_date_str:
        try:
            to_date_custom = datetime.strptime(to_date_str, "%Y-%m-%d").date()
        except Exception:
            logging.warning(f"Invalid to_date_str: {to_date_str}")

    # If to_date (custom) is not provided:
    # 1. For "1d" view (Intraday): Use get_chart_session_date(): today from
    #    04:00 New York time, when the pre-market opens, else the session that
    #    just ended. The axis runs 04:00-20:00 (see utils_time.session_window).
    # 2. For other views (1m, 1y, etc): Use get_est_today().
    #    This ensures "Today" is included as the last data point, capturing international markets (SET)
    #    that may have already closed/traded, matching the Summary Card total.
    from utils_time import is_tradable_day, nyse_schedule

    # UNIFIED: Use get_est_today() + 1 day as the exclusive end_date for all relative periods.
    # This ensures yfinance includes today's data (if available) and the graph isn't truncated.
    if to_date_custom:
        end_date = to_date_custom
    else:
        end_date = get_est_today() + timedelta(days=1)

    # When every selected account is closed, the caller passes end_date_cap so the
    # graph ends at the closure date instead of trailing flat to today.
    if end_date_cap is not None:
        cap_exclusive = end_date_cap + timedelta(days=1)
        if end_date > cap_exclusive:
            end_date = cap_exclusive
        if to_date_custom and to_date_custom > cap_exclusive:
            to_date_custom = cap_exclusive

    # Calculate start_date based on period (legacy logic still valid, relative to end_date)
    if period == "custom" and from_date_custom:
        start_date = from_date_custom
    elif period == "1d":
        if to_date_custom:
            start_date = to_date_custom
            end_date = to_date_custom + timedelta(days=1)
        else:
            # 1D View strictly bounds to the single chart session: today from
            # 04:00 New York time (pre-market included), else the last trading
            # day (a weekend, a holiday, or 20:00-04:00 shows the session that
            # just ended). end_date is start_date + 1 day (exclusive).
            start_date = get_chart_session_date()
            end_date = start_date + timedelta(days=1)
    elif period == "5d" or period == "7d":
        start_date = end_date - timedelta(days=7)
    elif period == "mtd":
        # The market month so far. Not "1m": thirty days back from the 31st
        # does not reach the 1st.
        start_date = (end_date - timedelta(days=1)).replace(day=1)
    elif period == "1m":
        start_date = end_date - timedelta(days=30)
    elif period == "3m":
        start_date = end_date - timedelta(days=90)
    elif period == "6m":
        start_date = end_date - timedelta(days=180)
    elif period == "1y":
        start_date = end_date - timedelta(days=365)
    elif period == "3y":
        start_date = end_date - timedelta(days=365 * 3)
    elif period == "5y":
        start_date = end_date - timedelta(days=365 * 5)
    elif period == "10y":
        start_date = end_date - timedelta(days=365 * 10)
    elif period == "ytd":
        start_date = date(end_date.year, 1, 1)
    elif period == "all":
        start_date = df["Date"].min().date()
    else:
        start_date = end_date - timedelta(days=365)

    # --- NEW: CLAMP START DATE TO ACCOUNT HISTORY ---
    # If specific accounts are selected, or even for "All" view,
    # we want the graph to start where the data actually begins for those accounts,
    # rather than showing a long flat line from the global portfolio inception (2002).
    if not df.empty and "Date" in df.columns:
        earliest_dt = None
        earliest_dt = None
        if accounts and "Account" in df.columns:
            unique_accts = df["Account"].unique()
            logging.info(
                f"DEBUG_CLAMP: Received accounts={accounts}. Available in DF: {unique_accts}"
            )

            # Find earliest date relevant to selected accounts
            mask = df["Account"].isin(accounts)
            if mask.any():
                earliest_dt = df.loc[mask, "Date"].min().date()
                logging.info(f"DEBUG_CLAMP: Match found. Earliest date: {earliest_dt}")
            else:
                logging.info(
                    "DEBUG_CLAMP: No transactions found for selected accounts."
                )

        # Fallback: if no specific accounts or filtering failed, use global min

        # Fallback: if no specific accounts or filtering failed, use global min
        if earliest_dt is None and period == "all":
            earliest_dt = df["Date"].min().date()

        # Apply clamp: If requested start_date (e.g. 5Y ago) is before
        # the account actually existed, shift to inception.
        logging.info(
            f"DEBUG_CLAMP: Accounts={accounts}, Period={period}, RequestStart={start_date}, EarliestDT={earliest_dt}"
        )
        if earliest_dt and start_date < earliest_dt:
            start_date = earliest_dt
            logging.info(f"DEBUG_CLAMP: Clamped start_date to {start_date}")
        else:
            logging.info("DEBUG_CLAMP: No clamping applied.")

    # --- NEW: BASELINE BUFFERING ($t_{-1}$) ---
    # Store the intended display start date before we buffer it for calculations
    display_start_date = start_date

    # To support "Change relative to previous point", we expand the requested start_date
    # back by one interval. This ensures the backend has the baseline point available
    # for normalization and the chart can render the performance during the first day.
    # --- CHANGE: Always calculate full history for Daily/Weekly/Monthly ---
    # To ensures the portfolio state (cash, cost basis) is correctly built up from the beginning,
    # we force the CALCULATION start date to be the earliest transaction date.
    # The graph will be sliced back to the 'display_start_date' for the UI at the end.
    is_intraday = interval in ["1m", "2m", "5m", "15m", "30m", "60m", "90m", "1h"]

    if not is_intraday:
        if not df.empty and "Date" in df.columns:
            # Force calculation from inception
            start_date = df["Date"].min().date()
    elif period != "all":
        # For intraday, we still buffer by a small amount (one session)
        # because calculating intraday from inception would be too heavy/impossible.
        # Step back a *trading* day rather than a calendar one: a Monday's
        # "yesterday" is a Sunday, which has no session to close at, and the 1D
        # graph would anchor on a day the market never opened.
        start_date = _previous_trading_day(start_date)

    # --- END BASELINE BUFFERING ---

    # Call calculation logic
    # Revert to daily interval for ALL periods to prevent repeating dates in graph
    # --- MODIFIED: Use provided interval or default ---
    # Force "D" for "all" period to match Desktop App (main_gui.py) logic exactly
    # This ensures they share the exact same cache file (which is known to be clean).
    # --- MAPPING: Convert benchmark display names to YF tickers ---
    ticker_to_name = {}
    if benchmarks:
        mapped_benchmarks = []
        # Create a lowercase mapping for case-insensitive lookup
        bm_mapping_lower = {k.lower(): v for k, v in BENCHMARK_MAPPING.items()}
        yf_map_lower = {k.lower(): v for k, v in YFINANCE_INDEX_TICKER_MAP.items()}

        for b in benchmarks:
            b_lower = b.lower()
            # Check full names (from UI) first
            if b_lower in bm_mapping_lower:
                ticker = bm_mapping_lower[b_lower]
                mapped_benchmarks.append(ticker)
                ticker_to_name[ticker] = b
            # Check short codes (legacy)
            elif b_lower in yf_map_lower:
                ticker = yf_map_lower[b_lower]
                mapped_benchmarks.append(ticker)
                ticker_to_name[ticker] = b
            else:
                # If already a ticker or unknown, keep as is
                mapped_benchmarks.append(b)
        benchmarks = mapped_benchmarks

    logging.info(
        f"API History: Mapped benchmarks: {benchmarks}. TickerToName: {ticker_to_name}"
    )

    logging.info(
        f"API History: Fetching period='{period}', interval='{interval}', start={start_date}, end={end_date}, benchmarks={benchmarks}"
    )

    calc_interval = "D" if period == "all" else interval

    async def history(first_day: date, step: str):
        return await _get_historical_performance_cached(
            df=df,
            manual_overrides_dict=manual_overrides,
            user_symbol_map=user_symbol_map,
            user_excluded_symbols=user_excluded_symbols,
            account_currency_map=account_currency_map,
            original_csv_file_path=original_csv_path,
            start_date=first_day,
            end_date=end_date,
            display_currency=currency,
            include_accounts=accounts,
            benchmark_symbols_yf=benchmarks,
            interval=step,
            account_cash_mode_map=account_cash_mode_map,
            db_mtime=data[7],  # db_mtime
            force=force,
        )

    # The daily graph of the same period, for the finer one's baseline. It is
    # the very entry a client's daily request fills, so it is normally cached.
    daily_twin: Optional[pd.DataFrame] = None
    daily_twin_fx: Optional[Dict[str, pd.DataFrame]] = None
    if is_intraday and period in _FINE_STEP_PERIODS:
        try:
            daily_twin, _, daily_twin_fx, _ = await history(
                df["Date"].min().date(), "1d"
            )
        except Exception as e_twin:
            logging.warning(f"API History: no daily baseline for {period}: {e_twin}")

    t_start = time.time()
    try:
        daily_df, _, historical_fx_yf, _ = await history(start_date, calc_interval)
        logging.info(
            f"API History: Calc returned daily_df with {len(daily_df)} rows. Columns: {list(daily_df.columns)}"
        )
        if not daily_df.empty:
            logging.info(f"API History: daily_df tail:\n{daily_df.tail(3).to_string()}")
    except Exception as e:
        logging.error(f"API Error in calculate_historical_performance: {e}")
        import traceback

        logging.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))

    logging.info(f"API: calculation complete in {time.time() - t_start:.2f}s.")

    if daily_df is None or daily_df.empty:
        return pd.DataFrame() if return_df else []

    # --- NEW: BASELINE FILTERING ---
    if daily_df is not None and not daily_df.empty:
        # --- FIX: Ensure Datetime Index ---
        # calculate_historical_performance might return a reset index with 'date' or 'Date' column
        if not isinstance(daily_df.index, pd.DatetimeIndex):
            logging.info(
                f"DEBUG_INDEX: Index is {type(daily_df.index)}. Columns: {daily_df.columns}"
            )
            if "Date" in daily_df.columns:
                daily_df = daily_df.set_index("Date")
                logging.info("DEBUG_INDEX: Set index to 'Date'")
            elif "date" in daily_df.columns:
                daily_df = daily_df.set_index("date")
                daily_df.index.name = "Date"  # Standardize name
                logging.info("DEBUG_INDEX: Set index to 'date'")
            else:
                logging.warning("DEBUG_INDEX: No Date/date column found to set index!")

        # Ensure UTC alignment for comparison and output
        daily_df.index = pd.to_datetime(daily_df.index, utc=True)

        # --- FIX: Handle filtered history (NaNs) ---
        # If calculating TWR for an account that didn't exist in 2002, values might be NaN.
        # Fill with 1.0 (baseline wealth) so graph isn't broken.
        if "Portfolio Accumulated Gain" in daily_df.columns:
            daily_df["Portfolio Accumulated Gain"] = daily_df[
                "Portfolio Accumulated Gain"
            ].fillna(1.0)

        # Ensure we only have ONE baseline point before the display_start_date.
        # This prevents plotting "previous period data" while keeping the anchor.
        # Modified: Apply this to "all" as well so it respects the clamped display_start_date
        if True:  # period != "all":
            try:
                # Use localized Timestamp for comparison
                ds_ts = pd.Timestamp(display_start_date, tz="UTC")

                if (period == "mtd" or period in _FINE_STEP_PERIODS) and is_intraday:
                    # The period starts from the last regular close before it, as
                    # its daily twin does. A bar is stamped with its start, so
                    # the close is the last bar begun before 16:00, and the one
                    # stamped 16:00 already holds the after-hours price.
                    prior = session_window(start_date)
                    if prior is not None:
                        close = pd.Timestamp(prior["regular_close"]).tz_convert("UTC")
                        first_day = pd.Timestamp(
                            display_start_date, tz="America/New_York"
                        )
                        anchor = _anchor_at_daily_close(
                            daily_df,
                            daily_twin,
                            start_date,
                            close,
                            benchmarks or [],
                            _fx_scale(currency, daily_twin_fx, historical_fx_yf, close),
                        )
                        if anchor is None:
                            anchor = daily_df[daily_df.index < close].iloc[-1:]
                            anchor.index = anchor.index.map(lambda _: close)
                        daily_df = pd.concat(
                            [anchor, daily_df[daily_df.index >= first_day]]
                        )

                df_before = daily_df[daily_df.index < ds_ts]
                df_display = daily_df[daily_df.index >= ds_ts]

                if not df_before.empty:
                    # Take only the LAST point before display_start_date as the baseline
                    baseline_point = df_before.iloc[[-1]]
                    daily_df = pd.concat([baseline_point, df_display])
                    logging.info(
                        f"API: Filtered baseline to 1 point at {baseline_point.index[0]}"
                    )
                else:
                    daily_df = df_display
            except Exception as e_filter:
                logging.error(f"API: Baseline filtering failed: {e_filter}")
    # --- END BASELINE FILTERING ---

    # --- NEW: NORMALIZATION (Re-base to 0% at baseline) ---
    # With full history calculation, the values at the start of a 1Y period might be 1.5 (50% gain).
    # We must normalize so the graph starts at 1.0 (0% gain).
    # We use iloc[0] (the baseline point t-1) as the reference.
    if (
        daily_df is not None and not daily_df.empty
    ):  # Modified: Always normalize, even for "all"
        try:
            # Standardized Baseline Search
            def get_robust_divisor(series):
                if series.empty:
                    return 1.0
                # Try first point
                v0 = series.iloc[0]
                if pd.notna(v0) and v0 != 0:
                    return v0
                # Search forward for first non-zero/non-nan
                valid_points = series[series.notna() & (series != 0)]
                if not valid_points.empty:
                    return valid_points.iloc[0]
                return 1.0

            # 1. Normalize Portfolio TWR
            if "Portfolio Accumulated Gain" in daily_df.columns:
                start_val = get_robust_divisor(daily_df["Portfolio Accumulated Gain"])
                if (
                    start_val != 1.0
                    or daily_df["Portfolio Accumulated Gain"].iloc[0] == 0
                ):
                    daily_df["Portfolio Accumulated Gain"] = (
                        daily_df["Portfolio Accumulated Gain"] / start_val
                    )

            # 2. Normalize Benchmarks
            if benchmarks:
                for b_ticker in benchmarks:
                    bm_col = f"{b_ticker} Accumulated Gain"
                    if bm_col in daily_df.columns:
                        bm_start_val = get_robust_divisor(daily_df[bm_col])
                        if bm_start_val != 1.0 or daily_df[bm_col].iloc[0] == 0:
                            daily_df[bm_col] = daily_df[bm_col] / bm_start_val
                    # Add logging for benchmark price series alignment and Tuesday data
                    bm_price_col = f"{b_ticker} Price"
                    if bm_price_col in daily_df.columns:
                        num_tuesday = (
                            daily_df.loc[
                                daily_df.index.date == date(2026, 1, 20), bm_price_col
                            ]
                            .notna()
                            .sum()
                        )
                        logging.info(
                            f"Benchmark {b_ticker}: Aligned. Tuesday points: {num_tuesday}"
                        )

        except Exception as e_norm:
            logging.error(f"API: Normalization failed: {e_norm}")
    # --- END NORMALIZATION ---

    if return_df:
        # Standardize for internal consumers (like portfolio health)
        df_ret = daily_df.copy()
        if "Portfolio Value" in df_ret.columns:
            df_ret = df_ret.rename(columns={"Portfolio Value": "value"})
        df_ret.index.name = "date"
        return df_ret.reset_index()

    # Format Result for Recharts
    # We need "date" (str), "value" (float), "twr" (float), and benchmarks

    result = []
    # daily_df index is Date

    ticker_to_name = {v: k for k, v in config.BENCHMARK_MAPPING.items()}

    # --- FX Rate series preparation ---
    fx_rate_series = None
    if currency and currency.upper() != "USD" and historical_fx_yf:
        curr_upper = currency.upper()
        if curr_upper == "THB":
            fx_pair = "USDTHB=X"
        else:
            fx_pair = f"{curr_upper}=X"
        if fx_pair in historical_fx_yf:
            fx_df = historical_fx_yf[fx_pair]
            # Handle both 'price' (new format) and 'Close' (old/direct format)
            rate_col = (
                "price"
                if "price" in fx_df.columns
                else (
                    "Close"
                    if "Close" in fx_df.columns
                    else ("Adj Close" if "Adj Close" in fx_df.columns else None)
                )
            )

            if not fx_df.empty and rate_col:
                # Ensure UTC alignment
                fx_idx = fx_df.index
                if not isinstance(fx_idx, pd.DatetimeIndex) or fx_idx.tz is None:
                    fx_idx = pd.to_datetime(fx_idx, utc=True)

                fx_df_proc = fx_df.copy()
                fx_df_proc.index = fx_idx

                # Reindex with forward fill to match portfolio timestamps
                fx_rate_series = fx_df_proc[rate_col].reindex(
                    daily_df.index, method="ffill"
                )

    # Debug logging for API filtering
    filtered_count = 0
    pre_market_count = 0
    post_market_count = 0
    total_input = len(daily_df)

    # ds_ts is used to identify baseline points
    ds_ts = pd.Timestamp(display_start_date, tz="UTC")

    # Each intraday day's session as (start, end) instants, filled on demand.
    session_windows: dict = {}

    # Pre-calculate tradable days for the range to optimize the loop
    # (Avoids calling cal.schedule thousands of times for intraday data)
    try:
        tradable_days = set(nyse_schedule(start_date, end_date).index.date)
    except Exception as e_cal:
        logging.warning(f"API: Failed to pre-calculate tradable days: {e_cal}")
        tradable_days = None

    for i, (dt, row) in enumerate(daily_df.iterrows()):
        # Ensure the FIRST point (the baseline t-1) is correctly identified.
        # It's only a baseline if it's before the intended display range.
        is_baseline = i == 0 and period != "all" and dt < ds_ts

        is_intraday_point = interval in INTRADAY_INTERVALS
        # An intraday bar belongs to its New York day: an after-hours bar at
        # 19:30 New York time is already the next day in UTC.
        point_day = dt.tz_convert("America/New_York").date() if is_intraday_point else dt.date()

        if not is_baseline:
            # Skip weekends and market holidays to avoid flat lines in graph
            if tradable_days is not None:
                if point_day not in tradable_days:
                    continue
            elif not is_tradable_day(point_day):
                continue
        # Trading-hours filter for intraday: the day's whole session, pre-market
        # (04:00) to the end of after hours (close + 4h; 17:00 on an early close),
        # so the line follows the extended-hours prices the headline already
        # uses. EXCEPTION: always allow the baseline point (i=0), the previous
        # regular close, which anchors 0%.
        if not is_baseline and is_intraday_point:
            window = session_windows.get(point_day)
            if window is None and point_day not in session_windows:
                window = _session_bounds(point_day)
                session_windows[point_day] = window
            if window is None:
                continue
            if dt < window[0]:
                pre_market_count += 1
                continue
            if dt > window[1]:
                post_market_count += 1
                continue
            filtered_count += 1

        # Handle NaN values
        val = row.get("Portfolio Value", 0.0)
        twr = row.get("Portfolio Accumulated Gain", 1.0)
        # Use simple 'drawdown' column if available (new logic), else fallback or use series
        # Note: 'drawdown' from portfolio_logic is already in percentage (e.g. -5.0)
        dd = row.get("drawdown", 0.0)

        # --- NEW: Money-weighted metrics ---
        abs_gain = row.get("Absolute Gain ($)", 0.0)
        abs_roi = row.get("Absolute ROI (%)", 0.0)
        cum_flow = row.get("Cumulative Net Flow", 0.0)

        item = {
            "date": dt.isoformat(),
            "is_baseline": is_baseline,
            "value": val if pd.notnull(val) else 0.0,
            "twr": (twr - 1) * 100
            if pd.notnull(twr)
            else 0.0,  # Convert to percentage change
            "drawdown": dd
            if pd.notnull(dd)
            else 0.0,  # Already percentage from portfolio_logic
            "abs_gain": float(abs_gain) if pd.notnull(abs_gain) else 0.0,
            "abs_roi": float(abs_roi) if pd.notnull(abs_roi) else 0.0,
            "cum_flow": float(cum_flow) if pd.notnull(cum_flow) else 0.0,
        }

        # Add FX Rate if available
        if fx_rate_series is not None:
            fx_val = fx_rate_series.get(dt)
            if pd.notnull(fx_val):
                item["fx_rate"] = float(fx_val)

        # Add benchmark data
        if benchmarks:
            for b_ticker in benchmarks:
                bm_col = f"{b_ticker} Accumulated Gain"
                if bm_col in daily_df.columns:
                    b_val = row.get(bm_col)
                    display_name = ticker_to_name.get(b_ticker, b_ticker)
                    item[display_name] = (b_val - 1) * 100 if pd.notnull(b_val) else 0.0

        result.append(item)

    logging.info(
        f"API History: Input {total_input} rows. Filtered: Pre={pre_market_count}, Post={post_market_count}. Output {len(result)} rows."
    )
    return clean_nans(result)

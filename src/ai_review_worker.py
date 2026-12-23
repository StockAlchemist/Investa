# -*- coding: utf-8 -*-
"""
-------------------------------------------------------------------------------
 Name:          ai_review_worker.py
 Purpose:       Standalone worker to generate AI stock reviews for S&P 500 and S&P 400 companies.
                Runs independently from the main app, checks cache, and handles rate limits.

 Usage:         Run from the 'src' directory or with 'src' in PYTHONPATH.
                python ai_review_worker.py

                With INVESTA_AI_REVIEW_PROVIDER=anthropic (or --provider
                anthropic) every ticker needing a review goes into one Claude
                Message Batches job (ai_review_batch.py) instead of one Gemini
                call every 15 s. --symbols/--once/--dry-run/--no-write help test
                it on a few tickers; see --help.

 Author:        Google Gemini

 Copyright:     (c) Investa Contributors 2026
 Licence:       MIT
 -------------------------------------------------------------------------------
"""

import argparse
import time
import logging
import os
import sys
import datetime
from typing import List, Optional, Union

# Ensure 'src' is in the python path if running from within src
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

# Import necessary modules
try:
    from market_data import get_shared_mdp
    from server.screener_service import get_sp500_tickers, get_sp400_tickers
    from server.ai_analyzer import generate_stock_review, review_is_current
    from server.gemini_models import BATCH_REVIEW_MODELS
    from server import ai_review_period
    from server.claude_reviews import review_provider
    from ai_review_batch import ReviewJob, run_claude_batch
    from ai_review_profiles import (
        ProfileFetcher,
        YahooUnavailable,
        has_fiscal_period,
    )
    from dotenv import load_dotenv
    from financial_ratios import (
        calculate_key_ratios_timeseries,
        get_comprehensive_intrinsic_value,
        load_price_history_for_multiples,
    )
    import sql_store
    from db_utils import (
        get_db_connection,
        get_global_screener_db_path,
        update_intrinsic_value_in_cache,
        update_ai_review_in_cache,
    )
except ImportError as e:
    print(
        f"CRITICAL: Failed to import modules. Make sure you are running with 'src' in PYTHONPATH. Error: {e}"
    )
    sys.exit(1)


# Background worker has no per-user context, so all reads/writes target the
# shared global screener DB directly. The accidental default
# ``data/db/portfolio.db`` returned by ``get_db_connection()`` with no args is
# not the right store — it isn't the file the API serves from and isn't kept
# in sync with anything else.
def _open_screener_conn():
    return get_db_connection(get_global_screener_db_path(), use_cache=False)


BATCH_DELAY_SECONDS = 15  # Increased to 15s to respect Gemini 3 Flash 5 RPM limit (60s / 5 = 12s + buffer)
USE_GROUNDING = True  # Toggle Google Search (True uses search, False disables it)
MAX_CONSECUTIVE_FAILURES = 5
QUOTA_RESET_HOUR = 15  # 3 PM local time


def exit_due_to_quota(target_hour=QUOTA_RESET_HOUR):
    """
    Exits the worker when the AI quota is full.
    """
    now = datetime.datetime.now()
    target_time = now.replace(hour=target_hour, minute=0, second=0, microsecond=0)

    if now >= target_time:
        target_time += datetime.timedelta(days=1)

    logging.error(
        f"Quota limit reached or excessive failures. Next reset at: {target_time.strftime('%Y-%m-%d %H:%M:%S')}"
    )
    logging.error("Exiting worker due to quota exhaustion.")
    sys.exit(1)


def review_status(
    symbol: str, fund_data: Optional[dict] = None, universe: str = "sp500"
) -> str:
    """Whether ``symbol`` needs a review in ``universe``: "current", "missing"
    or "stale" (written for an earlier fiscal period than ``fund_data``).

    Staleness is judged from the period recorded with the review itself
    (``ai_analyzer.review_is_current``) where it is known. The row's own
    ``last_fiscal_year_end`` / ``most_recent_quarter`` is only a fallback:
    every intrinsic-value and price refresh restamps it with the live period.
    """
    conn = _open_screener_conn()
    if not conn:
        return "missing"

    try:
        row = sql_store.cached_ai_review(conn, symbol, universe)
        conn.close()
    except Exception as e:
        logging.error(f"Error checking review existence for {symbol}: {e}")
        if conn:
            conn.close()
        return "missing"

    if not row:
        return "missing"
    summary_text = row[0] if row[0] else ""
    if not summary_text:
        return "missing"
    # --- FAILURE DETECTION ---
    if "error" in summary_text.lower() or len(summary_text) < 20:
        logging.warning(
            f"Invalidating cache for {symbol} ({universe}): AI Summary indicates failure or is too short."
        )
        return "missing"
    if not has_fiscal_period(fund_data):
        # A failed fetch says nothing about the review, so leave it alone.
        return "current"

    current = review_is_current(symbol, fund_data)
    if current is None:
        # Period not recorded: fall back to the row's own stamp.
        current = (row[1], row[2]) == (
            fund_data.get("lastFiscalYearEnd"),
            fund_data.get("mostRecentQuarter"),
        )
    if not current:
        logging.info(
            f"Invalidating cache for {symbol} ({universe}): the review predates the latest fiscal period (FY={fund_data.get('lastFiscalYearEnd')}, Q={fund_data.get('mostRecentQuarter')})."
        )
        return "stale"
    return "current"


def check_if_review_exists(
    symbol: str, fund_data: Optional[dict] = None, universe: str = "sp500"
) -> bool:
    """True when a review written for the current fiscal period exists."""
    return review_status(symbol, fund_data, universe) == "current"


def save_review_to_screener(
    symbol: str, review: dict, fund_data: dict, universe: str = "sp500"
):
    """
    Saves the generated AI review to the (global) screener cache with the specified universe.
    """
    try:
        update_ai_review_in_cache(symbol, review, info=fund_data, universe=universe)
        logging.info(
            f"Saved review to screener cache for {symbol} (universe='{universe}')."
        )
    except Exception as e:
        logging.error(f"Error saving review to screener for {symbol}: {e}")


def load_ratios(symbol: str, mdp):
    """Annual statements and the latest key ratios for ``symbol``.

    Returns ``((financials, balance_sheet, cashflow), ratios)``; ratios is {}
    when the statements are missing or the calculation fails.
    """
    yf_symbol = symbol
    financials_df = mdp.get_financials(yf_symbol, "annual")
    balance_sheet_df = mdp.get_balance_sheet(yf_symbol, "annual")
    cashflow_df = mdp.get_cashflow(yf_symbol, "annual")

    ratios = {}
    if (
        financials_df is not None
        and not financials_df.empty
        and balance_sheet_df is not None
        and not balance_sheet_df.empty
    ):
        try:
            ratios_df = calculate_key_ratios_timeseries(
                financials_df, balance_sheet_df, cashflow_df
            )
            if not ratios_df.empty:
                ratios = ratios_df.iloc[0].to_dict()
        except Exception as e:
            logging.warning(f"Ratio calculation failed for {symbol}: {e}")
    return (financials_df, balance_sheet_df, cashflow_df), ratios


def update_intrinsic_value(
    symbol: str, mdp, fund_data: dict, statements, universe: str
):
    """Compute the intrinsic value and store it in the screener cache."""
    yf_symbol = symbol
    financials_df, balance_sheet_df, cashflow_df = statements
    try:
        logging.info(f"Calculating intrinsic value for {symbol}...")
        iv_results = get_comprehensive_intrinsic_value(
            fund_data,
            financials_df,
            balance_sheet_df,
            cashflow_df,
            prices_df=load_price_history_for_multiples(mdp, yf_symbol),
        )

        # 6. Update Cache with Intrinsic Value
        update_intrinsic_value_in_cache(
            symbol,
            iv_results.get("average_intrinsic_value"),
            iv_results.get("margin_of_safety_pct"),
            fund_data.get("lastFiscalYearEnd"),
            fund_data.get("mostRecentQuarter"),
            info=fund_data,
            universe=universe,
        )
        logging.info(f"Updated intrinsic value cache for {symbol}.")
    except Exception as iv_e:
        logging.error(
            f"Failed to calculate/update intrinsic value for {symbol}: {iv_e}"
        )


def process_stock(
    symbol: str,
    mdp,
    fund_data: dict,
    universe: str = "sp500",
    known_stale: bool = False,
) -> Union[bool, str]:
    """
    Fetches data and generates review for a single stock.
    Returns True if successful (or skipped), False if failed, or the string
    "QUOTA_EXHAUSTED" when the AI quota is hit (handled by the caller).
    """
    try:
        logging.info(f"Processing {symbol} ({universe})...")

        # 2. Validate Fundamentals
        if not fund_data:
            logging.warning(f"Skipping {symbol}: No fundamental data found.")
            return True  # Treat as "done" so we don't retry endlessly

        # 3. Fetch Financials for Ratios AND Intrinsic Value
        statements, ratios = load_ratios(symbol, mdp)

        # 4. Generate AI review
        try:
            review = generate_stock_review(
                symbol,
                fund_data,
                ratios,
                use_search=USE_GROUNDING,
                models=BATCH_REVIEW_MODELS,
                known_stale=known_stale,
            )
        except Exception as e:
            logging.error(f"Failed to generate review for {symbol}: {e}")
            return False  # Indicate failure

        if "error" in review:
            logging.error(f"Failed to generate review for {symbol}: {review['error']}")
            if review["error"] == "QUOTA_EXHAUSTED":
                return "QUOTA_EXHAUSTED"
            return False

        logging.info(f"Successfully generated/retrieved review for {symbol}.")

        # 5-6. Intrinsic value into the screener cache
        update_intrinsic_value(symbol, mdp, fund_data, statements, universe)

        # 7. Save Review to Screener Table
        save_review_to_screener(symbol, review, fund_data, universe=universe)

        return True

    except Exception as e:
        logging.error(f"Exception processing {symbol}: {e}", exc_info=True)
        return False


def process_ticker_list(mdp, tickers: List[str], universe: str) -> int:
    """
    Processes a list of tickers for a given universe.
    Returns the number of stocks actually processed (generated reviews).
    """
    logging.info(
        f"Starting processing for universe: {universe} ({len(tickers)} tickers)"
    )

    if not tickers:
        logging.warning(f"No tickers provided for {universe}.")
        return 0

    processed_count = 0
    consecutive_failures = 0
    profiles = ProfileFetcher(mdp)

    for symbol in tickers:
        try:
            # 1. Fetch Fundamentals FIRST (Needed for Smart Cache Check)
            fund_data = profiles.get(symbol)
            if fund_data is None:
                continue

            # Check cache with smart invalidation
            status = review_status(symbol, fund_data, universe=universe)
            if status == "current":
                continue

            logging.info(
                f"Review needed for {symbol} in {universe}. Starting generation."
            )
            success = process_stock(
                symbol, mdp, fund_data, universe=universe, known_stale=status == "stale"
            )

            if success == "QUOTA_EXHAUSTED":
                logging.error("Hard quota exhausted. Exiting immediately.")
                exit_due_to_quota()
            elif success:
                consecutive_failures = 0
                processed_count += 1
                # Sleep to be polite
                time.sleep(BATCH_DELAY_SECONDS)
            else:
                consecutive_failures += 1
                logging.warning(f"Failure count: {consecutive_failures}")

                if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                    logging.error(
                        f"Hit max consecutive failures ({MAX_CONSECUTIVE_FAILURES}). Likely Rate Limit or Network Issue."
                    )
                    exit_due_to_quota()

        except KeyboardInterrupt:
            logging.info("Worker stopped by user.")
            sys.exit(0)
        except YahooUnavailable:
            raise
        except Exception as e:
            logging.error(f"Error iterating {symbol}: {e}")

    logging.info(f"Finished pass for {universe}. Processed {processed_count} stocks.")
    return processed_count


def collect_claude_jobs(
    mdp, tickers: List[str], universe: str, write: bool = True
) -> List[ReviewJob]:
    """Every ticker in ``tickers`` that needs a review, ready for one batch.

    The intrinsic value is refreshed here, as the Gemini path does after each
    review, unless ``write`` is False (a dry run writes nothing). Raises
    ``YahooUnavailable`` rather than return a list cut short by a rate limit.
    """
    jobs = []
    profiles = ProfileFetcher(mdp)
    for symbol in tickers:
        try:
            fund_data = profiles.get(symbol)
            if fund_data is None:
                continue
            status = review_status(symbol, fund_data, universe=universe)
            if status == "current":
                continue
            statements, ratios = load_ratios(symbol, mdp)
            if write:
                if status == "stale":
                    # The refresh below restamps the row; keep what it hides.
                    ai_review_period.mark_stale(symbol)
                update_intrinsic_value(symbol, mdp, fund_data, statements, universe)
            jobs.append(
                ReviewJob(
                    symbol, universe, fund_data, ratios, known_stale=status == "stale"
                )
            )
        except (KeyboardInterrupt, YahooUnavailable):
            raise
        except Exception as e:
            logging.error(f"Error preparing {symbol} for the Claude batch: {e}")
    logging.info(f"{len(jobs)} {universe} stocks need a review.")
    return jobs


def run_claude_pass(
    mdp, universes, dry_run: bool = False, no_write: bool = False
) -> int:
    """All universes through one Claude Message Batches job (ai_review_batch)."""
    write = not (dry_run or no_write)
    jobs: List[ReviewJob] = []
    for universe, tickers in universes:
        jobs += collect_claude_jobs(mdp, tickers, universe, write=write)
    return run_claude_batch(
        jobs,
        fund_data_for=mdp.get_fundamental_data,
        save_to_universe=save_review_to_screener,
        dry_run=dry_run,
        no_write=no_write,
    )


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="AI Review Worker (S&P 500 & S&P 400)")
    ap.add_argument(
        "--provider",
        choices=["gemini", "anthropic"],
        help="override INVESTA_AI_REVIEW_PROVIDER for this run",
    )
    ap.add_argument(
        "--symbols", help="comma-separated tickers instead of the index lists"
    )
    ap.add_argument("--universe", default="sp500", help="universe label for --symbols")
    ap.add_argument("--once", action="store_true", help="one pass, then exit")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Claude: build the batch and submit nothing",
    )
    ap.add_argument(
        "--no-write",
        action="store_true",
        help="Claude: submit the batch and log the reviews, but write nothing",
    )
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    # Configure logging to ensure output is visible
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    logging.info("Starting AI Review Worker (S&P 500 & S&P 400)...")

    # Get Market Data Provider
    mdp = get_shared_mdp()

    def universes():
        if args.symbols:
            symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
            return [(args.universe, symbols)]
        return [
            ("sp500", get_sp500_tickers()),
            ("sp400", get_sp400_tickers()),
        ]

    while True:
        try:
            # Re-read .env each cycle so a provider switched in Settings
            # applies from the next pass without a restart.
            load_dotenv(override=True)
            provider = args.provider or review_provider()
            logging.info(f"Review provider: {provider}")

            if provider == "anthropic":
                total_processed = run_claude_pass(
                    mdp, universes(), dry_run=args.dry_run, no_write=args.no_write
                )
            else:
                total_processed = 0
                for universe, tickers in universes():
                    total_processed += process_ticker_list(mdp, tickers, universe)

            if args.once:
                logging.info(
                    f"Single pass complete. Processed {total_processed} stocks."
                )
                return

            if total_processed == 0:
                logging.info(
                    "No stocks needed processing (all cached). Sleeping for 1 hour before re-checking..."
                )
            else:
                logging.info(
                    f"Cycle complete. Processed {total_processed} stocks. Sleeping for 1 hour..."
                )
            time.sleep(3600)

        except KeyboardInterrupt:
            logging.info("Worker stopped by user.")
            sys.exit(0)
        except YahooUnavailable as e:
            logging.error(f"Pass stopped, nothing submitted to Claude: {e}")
            if args.once:
                sys.exit(1)
            logging.info("Sleeping for 1 hour before trying again...")
            time.sleep(3600)
        except Exception as e:
            logging.error(f"Global worker exception: {e}", exc_info=True)
            if args.once:
                sys.exit(1)
            logging.info("Sleeping 5 minutes before restart...")
            time.sleep(300)


if __name__ == "__main__":
    main()

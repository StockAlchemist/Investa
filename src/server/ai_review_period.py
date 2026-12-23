"""Which fiscal period each stock's current AI review was written for.

A review should be rewritten once the company reports a new fiscal year or
quarter. ``screener_cache`` cannot say when that has happened: its
``last_fiscal_year_end`` / ``most_recent_quarter`` columns are restamped with
the live period by every intrinsic-value and price refresh, so a review
written before a filing soon looks as if it had been written after it. The
disk cache file records the period, but the Clear Cache button empties
``data/cache``, and most reviews in the DB never had a cache file on this
machine.

So the period is recorded here, in the global screener DB beside
``ai_review_history`` (which is also outside ``data/cache``), each time a new
review is saved. Written from Python like ``ai_review_history``; the table is
created on first use and only ever added to.
"""

from __future__ import annotations

import logging
from contextlib import closing
from typing import Any

import db_utils

_SCHEMA = """
    CREATE TABLE IF NOT EXISTS ai_review_period (
        symbol TEXT PRIMARY KEY,
        last_fiscal_year_end INTEGER,
        most_recent_quarter INTEGER,
        generated_at TEXT,
        model TEXT
    )
"""


def _connect():
    conn = db_utils.open_screener_db_conn()
    if conn is None:
        raise RuntimeError("could not open the global screener DB")
    conn.execute(_SCHEMA)
    return conn


def record(
    symbol: str,
    fund_data: dict[str, Any] | None,
    generated_at: str | None,
    model: str | None,
) -> None:
    """Note the period ``fund_data`` describes as the one ``symbol``'s new
    review was written for. Never raises: losing this record only means the
    review is treated as it was before the record existed."""
    fund_data = fund_data or {}
    try:
        with closing(_connect()) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO ai_review_period "
                "(symbol, last_fiscal_year_end, most_recent_quarter, generated_at, model) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    symbol.upper(),
                    fund_data.get("lastFiscalYearEnd"),
                    fund_data.get("mostRecentQuarter"),
                    generated_at,
                    model,
                ),
            )
            conn.commit()
    except Exception as e:
        logging.warning(f"AI review period: could not record {symbol}: {e}")


# Stands in for the fiscal year end of a review known to predate the live period
# when its own period was never recorded. Matches no real period.
_EARLIER_PERIOD = -1


def mark_stale(symbol: str) -> None:
    """Remember that ``symbol``'s current review predates the live period.

    For the bulk workers, before they refresh the intrinsic value: that refresh
    restamps the screener row, and where no period was recorded the row was the
    only sign that the review is old. Without this, a pass that is interrupted,
    or a batch that returns no usable review, leaves the old review looking
    current for good. ``record`` replaces the mark when a new review is saved; a
    period that is already recorded is left alone. Never raises."""
    try:
        with closing(_connect()) as conn:
            conn.execute(
                "INSERT INTO ai_review_period (symbol, last_fiscal_year_end) "
                "VALUES (?, ?) ON CONFLICT(symbol) DO UPDATE SET "
                "last_fiscal_year_end = excluded.last_fiscal_year_end "
                "WHERE ai_review_period.last_fiscal_year_end IS NULL",
                (symbol.upper(), _EARLIER_PERIOD),
            )
            conn.commit()
    except Exception as e:
        logging.warning(f"AI review period: could not mark {symbol} stale: {e}")


def recorded(symbol: str) -> tuple[Any, Any] | None:
    """(last_fiscal_year_end, most_recent_quarter) recorded for ``symbol``'s
    current review, or None when nothing was recorded."""
    try:
        with closing(_connect()) as conn:
            row = conn.execute(
                "SELECT last_fiscal_year_end, most_recent_quarter "
                "FROM ai_review_period WHERE symbol = ?",
                (symbol.upper(),),
            ).fetchone()
    except Exception as e:
        logging.warning(f"AI review period: could not read {symbol}: {e}")
        return None
    return (row[0], row[1]) if row else None

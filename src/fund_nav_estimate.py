# -*- coding: utf-8 -*-
"""Daily price estimates for provident-fund sub-policies.

A sub-policy such as ES-GQG in Eastspring's "M Choice" plan has no public daily
unit price: its page needs a member login, and the SEC publishes month-end
values only. Priced from the ledger alone, the position moves once a month, when
a contribution lands.

It does have a retail twin, a mutual fund run to the same strategy, whose NAV is
published every business day. The two are different instruments with different
unit prices (see PVD_SUB_POLICIES in `fund_nav_sync` for what happened when they
were confused), so the retail NAV is never used as the price. What it supplies
is the *movement* between contributions:

    price(D) = retail NAV of the previous retail date x ratio

The one-day lag is the plan's own: a contribution dated D is priced off the
retail NAV of the trading day before. Each contribution states the sub-policy's
real unit price, which fixes the ratio on that day. Between two contributions
the ratio is interpolated; after the last one it is held.

Contribution days keep the exact ledger price (source `ledger`); every other day
is marked `estimate`, which is how the API knows to label it.

The whole series is rebuilt on each run, because a new contribution changes the
ratio on the days leading up to it. If the retail NAV cannot be read, whatever
is stored is left alone.
"""

from __future__ import annotations

import logging
import math
import os
import sqlite3
from bisect import bisect_left
from datetime import date, datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import requests

import config

logger = logging.getLogger(__name__)

SOURCE_ESTIMATE = "estimate"
SOURCE_LEDGER = "ledger"

# {ledger code: retail fund whose daily NAV moves with it}. An entry is a claim
# that both run the same portfolio, so each is declared here with its evidence
# and never guessed from a name.
RETAIL_TWINS = {
    # Eastspring M Choice's equity policy and the retail Eastspring Global
    # Quality Growth Fund. The ratio held within 0.1% over six contributions.
    "ES-GQG": "ES-GQG",
}

# The largest change in ratio accepted between two neighbouring contributions.
# It drifts by well under 1% a month. More than this means a mistyped price, or
# that the two funds have parted ways; no estimate is made across such a gap.
MAX_RATIO_STEP = 0.03

FINNOMENA_NAV_URL = (
    "https://www.finnomena.com/fn3/api/fund/v2/public/funds/{code}/nav/q"
)
DEFAULT_TIMEOUT = 30
# The API turns away clients with no browser-like user agent.
USER_AGENT = "Mozilla/5.0 (Investa fund NAV sync)"

Row = Tuple[str, float]


class RetailNavError(Exception):
    """Fetching the retail fund's NAV failed."""


def fetch_retail_nav(code: str) -> List[Tuple[date, float]]:
    """The retail fund's whole published NAV series, oldest first."""
    try:
        response = requests.get(
            FINNOMENA_NAV_URL.format(code=code),
            params={"range": "MAX"},
            headers={"User-Agent": USER_AGENT},
            timeout=DEFAULT_TIMEOUT,
        )
        response.raise_for_status()
        navs = response.json()["data"]["navs"]
        series = {
            date.fromisoformat(str(row["date"])[:10]): float(row["value"])
            for row in navs
            if row.get("value") is not None
        }
    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
        raise RetailNavError(f"no usable NAV for {code}: {exc}") from exc
    return sorted((d, nav) for d, nav in series.items() if _usable(nav))


def _usable(value: float) -> bool:
    return math.isfinite(value) and value > 0


def load_contributions(code: str) -> List[Tuple[date, float]]:
    """[(date, unit price)] for every purchase of `code`, across users.

    `fund_nav` is shared by all users, and the unit price on a day is a fact
    about the plan rather than about who bought. Databases are opened read-only.
    """
    users_dir = os.path.join(config.get_app_data_dir(), config.USERS_DIR)
    if not os.path.isdir(users_dir):
        return []

    prices: Dict[date, float] = {}
    for username in sorted(os.listdir(users_dir)):
        path = os.path.join(users_dir, username, config.PORTFOLIO_DB_FILENAME)
        if not os.path.exists(path):
            continue
        try:
            conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=10)
            try:
                rows = conn.execute(
                    'SELECT Date, "Price/Share" FROM transactions '
                    "WHERE UPPER(Symbol) = ? AND LOWER(Type) = 'buy'",
                    (code.upper(),),
                ).fetchall()
            finally:
                conn.close()
        except sqlite3.Error as exc:
            logger.warning(f"Fund NAV estimate: cannot read a ledger: {exc}")
            continue
        for raw_date, raw_price in rows:
            try:
                day, price = date.fromisoformat(str(raw_date)[:10]), float(raw_price)
            except (TypeError, ValueError):
                continue
            if _usable(price):
                prices.setdefault(day, price)
    return sorted(prices.items())


def estimate_series(
    contributions: List[Tuple[date, float]],
    retail: List[Tuple[date, float]],
    today: date,
) -> Dict[str, List[Row]]:
    """{source: [(iso date, price)]} from the first contribution to `today`."""
    contributions = [c for c in contributions if c[0] <= today]
    exact = {day: price for day, price in contributions}
    retail_days = [d for d, _ in retail]

    def nav_before(day: date) -> Optional[float]:
        i = bisect_left(retail_days, day)
        return retail[i - 1][1] if i else None

    anchors: List[Tuple[date, float]] = []
    for day, price in contributions:
        nav = nav_before(day)
        if nav is not None:
            anchors.append((day, price / nav))

    estimates: Dict[date, float] = {}
    if anchors:
        # The newest NAV prices the next business day, which has no retail row
        # of its own yet.
        upcoming = retail_days[-1] + timedelta(days=1)
        while upcoming.weekday() >= 5:
            upcoming += timedelta(days=1)

        anchor_days = [d for d, _ in anchors]
        for day in [*retail_days, upcoming]:
            if day in exact or not anchor_days[0] < day <= today:
                continue
            ratio = _ratio_on(day, anchors, bisect_left(anchor_days, day))
            nav = nav_before(day)
            if ratio is not None and nav is not None:
                estimates[day] = nav * ratio

    return {
        SOURCE_LEDGER: [(d.isoformat(), p) for d, p in sorted(exact.items())],
        SOURCE_ESTIMATE: [(d.isoformat(), p) for d, p in sorted(estimates.items())],
    }


def _ratio_on(day: date, anchors: List[Tuple[date, float]], i: int) -> Optional[float]:
    """The ratio on `day`, where anchors[i - 1] is the last one before it."""
    if i == len(anchors):
        # After the last contribution: hold its ratio, provided the one before
        # agrees with it.
        if len(anchors) > 1 and not _agree(anchors[-2][1], anchors[-1][1]):
            return None
        return anchors[-1][1]
    (d0, r0), (d1, r1) = anchors[i - 1], anchors[i]
    if not _agree(r0, r1):
        return None
    return r0 + (r1 - r0) * ((day - d0).days / (d1 - d0).days)


def _agree(before: float, after: float) -> bool:
    return abs(after / before - 1) <= MAX_RATIO_STEP


def refresh_estimates(
    db: Optional[Any] = None,
    today: Optional[date] = None,
    fetch: Callable[[str], List[Tuple[date, float]]] = fetch_retail_nav,
    contributions: Callable[[str], List[Tuple[date, float]]] = load_contributions,
) -> Dict[str, int]:
    """Rebuild every estimated series that anyone holds. {code: rows changed}.

    Failures are contained per fund and leave its stored rows as they were.
    """
    from market_db import MarketDatabase

    today = today or datetime.now(ZoneInfo("Asia/Bangkok")).date()
    changed: Dict[str, int] = {}
    for code, twin in RETAIL_TWINS.items():
        try:
            bought = contributions(code)
            if not bought:
                continue
            retail = fetch(twin)
            if not retail:
                logger.warning(f"Fund NAV estimate: no retail NAV for {code}")
                continue
            rows = estimate_series(bought, retail, today)
            latest_estimate = (rows[SOURCE_ESTIMATE] or [("", 0.0)])[-1][0]
            if latest_estimate < rows[SOURCE_LEDGER][-1][0] < retail[-1][0].isoformat():
                logger.warning(
                    f"Fund NAV estimate: {code}'s latest contribution price does not "
                    "fit the retail fund; keeping that price instead of estimating"
                )
            db = db or MarketDatabase()
            count = db.replace_fund_nav(code, rows)
            if count:
                changed[code] = count
                logger.info(f"Fund NAV estimate: {code}, {count} rows changed")
        except Exception as exc:
            logger.warning(f"Fund NAV estimate failed for {code}: {exc}")
    return changed


def estimated_as_of(db: Optional[Any] = None) -> Dict[str, str]:
    """{CODE: ISO date} for funds whose newest stored price is an estimate."""
    from market_db import MarketDatabase

    try:
        return (db or MarketDatabase()).get_estimated_fund_navs()
    except Exception as exc:
        logger.debug(f"Fund NAV estimate: cannot read the store: {exc}")
        return {}

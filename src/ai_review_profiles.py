"""Company profiles for the bulk AI review workers, checked before use.

``get_fundamental_data`` answers a failed Yahoo fetch with an almost empty
dict, not None, and a delisted ticker with a stub that names no fiscal period.
Read as a profile, either one looks like a company whose fiscal period has
changed, so the worker would pay for a review written from nothing and replace
a good one. ``ProfileFetcher`` returns only profiles worth reviewing, spaces
out its requests, and stops the pass once Yahoo has clearly stopped answering.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Any

# Pause after each profile that came from Yahoo rather than the cache. An
# unpaced pass was rate-limited after about 800 tickers (2026-12-22).
FETCH_DELAY_SECONDS = 3.0

# Empty answers in a row before checking whether Yahoo is refusing us. The
# longest run among ordinary dead tickers in that pass was 8; the block itself
# ran to 445. A pass repeated soon after has longer runs, since only the dead
# tickers miss the cache, hence the check on PROBE_SYMBOL before giving up.
MAX_EMPTY_IN_A_ROW = 20
PROBE_SYMBOL = "AAPL"

# market_data's own bar for a profile worth caching: more keys than this.
_EMPTY_PROFILE_KEYS = 3


class YahooUnavailable(RuntimeError):
    """Yahoo has stopped returning profiles; a pass now would be incomplete."""


def has_fiscal_period(fund_data: dict[str, Any] | None) -> bool:
    """Whether the profile says which fiscal period the company last reported.
    Failed fetches and delisted tickers do not."""
    fund_data = fund_data or {}
    return bool(
        fund_data.get("lastFiscalYearEnd") or fund_data.get("mostRecentQuarter")
    )


def _fetched_since(fund_data: dict[str, Any], started: datetime) -> bool:
    try:
        return datetime.fromisoformat(fund_data["_fetch_timestamp"]) >= started
    except (KeyError, TypeError, ValueError):
        return False


class ProfileFetcher:
    """One pass's profile lookups through ``mdp``."""

    def __init__(self, mdp, *, sleep=time.sleep):
        self._mdp = mdp
        self._sleep = sleep
        self._empty_in_a_row = 0

    def _yahoo_answers(self) -> bool:
        probe = self._mdp.get_fundamental_data(PROBE_SYMBOL, force_refresh=True)
        if not has_fiscal_period(probe):
            return False
        self._empty_in_a_row = 0
        return True

    def get(self, symbol: str) -> dict[str, Any] | None:
        """``symbol``'s profile, or None when it cannot be reviewed.

        Raises ``YahooUnavailable`` after ``MAX_EMPTY_IN_A_ROW`` empty answers
        if Yahoo has nothing for ``PROBE_SYMBOL`` either.
        """
        started = datetime.now(timezone.utc)
        fund_data = self._mdp.get_fundamental_data(symbol) or {}
        empty = len(fund_data) <= _EMPTY_PROFILE_KEYS
        # A cache hit says nothing about whether Yahoo is still answering.
        if empty or _fetched_since(fund_data, started):
            self._empty_in_a_row = self._empty_in_a_row + 1 if empty else 0
            if self._empty_in_a_row >= MAX_EMPTY_IN_A_ROW and not self._yahoo_answers():
                raise YahooUnavailable(
                    f"Yahoo returned no profile for {self._empty_in_a_row} tickers "
                    f"in a row (last: {symbol}); it is probably rate-limiting us."
                )
            self._sleep(FETCH_DELAY_SECONDS)
        if not has_fiscal_period(fund_data):
            logging.warning(
                f"Skipping {symbol}: "
                + ("no profile returned." if empty else "profile has no fiscal period.")
            )
            return None
        return fund_data

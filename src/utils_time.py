import pandas as pd
from datetime import date, datetime, timedelta
import time as _time
import pandas_market_calendars as mcal
import logging

# Cache for the NYSE calendar
_NYSE_CAL = None

# Per-process cache for calendar.schedule() results (key → (df, timestamp)).
# Avoids recomputing the full NYSE holiday table on every call (~0.2s).
_SCHEDULE_CACHE: dict = {}
_SCHEDULE_CACHE_TTL = 60  # seconds


def get_nyse_calendar():
    global _NYSE_CAL
    if _NYSE_CAL is None:
        _NYSE_CAL = mcal.get_calendar("NYSE")
    return _NYSE_CAL


def _cached_schedule(cal, start_date, end_date):
    """Return cal.schedule() with a short-lived per-process cache."""
    key = (start_date, end_date)
    now = _time.monotonic()
    cached = _SCHEDULE_CACHE.get(key)
    if cached is not None:
        cached_df, ts = cached
        if now - ts < _SCHEDULE_CACHE_TTL:
            return cached_df
    result = nyse_schedule(start_date, end_date)
    _SCHEDULE_CACHE[key] = (result, now)
    return result


# One NYSE schedule over a wide window, built once per process. Every
# cal.schedule() call rebuilds the holiday table (~30 ms warm, ~130 ms cold),
# and a summary or history request made a dozen of them; a slice of this frame
# is the same rows for 0.1 ms. The calendar's rules are fixed at import, so the
# frame never goes stale; only the window's end moves with the clock.
_FULL_SCHEDULE_START = date(1970, 1, 1)
_FULL_SCHEDULE_YEARS_AHEAD = 5
_FULL_SCHEDULE = None  # (frame, first day, last day, empty frame, freq rule)

# Ranges the cache checks its freq rule against: one session, two plain weeks,
# two weeks across a holiday (MLK day), three sessions.
_FREQ_PROBES = [
    (date(2025, 1, 2), date(2025, 1, 2)),
    (date(2025, 3, 3), date(2025, 3, 14)),
    (date(2025, 1, 13), date(2025, 1, 24)),
    (date(2025, 6, 2), date(2025, 6, 4)),
]


def _with_freq(rows: pd.DataFrame, rule) -> pd.DataFrame:
    """A slice of the window with the freq the calendar's `schedule` gives."""
    kind, one_day_freq = rule
    if kind == "one_day" and len(rows) == 1 and one_day_freq is not None:
        rows.index = pd.DatetimeIndex(rows.index, freq=one_day_freq)
    elif kind == "inferred" and len(rows):
        rows.index = pd.DatetimeIndex(rows.index, freq="infer")
    return rows


def _freq_rule(cal, frame):
    """
    How this calendar version sets the schedule index's freq, which a slice of
    the window does not carry: pandas-market-calendars 4.4 gives a one-session
    range its CustomBusinessDay and longer ones none, 4.6 never sets one, and
    5.5 under pandas 3 infers it (B for a run of plain weekdays). The first
    rule that reproduces every probe is kept; None (no rule fits) sends every
    call to the calendar.
    """
    one_day_freq = cal.schedule(start_date=date(2025, 1, 2), end_date=date(2025, 1, 2)).index.freq
    expected = [cal.schedule(start_date=a, end_date=b).index.freq for a, b in _FREQ_PROBES]
    for kind in ("one_day", "inferred", "none"):
        rule = (kind, one_day_freq)
        got = [
            _with_freq(frame.loc[pd.Timestamp(a) : pd.Timestamp(b)].copy(), rule).index.freq
            for a, b in _FREQ_PROBES
        ]
        if got == expected:
            return rule
    return None


def _full_schedule():
    global _FULL_SCHEDULE
    today = get_est_today()
    if _FULL_SCHEDULE is None or _FULL_SCHEDULE[2] < today + timedelta(days=366):
        end = date(today.year + _FULL_SCHEDULE_YEARS_AHEAD, 12, 31)
        cal = get_nyse_calendar()
        frame = cal.schedule(start_date=_FULL_SCHEDULE_START, end_date=end)
        # A range with no session comes back with object columns, not the
        # UTC stamps a slice would carry; keep the calendar's own empty frame.
        empty = cal.schedule(start_date=date(2025, 12, 25), end_date=date(2025, 12, 25))
        _FULL_SCHEDULE = (frame, _FULL_SCHEDULE_START, end, empty, _freq_rule(cal, frame))
    return _FULL_SCHEDULE


def nyse_schedule(start_date, end_date) -> pd.DataFrame:
    """
    Exactly ``get_nyse_calendar().schedule(start_date=..., end_date=...)``.

    Answered from the cached window for plain dates inside it; anything else
    (a reversed range, which raises, a Timestamp or string, a day outside the
    window) goes to the calendar itself.
    """
    if type(start_date) is date and type(end_date) is date and start_date <= end_date:
        frame, first, last, empty, rule = _full_schedule()
        if rule is not None and first <= start_date and end_date <= last:
            rows = frame.loc[pd.Timestamp(start_date) : pd.Timestamp(end_date)]
            if not len(rows):
                return empty.copy()
            return _with_freq(rows.copy(), rule)
    return get_nyse_calendar().schedule(start_date=start_date, end_date=end_date)


def get_est_now() -> pd.Timestamp:
    """
    Returns the current timestamp in US/Eastern (America/New_York).
    Useful for ensuring all logic operates in EST regardless of server location.
    """
    return pd.Timestamp.now(tz="America/New_York")


def get_est_today() -> date:
    """
    Returns the current date in US/Eastern (America/New_York).
    Use this instead of date.today() to prevent 'tomorrow' triggering
    too early for users in eastern timezones (e.g. Asia).
    """
    return get_est_now().date()


def get_latest_trading_date() -> date:
    """
    Returns the 'effective' trading date for reporting purposes.
    - If Market is OPEN (Weekday >= 9:30 AM EST): Returns Today.
    - If Market is PRE-MARKET (Weekday < 9:30 AM EST): Returns Yesterday (or last Friday).
    - If Market is CLOSED (Weekend or Holiday): Returns last valid trading day.

    This ensures that during pre-market hours (e.g., 2 AM EST), the dashboard
    shows the 'Final Close' of the previous day rather than a blank 'Today' with 0% gain.
    """
    now_est = get_est_now()
    today = now_est.date()

    cal = get_nyse_calendar()

    # Check if market is open today or has been open today
    # We look at the last 5 days to be safe (covering long weekends)
    schedule = _cached_schedule(
        cal, start_date=today - timedelta(days=10), end_date=today
    )

    if schedule.empty:
        # Should not happen if we look back 10 days, but safety first
        return today - timedelta(days=1)

    # Market open time today if it's a trading day
    today_ts = pd.Timestamp(today)
    if today_ts in schedule.index:
        market_open = schedule.loc[today_ts].market_open
        # Convert market_open to EST for comparison
        market_open_est = market_open.tz_convert("America/New_York")

        if now_est >= market_open_est:
            # It's trading hours or post-market on a valid trading day
            return today

    # If we are here, either today is NOT a trading day (Holiday/Weekend)
    # OR it's pre-market on a valid trading day.
    # In both cases, we want the PREVIOUS trading day.

    # Get all trading days up to yesterday
    valid_days = schedule.index[schedule.index.date < today]
    if not valid_days.empty:
        return valid_days[-1].date()

    return today - timedelta(days=1)  # Ultimate fallback


def is_market_open() -> bool:
    """
    Checks if the US stock market is currently open (Monday-Friday, 09:30 - 16:00 EST).
    Accounts for NYSE holiday schedule via pandas_market_calendars.
    """
    now_est = get_est_now()
    today = now_est.date()

    cal = get_nyse_calendar()

    # schedule covers the specific times (market_open, market_close)
    try:
        schedule = _cached_schedule(cal, start_date=today, end_date=today)
        if schedule.empty:
            return False

        # Get market open/close for today
        row = schedule.iloc[0]
        market_open = row.market_open.tz_convert("America/New_York")
        market_close = row.market_close.tz_convert("America/New_York")

        return market_open <= now_est <= market_close
    except Exception as e:
        logging.warning(f"Error checking market open status in utils_time: {e}")
        # Fallback to simple weekday logic if calendar fails
        if now_est.weekday() >= 5:
            return False
        market_open = now_est.replace(hour=9, minute=30, second=0, microsecond=0)
        market_close = now_est.replace(hour=16, minute=0, second=0, microsecond=0)
        return market_open <= now_est <= market_close


# The extended session Yahoo quotes: pre-market from 04:00 New York time to the
# open, after-hours from the close for four hours (20:00 on a full day, 17:00
# after a 13:00 early close). The exchanges' overnight session (20:00/21:00 to
# 04:00, live since 6 Dec 2026) is not here: Yahoo serves no prices for it.
PRE_MARKET_START_HOUR = 4
AFTER_HOURS_LENGTH = timedelta(hours=4)

MARKET_SESSIONS = ("pre", "regular", "post", "closed")


def market_session(now: pd.Timestamp | None = None) -> str:
    """
    Which part of the US trading day it is: "pre", "regular", "post" or "closed".

    "regular" is exactly `is_market_open()`'s window (both ends inclusive).
    "pre" and "post" exist only on NYSE trading days, so a holiday or a
    weekend is "closed" all day. `now` is for tests; it defaults to the
    market clock.
    """
    now_est = (
        get_est_now() if now is None else pd.Timestamp(now).tz_convert("America/New_York")
    )
    today = now_est.date()
    pre_start = now_est.replace(
        hour=PRE_MARKET_START_HOUR, minute=0, second=0, microsecond=0
    )
    try:
        schedule = _cached_schedule(get_nyse_calendar(), start_date=today, end_date=today)
        if schedule.empty:
            return "closed"
        row = schedule.iloc[0]
        market_open = row.market_open.tz_convert("America/New_York")
        market_close = row.market_close.tz_convert("America/New_York")
    except Exception as e:
        logging.warning(f"Error checking market session in utils_time: {e}")
        if now_est.weekday() >= 5:
            return "closed"
        market_open = now_est.replace(hour=9, minute=30, second=0, microsecond=0)
        market_close = now_est.replace(hour=16, minute=0, second=0, microsecond=0)

    if market_open <= now_est <= market_close:
        return "regular"
    if pre_start <= now_est < market_open:
        return "pre"
    if market_close < now_est < market_close + AFTER_HOURS_LENGTH:
        return "post"
    return "closed"


def is_extended_session_open(now: pd.Timestamp | None = None) -> bool:
    """True from 04:00 to 20:00 New York time on a trading day: when prices move."""
    return market_session(now) != "closed"


def session_window(day: date) -> dict | None:
    """
    The trading-day window for `day` on New York's clock, or None if the NYSE
    is shut that day.

    Keys are ISO instants with their offset, so a client never has to know New
    York's daylight-saving rules: ``session_start`` (04:00), ``regular_open``,
    ``regular_close`` (13:00 on an early close), ``session_end`` (the close plus
    four hours), and ``date`` (``yyyy-MM-dd``). Charts draw their 1D axis and the
    pre-market / after-hours bands from it rather than hard-coding 09:30-16:00,
    so an overnight session later changes only this function.
    """
    try:
        schedule = nyse_schedule(day, day)
    except Exception as e:
        logging.warning(f"session_window: calendar unavailable: {e}")
        return None
    if schedule.empty:
        return None
    row = schedule.iloc[0]
    regular_open = row.market_open.tz_convert("America/New_York")
    regular_close = row.market_close.tz_convert("America/New_York")
    session_start = regular_open.replace(
        hour=PRE_MARKET_START_HOUR, minute=0, second=0, microsecond=0
    )
    session_end = regular_close + AFTER_HOURS_LENGTH
    return {
        "date": day.isoformat(),
        "session_start": session_start.isoformat(),
        "regular_open": regular_open.isoformat(),
        "regular_close": regular_close.isoformat(),
        "session_end": session_end.isoformat(),
    }


def get_chart_session_date(now: pd.Timestamp | None = None) -> date:
    """
    The trading day a 1D chart shows: today once its pre-market has begun
    (04:00 New York time on an NYSE day), else the last trading day before it.

    Between 20:00 and 04:00 the chart keeps the session that just ended, and a
    weekend or a holiday shows the last session. This is the extended-hours
    twin of `get_latest_trading_date`, which waits for the 09:30 open because
    it answers a different question (which close the dashboard reports).
    """
    now_est = (
        get_est_now() if now is None else pd.Timestamp(now).tz_convert("America/New_York")
    )
    today = now_est.date()
    try:
        schedule = nyse_schedule(today - timedelta(days=10), today)
        days = list(schedule.index.date)
    except Exception as e:
        logging.warning(f"get_chart_session_date: calendar unavailable: {e}")
        days = []
    if today in days and now_est.hour >= PRE_MARKET_START_HOUR:
        return today
    earlier = [d for d in days if d < today]
    if earlier:
        return earlier[-1]
    fallback = today - timedelta(days=1)
    while fallback.weekday() >= 5:
        fallback -= timedelta(days=1)
    return fallback


def recent_session_windows(count: int = 7, now: pd.Timestamp | None = None) -> list[dict]:
    """The windows of the last `count` trading days up to the chart day, oldest first."""
    chart_day = get_chart_session_date(now)
    try:
        schedule = nyse_schedule(chart_day - timedelta(days=count * 2 + 7), chart_day)
        days = list(schedule.index.date)[-count:]
    except Exception as e:
        logging.warning(f"recent_session_windows: calendar unavailable: {e}")
        return []
    return [w for w in (session_window(d) for d in days) if w is not None]


def is_tradable_day(dt: date | datetime | pd.Timestamp) -> bool:
    """
    Checks if a given date is a valid trading day on the NYSE.
    Skips weekends and market holidays.
    """
    if isinstance(dt, (datetime, pd.Timestamp)):
        check_date = dt.date()
    else:
        check_date = dt

    cal = get_nyse_calendar()
    # schedule() returns a DataFrame with trading days as the index
    # We check if the specific date exists in the schedule
    schedule = _cached_schedule(cal, start_date=check_date, end_date=check_date)
    return not schedule.empty

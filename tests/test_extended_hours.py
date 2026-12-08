"""Live prices through pre-market and after-hours (04:00-20:00 New York time).

Yahoo quotes the US extended session: pre-market from 04:00 to the open and
after-hours from the close to 20:00 (17:00 after a 13:00 early close). It has
no prices for the exchanges' overnight session (20:00/21:00 to 04:00, live
since 6 Dec 2026), checked against yfinance 1.7.0 on 8 Dec 2026. These tests
pin:

1. The session clock: which part of the day a moment falls in, holidays and
   early closes included.
2. The /market_status contract: `is_open` keeps its regular-session meaning,
   `session` and `is_trading` are new.
3. The quote path: its 1m leg asks for extended bars, and the change is
   measured from the right close — a pre-market bar against the last regular
   close, an after-hours bar against the close before its own session.
4. The worker keeps the extended bars it was asked for and still trims a
   regular fetch to the regular session.
"""

from datetime import date
from unittest.mock import patch

import pandas as pd
import pytest

import market_data
import market_data_worker
from market_data import MarketDataProvider
from server.routes import market as market_routes
from utils_time import is_extended_session_open, is_market_open, market_session

NY = "America/New_York"


def _ny(stamp: str) -> pd.Timestamp:
    return pd.Timestamp(stamp, tz=NY)


# --- 1. The session clock -------------------------------------------------


@pytest.mark.parametrize(
    "stamp, expected",
    [
        # Tuesday 8 Dec 2026, an ordinary trading day.
        ("2026-12-08 03:59:59", "closed"),
        ("2026-12-08 04:00:00", "pre"),
        ("2026-12-08 09:29:59", "pre"),
        ("2026-12-08 09:30:00", "regular"),
        ("2026-12-08 16:00:00", "regular"),
        ("2026-12-08 16:00:01", "post"),
        ("2026-12-08 19:59:59", "post"),
        ("2026-12-08 20:00:00", "closed"),
        ("2026-12-08 23:30:00", "closed"),
        # A weekend is closed all day, overnight session or not.
        ("2026-12-12 10:00:00", "closed"),
        ("2026-12-13 22:00:00", "closed"),
        # A holiday has no pre-market or after-hours either.
        ("2026-12-25 08:00:00", "closed"),
        ("2026-12-25 11:00:00", "closed"),
        # The day after Thanksgiving closes at 13:00; after-hours ends at 17:00.
        ("2026-11-27 12:59:00", "regular"),
        ("2026-11-27 13:30:00", "post"),
        ("2026-11-27 16:59:00", "post"),
        ("2026-11-27 17:00:00", "closed"),
    ],
)
def test_market_session(stamp, expected):
    assert market_session(_ny(stamp)) == expected
    assert is_extended_session_open(_ny(stamp)) == (expected != "closed")


def test_a_utc_moment_is_read_on_the_market_clock():
    """09:00 UTC on 8 Dec is 04:00 in New York: pre-market, not closed."""
    assert market_session(pd.Timestamp("2026-12-08 09:00", tz="UTC")) == "pre"


def test_regular_matches_is_market_open_on_the_clock_it_reads():
    for stamp in ("2026-12-08 09:30", "2026-12-08 12:00", "2026-12-08 17:00"):
        now = _ny(stamp)
        with patch("utils_time.get_est_now", return_value=now):
            assert (market_session() == "regular") == is_market_open()


# --- 2. /market_status ----------------------------------------------------


@pytest.mark.parametrize(
    "session, is_open, is_trading",
    [
        ("pre", False, True),
        ("regular", True, True),
        ("post", False, True),
        ("closed", False, False),
    ],
)
def test_market_status_contract(session, is_open, is_trading):
    windows = [{"date": "2026-12-08"}]
    with patch.object(market_routes, "market_session", return_value=session), patch.object(
        market_routes, "recent_session_windows", return_value=windows
    ):
        assert market_routes.get_market_status() == {
            "is_open": is_open,
            "session": session,
            "is_trading": is_trading,
            "windows": windows,
        }


# --- 3. The quote path ----------------------------------------------------

MON_CLOSE = 200.00
TUE_CLOSE = 210.00
WED_PRE = 213.50  # Wednesday pre-market
TUE_AFTER = 207.00  # Tuesday after-hours


def _daily_frame(rows):
    idx = pd.DatetimeIndex([r[0] for r in rows], name="Date")
    return pd.DataFrame({("AAPL", "Close"): [r[1] for r in rows]}, index=idx)


def _intraday_frame(stamps_ny, closes):
    idx = pd.DatetimeIndex(
        [pd.Timestamp(s, tz=NY).tz_convert("UTC") for s in stamps_ny],
        name="Datetime",
    )
    return pd.DataFrame({("AAPL", "Close"): closes}, index=idx)


@pytest.fixture
def provider(tmp_path):
    mdp = MarketDataProvider(
        current_cache_file=str(tmp_path / "quotes.json"),
        db_path=str(tmp_path / "market.db"),
    )
    with (
        patch.object(
            MarketDataProvider,
            "_ensure_metadata_batch",
            return_value={
                "AAPL": {
                    "currency": "USD",
                    "name": "Apple Inc.",
                    "exchangeTimezoneName": NY,
                }
            },
        ),
        patch.object(MarketDataProvider, "get_fundamental_data_batch", return_value={}),
    ):
        yield mdp


def _quotes(provider, daily_df, intraday_df):
    calls = []

    def fake_fetch(symbols, period=None, interval=None, task=None, **kwargs):
        calls.append({"interval": interval, **kwargs})
        if interval == "1m":
            return intraday_df
        if any("=X" in s for s in symbols):
            return pd.DataFrame()
        return daily_df

    with patch.object(market_data, "_run_isolated_fetch", side_effect=fake_fetch):
        quotes, _fx, _fx_prev, err, _warn = provider.get_current_quotes(
            ["AAPL"], {"USD"}, {}, set()
        )
    assert not err
    return quotes["AAPL"], calls


def test_the_live_leg_asks_for_extended_bars_and_the_daily_leg_does_not(provider):
    daily = _daily_frame([(date(2026, 12, 7), MON_CLOSE), (date(2026, 12, 8), TUE_CLOSE)])
    intraday = _intraday_frame(["2026-12-08 15:59"], [TUE_CLOSE])
    _quote, calls = _quotes(provider, daily, intraday)

    live = [c for c in calls if c["interval"] == "1m"]
    daily_calls = [c for c in calls if c["interval"] == "1d"]
    assert live and all(c.get("prepost") is True for c in live)
    assert daily_calls and not any(c.get("prepost") for c in daily_calls)


def test_a_pre_market_price_is_measured_from_the_last_regular_close(provider):
    """Wednesday 05:30 ET: the change is Wednesday's, from Tuesday's close."""
    daily = _daily_frame([(date(2026, 12, 7), MON_CLOSE), (date(2026, 12, 8), TUE_CLOSE)])
    intraday = _intraday_frame(
        ["2026-12-09 05:29", "2026-12-09 05:30"], [213.00, WED_PRE]
    )

    quote, _ = _quotes(provider, daily, intraday)

    assert quote["price"] == pytest.approx(WED_PRE)
    assert quote["change"] == pytest.approx(WED_PRE - TUE_CLOSE)
    assert quote["changesPercentage"] == pytest.approx(
        (WED_PRE - TUE_CLOSE) / TUE_CLOSE * 100
    )


def test_an_after_hours_price_extends_its_own_session(provider):
    """Tuesday 18:00 ET: Tuesday's change runs on from Monday's close."""
    daily = _daily_frame([(date(2026, 12, 7), MON_CLOSE), (date(2026, 12, 8), TUE_CLOSE)])
    intraday = _intraday_frame(
        ["2026-12-08 15:59", "2026-12-08 17:59", "2026-12-08 18:00"],
        [TUE_CLOSE, 207.50, TUE_AFTER],
    )

    quote, _ = _quotes(provider, daily, intraday)

    assert quote["price"] == pytest.approx(TUE_AFTER)
    assert quote["change"] == pytest.approx(TUE_AFTER - MON_CLOSE)


# --- 4. The worker's session filter ---------------------------------------


def _worker_frame():
    stamps = [
        "2026-12-08 04:00",  # pre-market
        "2026-12-08 09:30",  # regular
        "2026-12-08 15:59",  # regular
        "2026-12-08 17:30",  # after-hours
        "2026-12-08 19:59",  # after-hours
    ]
    idx = pd.DatetimeIndex([pd.Timestamp(s, tz=NY) for s in stamps], name="Datetime")
    return pd.DataFrame(
        {("AAPL", "Close"): [1.0, 2.0, 3.0, 4.0, 5.0]}, index=idx
    )


def _run_worker(tmp_path, prepost):
    seen = {}

    def fake_download(**kwargs):
        seen.update(kwargs)
        return _worker_frame()

    import yfinance

    out = tmp_path / "out.json"
    with patch.object(yfinance, "download", side_effect=fake_download):
        market_data_worker.fetch_data(
            ["AAPL"], None, None, "1m", str(out), period="1d", prepost=prepost
        )
    frame = pd.read_json(out, orient="split")
    return seen, len(frame)


def test_the_worker_keeps_extended_bars_when_asked(tmp_path):
    seen, rows = _run_worker(tmp_path, prepost=True)
    assert seen["prepost"] is True
    assert rows == 5


def test_the_worker_still_trims_a_regular_fetch(tmp_path):
    seen, rows = _run_worker(tmp_path, prepost=False)
    assert seen["prepost"] is False
    assert rows == 2


def test_the_request_carries_prepost_to_the_fetch(tmp_path):
    with patch.object(market_data_worker, "fetch_data", return_value={}) as fd:
        market_data_worker.process_request(
            {
                "task": "history",
                "symbols": ["AAPL"],
                "interval": "1m",
                "period": "1d",
                "output_file": str(tmp_path / "o.json"),
                "prepost": True,
            }
        )
    assert fd.call_args.kwargs["prepost"] is True

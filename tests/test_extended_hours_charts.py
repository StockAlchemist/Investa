"""The 1D and 5D charts follow the extended trading day, 04:00 to 20:00 New York.

Since #71 the live quote and the headline Day G/L use pre-market and after-hours
prices, while the charts kept 09:30-16:00 only, so at 08:00 New York the hero
showed a day change its own 1D line did not. These pin the four pieces that
make the charts agree:

1. the chart day: today from 04:00 New York time, else the session just ended;
2. `session_window`: the day's instants, early closes and holidays included,
   which `/market_status` hands to the clients for their axes and bands;
3. the intraday history fetch asks Yahoo for extended hours, and archives the
   bars under their own key so regular-only bars cannot pass for a full day;
4. the history API keeps each bar inside its own New York day's session, and
   reads that day in New York, where a 19:30 bar is already tomorrow in UTC.
"""

import asyncio
from datetime import date
from unittest.mock import patch

import pandas as pd
import pytest

import market_data
import server.portfolio_service as ps
from utils_time import get_chart_session_date, recent_session_windows, session_window

NY = "America/New_York"


def _ny(stamp: str) -> pd.Timestamp:
    return pd.Timestamp(stamp, tz=NY)


# --- 1. The chart day ---------------------------------------------------------


@pytest.mark.parametrize(
    "now, expected",
    [
        ("2026-12-08 03:59", date(2026, 12, 7)),  # before the pre-market: Monday
        ("2026-12-08 04:00", date(2026, 12, 8)),  # pre-market opens: Tuesday
        ("2026-12-08 12:00", date(2026, 12, 8)),
        ("2026-12-08 21:30", date(2026, 12, 8)),  # after 20:00: the session just ended
        ("2026-12-09 02:00", date(2026, 12, 8)),  # overnight: still Tuesday
        ("2026-12-12 11:00", date(2026, 12, 11)),  # Saturday: Friday
        ("2026-12-25 10:00", date(2026, 12, 24)),  # Christmas: the early-close Eve
        ("2026-12-07 03:00", date(2026, 12, 4)),  # Monday before 04:00: Friday
    ],
)
def test_the_chart_day_begins_at_the_pre_market(now, expected):
    assert get_chart_session_date(_ny(now)) == expected


# --- 2. The session window ----------------------------------------------------


def test_a_regular_day_runs_four_to_eight_in_new_york():
    w = session_window(date(2026, 12, 8))
    assert w == {
        "date": "2026-12-08",
        "session_start": "2026-12-08T04:00:00-05:00",
        "regular_open": "2026-12-08T09:30:00-05:00",
        "regular_close": "2026-12-08T16:00:00-05:00",
        "session_end": "2026-12-08T20:00:00-05:00",
    }


def test_a_summer_day_carries_daylight_saving_in_its_offset():
    w = session_window(date(2026, 7, 7))
    assert w["session_start"] == "2026-07-07T04:00:00-04:00"
    assert w["session_end"] == "2026-07-07T20:00:00-04:00"


def test_an_early_close_ends_its_after_hours_at_five():
    w = session_window(date(2026, 11, 27))
    assert w["regular_close"] == "2026-11-27T13:00:00-05:00"
    assert w["session_end"] == "2026-11-27T17:00:00-05:00"


def test_a_holiday_has_no_window():
    assert session_window(date(2026, 12, 25)) is None
    assert session_window(date(2026, 12, 12)) is None  # Saturday


def test_the_recent_windows_end_on_the_chart_day():
    windows = recent_session_windows(7, now=_ny("2026-12-08 05:00"))
    assert len(windows) == 7
    assert windows[-1]["date"] == "2026-12-08"
    dates = [w["date"] for w in windows]
    assert dates == sorted(dates)
    assert "2026-11-26" not in dates  # Thanksgiving is not a session


# --- 3. The intraday history fetch --------------------------------------------


def _fetch(interval, monkeypatch):
    provider = market_data.MarketDataProvider.__new__(market_data.MarketDataProvider)
    monkeypatch.setattr(provider, "_load_invalid_symbols_cache", lambda: {})
    monkeypatch.setattr(provider, "_save_invalid_symbols_cache", lambda _: None)
    monkeypatch.setattr(market_data, "_ensure_yfinance", lambda: None)
    monkeypatch.setattr(market_data, "YFINANCE_AVAILABLE", True)
    monkeypatch.setattr(market_data, "is_extended_session_open", lambda: True)
    monkeypatch.setattr(
        market_data, "nyse_schedule", lambda *args: pd.DataFrame({"session": [1]})
    )
    monkeypatch.setattr(
        market_data, "get_chart_session_date", lambda: date(2026, 12, 8)
    )
    monkeypatch.setattr(market_data, "get_est_today", lambda: date(2026, 12, 8))
    saved = []
    provider.db = type(
        "DB", (), {"upsert_intraday": lambda self, sym, df, key: saved.append(key)}
    )()
    calls = []
    bars = pd.DataFrame(
        {"Close": [100.0, 101.0]},
        index=pd.DatetimeIndex(
            [_ny("2026-12-08 04:05"), _ny("2026-12-08 10:00")]
        ).tz_convert("UTC"),
    )

    def download(**kwargs):
        calls.append(kwargs)
        if kwargs["interval"] == "1d":
            return pd.DataFrame(
                {"Close": [99.0]}, index=pd.DatetimeIndex(["2026-12-08"], tz="UTC")
            )
        return bars

    monkeypatch.setattr(market_data, "_run_isolated_fetch", download)
    result = provider._fetch_yf_historical_data(
        ["AAPL"], date(2026, 12, 8), date(2026, 12, 8), interval, use_cache=False
    )
    return result, calls, saved


def test_intraday_history_asks_for_extended_hours(monkeypatch):
    result, calls, saved = _fetch("5m", monkeypatch)
    intraday = [c for c in calls if c["interval"] == "5m"]
    assert intraday and all(c.get("prepost") is True for c in intraday)
    # The pre-market bar survives into the series.
    assert _ny("2026-12-08 04:05") in result["AAPL"].index
    # Archived under the extended key, never the regular-only one.
    assert saved == ["5m+ext"]


def test_daily_history_does_not(monkeypatch):
    _, calls, _ = _fetch("1d", monkeypatch)
    assert calls and all(not c.get("prepost") for c in calls)


# --- 4. The history API's trading-hours filter --------------------------------


def _history(points, period="1d", interval="5m", today=date(2026, 12, 8), asked=None, values=None):
    daily_df = pd.DataFrame(
        {"Portfolio Value": [1000.0 + i for i in range(len(points))]},
        index=pd.DatetimeIndex([p.tz_convert("UTC") for p in points]),
    )

    async def fake_cached(**kwargs):
        if asked is not None:
            asked.append((kwargs["start_date"], kwargs["end_date"]))
        return daily_df, {}, {}, "ok"

    data = (
        pd.DataFrame({"Date": [pd.Timestamp("2020-01-01")], "Account": ["A"]}),
        {},
        {},
        set(),
        {},
        {},
        "/tmp/x.db",
        1.0,
    )
    with (
        patch.object(ps, "_get_historical_performance_cached", fake_cached),
        patch.object(ps, "get_chart_session_date", return_value=date(2026, 12, 8)),
        patch.object(ps, "get_est_today", return_value=today),
    ):
        out = asyncio.run(
            ps._calculate_historical_performance_internal(
                currency="USD",
                period=period,
                accounts=None,
                benchmarks=[],
                data=data,
                interval=interval,
            )
        )
    if values is not None:
        values.extend(p["value"] for p in out)
    return [pd.Timestamp(p["date"]).tz_convert(NY) for p in out]


def test_the_1d_series_keeps_the_whole_trading_day():
    kept = _history(
        [
            pd.Timestamp("2026-12-07", tz="UTC"),  # baseline: Monday's close
            _ny("2026-12-08 03:55"),  # before the pre-market
            _ny("2026-12-08 04:00"),
            _ny("2026-12-08 09:30"),
            _ny("2026-12-08 16:00"),
            _ny("2026-12-08 19:30"),  # 00:30 UTC Wednesday: still Tuesday in New York
            _ny("2026-12-08 20:00"),
            _ny("2026-12-08 20:05"),  # after the after-hours
        ]
    )
    intraday = [k for k in kept if k.date() == date(2026, 12, 8)]
    assert [k.strftime("%H:%M") for k in intraday] == [
        "04:00",
        "09:30",
        "16:00",
        "19:30",
        "20:00",
    ]


def test_the_month_is_anchored_on_the_last_regular_close_before_it():
    asked, values = [], []
    kept = _history(
        [
            _ny("2026-11-30 12:00"),
            _ny("2026-11-30 15:30"),  # runs to 16:00: the close
            _ny("2026-11-30 16:00"),  # already an after-hours price
            _ny("2026-11-30 18:30"),  # after hours: would move it
            _ny("2026-11-30 19:30"),  # already 1 December in UTC
            _ny("2026-12-01 04:00"),
            _ny("2026-12-01 09:30"),
            _ny("2026-12-31 16:00"),  # on the 31st the window still reaches the 1st
        ],
        period="mtd",
        interval="30m",
        today=date(2026, 12, 31),
        asked=asked,
        values=values,
    )
    assert asked == [(date(2026, 11, 30), date(2027, 1, 1))]
    assert [k.strftime("%m-%d %H:%M") for k in kept] == [
        "11-30 16:00",
        "12-01 04:00",
        "12-01 09:30",
        "12-31 16:00",
    ]
    assert values[0] == 1001.0  # the 15:30 bar, not the 16:00 one


# --- 1M, 3M and 6M in half-hour and hourly steps -----------------------------


@pytest.mark.parametrize("period, interval", [("1m", "30m"), ("3m", "1h"), ("6m", "1h")])
def test_the_fine_steps_start_where_the_daily_graph_does(period, interval):
    """The baseline is the daily frame's own close for the day before the
    window, not the last bar's price, or every return on the graph would
    disagree with the daily one."""
    asked, values = [], []
    # _history returns one frame for both requests, so 16:00 on the baseline day
    # is the daily row there and the bar before it is the last one of the session.
    today = date(2026, 12, 8)
    probe = []
    _history([_ny("2026-01-02 12:00")], period, interval, today, asked=probe)
    start = probe[-1][0]
    kept = _history(
        [
            _ny(f"{start} 15:30"),
            _ny(f"{start} 16:00"),
            _ny("2026-12-07 10:00"),
            _ny("2026-12-08 10:00"),
        ],
        period,
        interval,
        today,
        asked=asked,
        values=values,
    )
    # The daily request comes first and spans the whole ledger, as a client's
    # own daily request does, so the two share one cache entry.
    assert asked[0][0] == date(2020, 1, 1)
    assert asked[1][0] == start
    assert kept[0] == _ny(f"{start} 16:00")
    assert values[0] == 1001.0  # the daily row's value, not the 15:30 bar's


def test_the_baseline_carries_the_official_close_on_the_bars_scale():
    close = _ny("2026-11-06 16:00")
    bars = pd.DataFrame(
        {
            "Portfolio Value": [990.0, 1000.0, 1010.0],
            "Portfolio Accumulated Gain": [1.0, 1.1, 1.111],
            "SPY Price": [499.0, 500.0, 505.0],
            "SPY Accumulated Gain": [1.0, 1.2, 1.212],
        },
        index=pd.DatetimeIndex(
            [_ny("2026-11-06 14:30"), _ny("2026-11-06 15:30"), _ny("2026-11-09 09:30")]
        ).tz_convert("UTC"),
    )
    daily = pd.DataFrame(
        {
            "Portfolio Value": [1005.0],
            "Portfolio Accumulated Gain": [7.0],
            "SPY Price": [502.5],
            "SPY Accumulated Gain": [9.0],
        },
        index=pd.DatetimeIndex([close]).tz_convert("UTC"),
    )
    day = date(2026, 11, 6)
    row = ps._anchor_at_daily_close(bars, daily, day, close, ["SPY"]).iloc[0]
    assert row["Portfolio Value"] == 1005.0
    assert row["Portfolio Accumulated Gain"] == pytest.approx(1.1 * 1.005)
    assert row["SPY Price"] == 502.5
    assert row["SPY Accumulated Gain"] == pytest.approx(1.2 * 1.005)

    # In baht the daily row was converted at 33.0 and the last bar at 33.66: the
    # official close, at the bar's rate.
    pair = lambda stamp, rate: {  # noqa: E731
        "THB=X": pd.DataFrame({"price": [rate]}, index=pd.DatetimeIndex([stamp]))
    }
    daily_fx = pair(pd.Timestamp("2026-11-06", tz="UTC"), 33.0)
    scale = ps._fx_scale("THB", daily_fx, pair(_ny("2026-11-06 15:00"), 33.66), close)
    assert scale == pytest.approx(1.02)
    row = ps._anchor_at_daily_close(bars, daily, day, close, ["SPY"], scale).iloc[0]
    assert row["Portfolio Value"] == pytest.approx(1005.0 * 1.02)
    assert row["Portfolio Accumulated Gain"] == pytest.approx(1.1 * 1.005 * 1.02)
    assert row["SPY Price"] == 502.5
    # The rate quoted after the close is not the close's.
    assert ps._fx_scale("THB", daily_fx, pair(close, 40.0), close) is None
    # Without a rate the last bar stands.
    row = ps._anchor_at_daily_close(bars, daily, day, close, ["SPY"], None).iloc[0]
    assert row["Portfolio Value"] == 1000.0
    assert row["Portfolio Accumulated Gain"] == 1.1

    # Nothing usable: the caller falls back to the last bar.
    assert ps._anchor_at_daily_close(bars, None, day, close, []) is None
    assert ps._anchor_at_daily_close(bars, daily, date(2026, 11, 5), close, []) is None
    assert (
        ps._anchor_at_daily_close(bars, daily.assign(**{"Portfolio Value": 0.0}), day, close, [])
        is None
    )


def _bars(days, price=100.0):
    index = pd.DatetimeIndex([_ny(f"{d} 10:00") for d in days]).tz_convert("UTC")
    return pd.DataFrame({"price": [price + i for i in range(len(days))]}, index=index)


def test_a_partial_intraday_archive_is_not_used():
    covers = market_data._intraday_archive_covers
    start = date(2026, 11, 2)
    whole = [d.date() for d in pd.bdate_range("2026-11-02", "2026-12-04")]
    assert covers(_bars(whole), start)
    # Last week only.
    assert not covers(_bars(whole[-5:]), start)
    # A hole in the middle.
    assert not covers(_bars(whole[:3] + whole[-5:]), start)
    # Bars saved before and after a 2-for-1 split.
    split = _bars(whole)
    split.iloc[10:, 0] /= 2
    assert not covers(split, start)
    # A long weekend is not a hole.
    assert covers(_bars([date(2026, 11, 25), date(2026, 11, 30)]), date(2026, 11, 25))


def test_a_deposit_off_the_intraday_grid_lands_on_its_next_point():
    """Transactions are dated at midnight UTC. A Monday's or a Saturday's falls
    between the grid's bars, and used to be lost: the money read as a gain."""
    from portfolio_cashflows import _calculate_daily_net_cash_flow_vectorized

    grid = pd.DatetimeIndex(
        [
            _ny("2026-12-03 16:00"),  # Thursday
            _ny("2026-12-03 19:00"),  # Friday 4 December at midnight UTC
            _ny("2026-12-04 10:00"),
            _ny("2026-12-07 04:00"),  # Monday
            _ny("2026-12-07 10:00"),
        ]
    ).tz_convert("UTC")
    dates = ["2026-12-01", "2026-12-04", "2026-12-05", "2026-12-07"]
    amounts = [1.0, 10.0, 100.0, 1000.0]
    txs = pd.DataFrame(
        {
            "Date": pd.to_datetime(dates),
            "Type": "deposit",
            "Symbol": "$CASH",
            "Quantity": amounts,
            "Price/Share": 1.0,
            "Total Amount": amounts,
            "Commission": 0.0,
            "Account": "A",
            "To Account": None,
            "Local Currency": "USD",
            "Split Ratio": None,
            "Note": "",
            "original_index": range(4),
        }
    )
    flows, _ = _calculate_daily_net_cash_flow_vectorized(
        grid, txs, "USD", {}, "USD", None, {}, {}
    )
    assert list(flows.index) == list(grid)
    assert flows.tolist() == [1.0, 10.0, 0.0, 1100.0, 0.0]

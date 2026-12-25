"""Phase 14e: portfolio_history.calculate_historical_performance in Rust
(rust/investa_core/src/ph_performance.rs) against the original frozen in
tests/reference/portfolio_history.py.

A deterministic fake market provider serves daily and intraday prices and
FX (with fetch-failure flags), and benchmark frames that are missing, empty,
or lack a usable column — the original reuses the previous benchmark's
series then, or raises when there is none, and so must the port. Requests
cover every interval, invalid intervals and date orders, benchmark lists of
every shape, account filters that keep, empty and void the ledger (an empty
effective ledger raises UnboundLocalError in the original), the daily cache
with and without a source path, and past dates only for intraday (the grid
clips to "now"). Each side gets its own L1 cache directory. The whole result
and the logs, with timings and directories masked, must agree.
"""

import logging
import os
import sys
from datetime import date

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

import config  # noqa: E402
import market_db  # noqa: E402
import portfolio_history as new  # noqa: E402
from reference import portfolio_history as ref  # noqa: E402
from test_rust_history_daily_parity import _inputs  # noqa: E402
from test_rust_history_helpers_parity import FakeFunds  # noqa: E402
from test_rust_market_db_parity import call  # noqa: E402

TODAY = date(2024, 6, 17)
TIMING = ("Calc Time", "Pool finished in", "1D Graph Clip")


class FakeProvider:
    def __init__(self, seed, flavour):
        self.seed, self.flavour = seed, flavour

    def _frame(self, rng, start, end, interval, col="price"):
        freq = {"1d": "B", "1h": "h", "5m": "5min"}.get(interval, "B")
        idx = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq=freq, tz="UTC" if rng.random() < 0.7 else None)
        if interval != "1d":
            idx = idx[(idx.hour >= 14) & (idx.hour <= 20)]
        return pd.DataFrame({col: 100 + np.cumsum(rng.normal(0, 1, len(idx)))}, index=idx)

    def get_historical_data(self, symbols_yf, start_date, end_date, interval="1d", use_cache=True, cache_key=None, integrity_check_symbols=None):
        rng = np.random.default_rng(self.seed + len(symbols_yf) + (interval != "1d"))
        out = {}
        for s in sorted(symbols_yf):
            if s == "DIA":
                continue
            col = "Volume" if (s == "QQQ" and self.flavour == "bad-bench") else str(rng.choice(["price", "Close", "Adj Close"]))
            out[s] = self._frame(rng, start_date, end_date, interval, col)
        if "IWM" in out:
            out["IWM"] = out["IWM"].iloc[0:0]  # an empty benchmark frame
        return out, self.flavour == "fail"

    def get_historical_fx_rates(self, fx_pairs_yf, start_date, end_date, interval="1d", use_cache=True, cache_key=None):
        rng = np.random.default_rng(self.seed + 7 + (interval != "1d"))
        return {p: self._frame(rng, start_date, end_date, interval) for p in sorted(fx_pairs_yf)}, False


def _masked(out, *dirs):
    result, logs, warned = out
    clean = []
    for lv, msg in logs:
        for d in dirs:
            msg = msg.replace(str(d), "<dir>")
        if any(t in msg for t in TIMING):
            msg = msg.split(":")[0]
        clean.append((lv, msg))
    return result, clean, warned


@pytest.fixture(autouse=True)
def _fixed(monkeypatch):
    monkeypatch.setattr(logging, "basicConfig", lambda **kw: None)
    monkeypatch.setattr(market_db, "MarketDatabase", FakeFunds)
    FakeFunds.mode = "ok"
    for mod in (new, ref):
        monkeypatch.setattr(mod, "get_latest_trading_date", lambda: date(2024, 6, 14))
        monkeypatch.setattr(mod, "get_est_today", lambda: TODAY)


@pytest.mark.parametrize("seed", range(8))
def test_historical_performance_matches(caplog, monkeypatch, tmp_path, seed):
    rng = np.random.default_rng(15500 + seed)
    for trial in range(6):
        txs, *_ = _inputs(rng)
        interval = str(rng.choice(["D", "1d", "W", "ME", "M", "1h", "5m", "bad"]))
        start, end = date(2024, 2, 1), date(2024, 6, 20)
        if interval in ("1h", "5m"):
            start, end = date(2024, 6, 10), date(2024, 6, 14)
        if rng.random() < 0.05:
            start, end = end, start
        benchmarks = [["SPY"], ["spy ", 5], "SPY", [], ["SPY", "QQQ", "DIA", "IWM"], ["QQQ", "SPY"]][int(rng.integers(0, 6))]
        include = [None, ["IBKR"], ["SCBS", "Kim Eng"], ["Nowhere"]][int(rng.integers(0, 4))]
        flavour = str(rng.choice(["plain", "plain", "fail", "bad-bench"]))
        csv = tmp_path / f"{seed}_{trial}.csv"
        csv.write_text("x")
        path = [None, str(csv)][int(rng.integers(0, 2))]
        outs = []
        for side, mod in (("a", ref), ("b", new)):
            d = tmp_path / f"{trial}{side}"
            d.mkdir()
            monkeypatch.setattr(config, "get_app_cache_dir", lambda d=d: str(d))
            provider = FakeProvider(seed * 10 + trial, flavour)
            monkeypatch.setattr(mod, "get_shared_mdp", lambda **kw: provider)
            out = call(
                lambda: mod.calculate_historical_performance(
                    txs.copy(), None, {3}, {3: "skipped"}, start, end, interval, benchmarks, "USD",
                    {"SCBS": "THB"}, "USD", use_daily_results_cache=bool(trial % 2), num_processes=1,
                    include_accounts=include, manual_overrides_dict={"AAPL": {"price": 3.0}},
                    original_csv_file_path=path,
                ),
                caplog,
            )  # fmt: skip
            outs.append(_masked(out, d))
        assert outs[0] == outs[1], (seed, trial, interval, benchmarks, include, flavour)


@pytest.mark.parametrize("case", ["empty_ledger", "stale_benchmark", "first_benchmark_unusable"])
def test_unbound_variable_quirks_match(caplog, monkeypatch, tmp_path, case):
    """The original's two unbound-variable paths, kept (see the port doc)."""
    txs, *_ = _inputs(np.random.default_rng(99))
    benchmarks = {"empty_ledger": ["SPY"], "stale_benchmark": ["SPY", "QQQ"], "first_benchmark_unusable": ["QQQ", "SPY"]}[case]
    exclude = ["IBKR", "SCBS", "KIM ENG"] if case == "empty_ledger" else None
    outs = []
    for side, mod in (("a", ref), ("b", new)):
        d = tmp_path / side
        d.mkdir()
        monkeypatch.setattr(config, "get_app_cache_dir", lambda d=d: str(d))
        provider = FakeProvider(5, "bad-bench")
        monkeypatch.setattr(mod, "get_shared_mdp", lambda **kw: provider)
        out = call(
            lambda: mod.calculate_historical_performance(
                txs.copy(), None, set(), {}, date(2024, 2, 1), date(2024, 6, 20), "1d", benchmarks, "USD",
                {}, "USD", use_daily_results_cache=False, num_processes=1, exclude_accounts=exclude,
            ),
            caplog,
        )  # fmt: skip
        outs.append(_masked(out, d))
    assert outs[0] == outs[1]
    if case != "stale_benchmark":
        assert outs[1][0][0] == "raised" and outs[1][0][1] == "UnboundLocalError", outs[1][0]


@pytest.mark.parametrize(
    "interval, expected",
    [("W", "1d"), ("M", "1d"), ("ME", "1d"), ("D", "1d"), ("1d", "1d"), ("5m", "5m"), ("1h", "1h")],
)
def test_benchmarks_are_fetched_daily_unless_intraday(monkeypatch, tmp_path, interval, expected):
    """A weekly or monthly history resamples daily prices; Yahoo rejects "W"
    and "M", so asking for them returned no benchmark at all."""
    seen = []

    class Recording(FakeProvider):
        def get_historical_data(self, symbols_yf, *args, **kwargs):
            if list(symbols_yf) == ["SPY"]:
                seen.append(kwargs.get("interval"))
            return super().get_historical_data(symbols_yf, *args, **kwargs)

    txs, *_ = _inputs(np.random.default_rng(15600))
    start, end = (date(2024, 6, 10), date(2024, 6, 14)) if expected != "1d" else (date(2024, 2, 1), date(2024, 6, 14))
    monkeypatch.setattr(config, "get_app_cache_dir", lambda: str(tmp_path))
    for mod in (ref, new):
        seen.clear()
        monkeypatch.setattr(mod, "get_shared_mdp", lambda **kw: Recording(1, "plain"))
        mod.calculate_historical_performance(
            txs.copy(), None, set(), {}, start, end, interval, ["SPY"], "USD", {"SCBS": "THB"}, "USD",
            use_daily_results_cache=False, num_processes=1,
        )  # fmt: skip
        assert seen == [expected], (mod.__name__, seen)


def test_an_index_stamped_on_the_half_hour_keeps_its_own_prices(monkeypatch, tmp_path):
    """Yahoo stamps an index's hourly bars 09:30, 10:30. On the hourly grid an
    exact match finds none of them, and a line drawn between the few that do
    match is not the index."""
    txs, *_ = _inputs(np.random.default_rng(99))
    bars = pd.date_range("2024-06-10 13:30", "2024-06-14 19:30", freq="h", tz="UTC")
    bars = bars[(bars.hour >= 13) & (bars.hour <= 19)]
    index = pd.Series(100.0 + np.arange(len(bars)) % 7, index=bars)

    class Provider(FakeProvider):
        def get_historical_data(self, *args, **kwargs):
            out, failed = super().get_historical_data(*args, **kwargs)
            if kwargs.get("interval", "1d") != "1d":
                out["^GSPC"] = index.to_frame("price")
            return out, failed

    monkeypatch.setattr(config, "get_app_cache_dir", lambda: str(tmp_path))
    monkeypatch.setattr(new, "get_shared_mdp", lambda **kw: Provider(5, "plain"))
    frame = new.calculate_historical_performance(
        txs.copy(), None, set(), {}, date(2024, 6, 10), date(2024, 6, 14), "1h", ["^GSPC"], "USD",
        {"SCBS": "THB"}, "USD", use_daily_results_cache=False, num_processes=1,
        include_accounts=None, manual_overrides_dict={}, original_csv_file_path=None,
    )[0]  # fmt: skip
    prices = frame["^GSPC Price"].dropna()
    if prices.index.tz is None:
        prices.index = prices.index.tz_localize("UTC")
    prices = prices[prices.index >= bars[0]]
    assert len(prices) > 20
    expected = index.reindex(prices.index, method="ffill")
    np.testing.assert_allclose(prices.to_numpy(), expected.to_numpy())


def test_the_hourly_grid_holds_the_regular_close(monkeypatch, tmp_path):
    """Yahoo's hourly stock bars run 09:30 ... 15:30 in the session and on the
    hour outside it. A grid on the hour all day never shows the 16:00 close:
    15:00 is the price at 15:30, and 16:00 is already after hours."""
    txs, *_ = _inputs(np.random.default_rng(99))
    monkeypatch.setattr(config, "get_app_cache_dir", lambda: str(tmp_path))
    monkeypatch.setattr(new, "get_shared_mdp", lambda **kw: FakeProvider(5, "plain"))
    # The New York clocks go forward on 10 Mar 2024: one session on each side.
    frame = new.calculate_historical_performance(
        txs.copy(), None, set(), {}, date(2024, 3, 8), date(2024, 3, 12), "1h", ["^GSPC"], "USD",
        {"SCBS": "THB"}, "USD", use_daily_results_cache=False, num_processes=1,
        include_accounts=None, manual_overrides_dict={}, original_csv_file_path=None,
    )[0]  # fmt: skip
    index = frame.index if frame.index.tz is not None else frame.index.tz_localize("UTC")
    ny = index.tz_convert("America/New_York")
    expected = (
        [f"{h:02d}:00" for h in range(4, 10)]
        + [f"{h:02d}:30" for h in range(9, 16)]
        + [f"{h:02d}:00" for h in range(16, 21)]
    )
    for day in (date(2024, 3, 8), date(2024, 3, 11)):
        assert [t.strftime("%H:%M") for t in ny if t.date() == day] == expected

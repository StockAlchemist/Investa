"""Estimating a provident-fund sub-policy from its retail twin.

The ledger states the real unit price once a month. The twin supplies only the
movement in between, so the rules worth pinning are: contribution prices survive
exactly, the retail level never leaks through, and a twin that stops fitting
produces no estimate instead of a wrong one. All prices here are made up.
"""

import os
import sqlite3
import sys
from datetime import date, timedelta

import pytest

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

import config  # noqa: E402
import fund_nav_estimate as fne  # noqa: E402
from market_db import MarketDatabase  # noqa: E402
from server import refresh_worker  # noqa: E402

CODE = "ES-GQG"
MONDAY = date(2026, 3, 2)


@pytest.fixture
def db(tmp_path):
    database = MarketDatabase(str(tmp_path / "market_test.db"))
    with database._get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS fund_nav (
                fund_code TEXT NOT NULL, date TEXT NOT NULL, nav REAL NOT NULL,
                currency TEXT, source TEXT NOT NULL,
                PRIMARY KEY (fund_code, date))
            """
        )
    return database


def _weekdays(first, count):
    days = []
    while len(days) < count:
        if first.weekday() < 5:
            days.append(first)
        first += timedelta(days=1)
    return days


def _retail(count=20, start=10.0, step=0.1):
    """Mon 02 Mar 2026 = 10.0, then +0.1 every weekday."""
    return [(d, start + step * i) for i, d in enumerate(_weekdays(MONDAY, count))]


def _prices(rows):
    return {d: p for source in rows.values() for d, p in source}


def test_price_follows_the_previous_retail_day_at_the_contribution_ratio():
    # Bought Wed 04 Mar at 8.08, against Tuesday's 10.1: ratio 0.8.
    rows = fne.estimate_series([(date(2026, 3, 4), 8.08)], _retail(5), date(2026, 3, 6))

    assert rows["ledger"] == [("2026-03-04", 8.08)]
    assert dict(rows["estimate"]) == pytest.approx(
        {"2026-03-05": 10.2 * 0.8, "2026-03-06": 10.3 * 0.8}
    )


def test_newest_retail_nav_prices_the_next_business_day_but_not_the_future():
    bought = [(date(2026, 3, 4), 8.08)]
    retail = _retail(5)  # ends Fri 06 Mar

    on_sunday = fne.estimate_series(bought, retail, date(2026, 3, 8))
    on_monday = fne.estimate_series(bought, retail, date(2026, 3, 9))

    assert on_sunday["estimate"][-1][0] == "2026-03-06"
    assert on_monday["estimate"][-1] == ("2026-03-09", pytest.approx(10.4 * 0.8))


def test_ratio_moves_evenly_between_contributions_and_then_holds():
    retail = [(d, 10.0) for d, _ in _retail(15)]
    bought = [(date(2026, 3, 4), 8.00), (date(2026, 3, 14), 8.10)]

    prices = _prices(fne.estimate_series(bought, retail, date(2026, 3, 20)))

    assert prices["2026-03-09"] == pytest.approx(8.05)
    assert prices["2026-03-14"] == 8.10
    assert prices["2026-03-20"] == pytest.approx(8.10)


def test_nothing_is_estimated_across_a_ratio_that_jumped():
    retail = [(d, 10.0) for d, _ in _retail(20)]
    bought = [
        (date(2026, 3, 4), 8.0),
        (date(2026, 3, 11), 8.0),
        (date(2026, 3, 18), 9.0),  # 12% off: a typo, or a different fund
    ]
    rows = fne.estimate_series(bought, retail, date(2026, 3, 27))

    assert rows["ledger"][-1] == ("2026-03-18", 9.0)
    assert rows["estimate"][-1][0] == "2026-03-10"


def test_contributions_older_than_the_retail_fund_keep_their_own_price():
    bought = [(date(2026, 1, 5), 7.5), (date(2026, 3, 4), 8.08)]
    rows = fne.estimate_series(bought, _retail(5), date(2026, 3, 6))

    assert rows["ledger"][0] == ("2026-01-05", 7.5)
    assert rows["estimate"][0][0] == "2026-03-05"


def test_refresh_replaces_the_series_and_marks_the_estimate(db):
    db.upsert_fund_nav(CODE, [("2020-01-02", 99.0)])  # wrong instrument, old run

    def run(bought, today):
        return fne.refresh_estimates(
            db=db,
            today=today,
            fetch=lambda _twin: _retail(5),
            contributions=lambda _code: bought,
        )

    bought = [(date(2026, 3, 4), 8.08)]
    assert run(bought, date(2026, 3, 6)) == {CODE: 4}
    assert run(bought, date(2026, 3, 6)) == {}
    assert db.get_fund_nav_coverage()[CODE] == ("2026-03-04", "2026-03-06", 3)
    assert db.get_latest_fund_navs()[CODE][1] == pytest.approx(8.24)
    assert fne.estimated_as_of(db) == {CODE: "2026-03-06"}

    # A contribution on the newest day is a real price, not an estimate.
    run([*bought, (date(2026, 3, 6), 8.25)], date(2026, 3, 6))
    assert db.get_latest_fund_navs()[CODE] == ("2026-03-06", 8.25)
    assert fne.estimated_as_of(db) == {}


def test_a_failed_fetch_leaves_the_stored_series_alone(db):
    db.replace_fund_nav(CODE, {"estimate": [("2026-03-05", 8.16)]})

    def fail(_twin):
        raise fne.RetailNavError("down")

    changed = fne.refresh_estimates(
        db=db,
        today=date(2026, 3, 6),
        fetch=fail,
        contributions=lambda _code: [(date(2026, 3, 4), 8.08)],
    )
    assert changed == {}
    assert db.get_latest_fund_navs()[CODE] == ("2026-03-05", 8.16)


def test_nobody_holding_it_means_no_request(db):
    def unexpected(_twin):
        raise AssertionError("fetched for a fund nobody holds")

    assert (
        fne.refresh_estimates(db=db, fetch=unexpected, contributions=lambda _c: [])
        == {}
    )


def test_contributions_are_read_from_every_ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "get_app_data_dir", lambda: str(tmp_path))
    for user, rows in {
        "one": [("2026-03-04 00:00:00", "Buy", "ES-GQG", 8.08)],
        "two": [
            ("2026-02-04", "Buy", "es-gqg", 8.0),
            ("2026-02-05", "Sell", "ES-GQG", 1.0),
            ("2026-02-06", "Buy", "AAPL", 2.0),
            ("2026-02-07", "Buy", "ES-GQG", None),
        ],
    }.items():
        folder = tmp_path / config.USERS_DIR / user
        folder.mkdir(parents=True)
        conn = sqlite3.connect(folder / config.PORTFOLIO_DB_FILENAME)
        conn.execute(
            'CREATE TABLE transactions (Date TEXT, Type TEXT, Symbol TEXT, "Price/Share" REAL)'
        )
        conn.executemany("INSERT INTO transactions VALUES (?, ?, ?, ?)", rows)
        conn.commit()
        conn.close()

    assert fne.load_contributions("ES-GQG") == [
        (date(2026, 2, 4), 8.0),
        (date(2026, 3, 4), 8.08),
    ]


class _Response:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


def test_retail_nav_is_parsed_oldest_first(monkeypatch):
    navs = [
        {"date": "2026-03-03T00:00:00Z", "value": 10.1},
        {"date": "2026-03-02T00:00:00Z", "value": 10.0},
        {"date": "2026-03-04T00:00:00Z", "value": 0},
        {"date": "2026-03-05T00:00:00Z", "value": None},
    ]
    monkeypatch.setattr(
        fne.requests, "get", lambda *_a, **_k: _Response({"data": {"navs": navs}})
    )
    assert fne.fetch_retail_nav("X") == [
        (date(2026, 3, 2), 10.0),
        (date(2026, 3, 3), 10.1),
    ]


def test_an_unexpected_answer_is_an_error_not_an_empty_series(monkeypatch):
    monkeypatch.setattr(fne.requests, "get", lambda *_a, **_k: _Response({"data": {}}))
    with pytest.raises(fne.RetailNavError):
        fne.fetch_retail_nav("X")


def test_worker_still_estimates_when_the_top_up_fails(monkeypatch):
    def broken():
        raise RuntimeError("SEC down")

    monkeypatch.setattr("fund_nav_sync.top_up", broken)
    monkeypatch.setattr("fund_nav_estimate.refresh_estimates", lambda: {CODE: 3})
    assert refresh_worker._refresh_fund_navs_sync() == 3

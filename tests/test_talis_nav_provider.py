"""Tests for the Talis NAV page reader and its place in the fund NAV sync.

Talis's page is scraped, so the fixture is the real markup (trimmed). What is
under test is what would otherwise go wrong quietly: day-first dates with no
zero padding, comma thousands, `N/A` offer/bid, footer rows that are also
table rows, and the SEC staying the first choice.
"""

import os
import sys
from datetime import date

import pytest

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

import fund_nav_sync  # noqa: E402
from market_db import MarketDatabase  # noqa: E402
from sec_thailand_provider import FundMatch, SECThailandNotConfiguredError  # noqa: E402
from talis_nav_provider import (  # noqa: E402
    TalisNavError,
    TalisNavProvider,
    parse_nav_table,
)

FIXTURE = os.path.join(
    os.path.dirname(__file__), "fixtures", "talis_nav_table_40052.html"
)


@pytest.fixture
def page():
    with open(FIXTURE, encoding="utf-8") as fh:
        return fh.read()


# --- parsing ---------------------------------------------------------------


def test_rows_come_back_oldest_first_with_day_first_dates(page):
    rows = parse_nav_table(page)
    assert [r["date"] for r in rows] == [
        "2025-12-08",  # 8/12/2025: 08 Dec, not 12 Aug
        "2026-09-10",  # 10/9/2026: one-digit month, no padding
        "2026-12-04",
        "2026-12-08",
    ]


def test_nav_is_the_per_unit_value_not_net_assets(page):
    latest = parse_nav_table(page)[-1]
    assert latest["nav"] == pytest.approx(11.2489)
    assert latest["net_asset"] == pytest.approx(109_671_214.26)
    assert latest["offer"] == pytest.approx(11.2490)


def test_na_offer_and_bid_on_the_inception_day_are_none(page):
    first = parse_nav_table(page)[0]
    assert first["nav"] == pytest.approx(9.9990)
    assert first["offer"] is None and first["bid"] is None


def test_footer_and_header_rows_are_not_navs(page):
    # 4 data rows; the thead and two disclaimer rows are skipped.
    assert len(parse_nav_table(page)) == 4


def test_a_changed_layout_yields_nothing_rather_than_guesses():
    assert parse_nav_table("<html><body><p>Maintenance</p></body></html>") == []
    # A US-style date or a non-numeric NAV is not read.
    assert parse_nav_table("<tr><td>31/13/2026</td><td>1.0</td></tr>") == []
    assert parse_nav_table("<tr><td>1/2/2026</td><td>-</td></tr>") == []


def test_fetch_filters_to_the_window(page, monkeypatch):
    provider = TalisNavProvider()
    monkeypatch.setattr(provider, "_get_page", lambda code: page)
    rows = provider.fetch_nav("40052", date(2026, 9, 1), date(2026, 12, 5))
    assert [r["date"] for r in rows] == ["2026-09-10", "2026-12-04"]


# --- in the sync -----------------------------------------------------------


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
        conn.commit()
    return database


class EmptySEC:
    """The SEC as it behaves for TLUS500RMF: resolves, publishes nothing."""

    def __init__(self, rows=None, configured=True):
        self.rows = rows or []
        self.configured = configured
        self.asked = []

    def resolve_fund(self, code):
        if not self.configured:
            raise SECThailandNotConfiguredError("no key")
        return FundMatch("M1027_2568", None, "abbr", {}, [])

    def fetch_nav(self, proj_id, start, end, fund_class_name=None):
        self.asked.append(proj_id)
        return list(self.rows)


class FakeTalis:
    def __init__(self, rows=None, fail=False):
        self.rows = (
            rows if rows is not None else [{"date": "2026-12-08", "nav": 11.2489}]
        )
        self.fail = fail
        self.calls = []

    def fetch_nav(self, talis_code, start, end):
        self.calls.append((talis_code, start, end))
        if self.fail:
            raise TalisNavError("HTTP 503")
        return list(self.rows)


def _stored(db, code):
    with db._get_connection() as conn:
        return conn.execute(
            "SELECT date, nav, source FROM fund_nav WHERE fund_code = ? ORDER BY date",
            (code,),
        ).fetchall()


def test_talis_fills_in_when_the_sec_publishes_nothing(db):
    db.upsert_fund_nav("TLUS500RMF", [("2026-12-01", 11.4542)], source="talis")
    talis = FakeTalis()

    written = fund_nav_sync.top_up(
        today=date(2026, 12, 9), db=db, provider=EmptySEC(), talis=talis
    )

    assert written == {"TLUS500RMF": 1}
    assert talis.calls[0][0] == "40052"
    assert ("2026-12-08", 11.2489, "talis") in [
        tuple(r) for r in _stored(db, "TLUS500RMF")
    ]


def test_talis_fills_only_the_dates_past_the_secs_newest_nav(db):
    """The SEC runs about two weeks late; Talis supplies the tail, no more."""
    db.upsert_fund_nav("TLUS500RMF", [("2026-11-20", 11.40)])
    sec = EmptySEC(
        rows=[
            {"date": "2026-11-24", "nav": 11.41},
            {"date": "2026-11-25", "nav": 11.42},
        ]
    )
    talis = FakeTalis(
        rows=[
            {"date": "2026-11-25", "nav": 99.0},  # SEC has it: not Talis's to write
            {"date": "2026-11-26", "nav": 11.43},
            {"date": "2026-12-08", "nav": 11.2489},
        ]
    )

    written = fund_nav_sync.top_up(
        today=date(2026, 12, 9), db=db, provider=sec, talis=talis
    )

    assert written == {"TLUS500RMF": 4}
    stored = {r[0]: (r[1], r[2]) for r in _stored(db, "TLUS500RMF")}
    assert stored["2026-11-25"] == (11.42, "sec_th")
    assert stored["2026-11-26"] == (11.43, "talis")
    assert stored["2026-12-08"] == (11.2489, "talis")


def test_the_sec_replaces_a_talis_day_once_it_publishes_it(db):
    db.upsert_fund_nav("TLUS500RMF", [("2026-12-08", 11.2489)], source="talis")
    sec = EmptySEC(rows=[{"date": "2026-12-08", "nav": 11.2489}])

    fund_nav_sync.top_up(
        today=date(2026, 12, 9), db=db, provider=sec, talis=FakeTalis(rows=[])
    )

    assert _stored(db, "TLUS500RMF")[-1][2] == "sec_th"


def test_talis_still_runs_without_an_sec_key(db):
    db.upsert_fund_nav("TLUS500RMF", [("2026-12-01", 11.4542)])
    talis = FakeTalis()

    written = fund_nav_sync.top_up(
        today=date(2026, 12, 9),
        db=db,
        provider=EmptySEC(configured=False),
        talis=talis,
    )

    assert written == {"TLUS500RMF": 1}


def test_funds_without_a_talis_code_never_reach_talis(db):
    db.upsert_fund_nav("SCBRM1", [("2026-12-01", 15.0)])
    talis = FakeTalis()

    assert (
        fund_nav_sync.top_up(
            today=date(2026, 12, 9), db=db, provider=EmptySEC(), talis=talis
        )
        == {}
    )
    assert talis.calls == []


def test_a_broken_talis_page_writes_nothing(db):
    db.upsert_fund_nav("TLUS500RMF", [("2026-12-01", 11.4542)])

    written = fund_nav_sync.top_up(
        today=date(2026, 12, 9), db=db, provider=EmptySEC(), talis=FakeTalis(fail=True)
    )

    assert written == {}
    assert len(_stored(db, "TLUS500RMF")) == 1

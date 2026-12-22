"""The bulk review workers must not act on a profile Yahoo failed to return,
and saving a review must not erase the stock's intrinsic value.

A rate-limited fetch comes back as an almost empty dict. Read as a profile it
looked like a new fiscal period, so the worker queued a paid review built from
nothing that would have replaced a good one.
"""

import os
import sqlite3
import sys
from datetime import datetime, timezone
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

import ai_review_batch  # noqa: E402
import ai_review_profiles as profiles  # noqa: E402
import ai_review_worker  # noqa: E402
import ai_review_worker_russell2000  # noqa: E402
import config  # noqa: E402
import db_utils  # noqa: E402

PERIOD = {"lastFiscalYearEnd": 1719705600, "mostRecentQuarter": 1727654400}
GOOD = {**PERIOD, "symbol": "ACME", "quoteType": "EQUITY", "marketCap": 1e9}
# What a delisted ticker looks like: Yahoo answered, with nothing to review.
DEAD = {"symbol": "HPY", "quoteType": "NONE", "a": 1, "b": 2, "c": 3}
WORKERS = [ai_review_worker, ai_review_worker_russell2000]


def _now():
    return datetime.now(timezone.utc).isoformat()


def _failed(symbol=None):
    return {"trailingPegRatio": None, "_fetch_timestamp": _now()}


def _mdp(answer):
    return NS(get_fundamental_data=lambda symbol, force_refresh=False: answer(symbol))


@pytest.fixture(autouse=True)
def no_delay(monkeypatch):
    monkeypatch.setattr(profiles, "FETCH_DELAY_SECONDS", 0)


def test_only_profiles_with_a_fiscal_period_are_returned():
    answers = {"ACME": GOOD, "HPY": DEAD, "FAIL": _failed(), "NONE": None}
    fetch = profiles.ProfileFetcher(_mdp(answers.get), sleep=lambda s: None)
    assert fetch.get("ACME") == GOOD
    assert [fetch.get(s) for s in ("HPY", "FAIL", "NONE")] == [None] * 3


def test_a_run_of_empty_answers_stops_the_pass():
    fetch = profiles.ProfileFetcher(_mdp(_failed), sleep=lambda s: None)
    for _ in range(profiles.MAX_EMPTY_IN_A_ROW - 1):
        assert fetch.get("X") is None
    with pytest.raises(profiles.YahooUnavailable):
        fetch.get("X")


def test_a_run_of_dead_tickers_does_not_stop_the_pass():
    asked = []

    def get(symbol, force_refresh=False):
        asked.append((symbol, force_refresh))
        return GOOD if symbol == profiles.PROBE_SYMBOL else _failed()

    fetch = profiles.ProfileFetcher(NS(get_fundamental_data=get), sleep=lambda s: None)
    for _ in range(profiles.MAX_EMPTY_IN_A_ROW * 2):
        assert fetch.get("DEAD") is None
    # The probe must bypass the cache, or it proves nothing about Yahoo.
    assert asked.count((profiles.PROBE_SYMBOL, True)) == 2


@pytest.mark.parametrize(
    "answer, resets",
    [
        ({**DEAD, "_fetch_timestamp": "now"}, True),  # Yahoo answered
        ({**GOOD, "_fetch_timestamp": "2026-01-01T00:00:00+00:00"}, False),  # cache
    ],
)
def test_only_a_live_answer_resets_the_run(answer, resets):
    def get(symbol):
        if symbol != "MID":
            return _failed()
        stamp = answer["_fetch_timestamp"]
        return {**answer, "_fetch_timestamp": _now() if stamp == "now" else stamp}

    fetch = profiles.ProfileFetcher(_mdp(get), sleep=lambda s: None)
    for _ in range(profiles.MAX_EMPTY_IN_A_ROW - 1):
        fetch.get("X")
    fetch.get("MID")
    if resets:
        assert fetch.get("X") is None
    else:
        with pytest.raises(profiles.YahooUnavailable):
            fetch.get("X")


def test_only_live_fetches_are_paced():
    slept = []
    fresh = profiles.ProfileFetcher(
        _mdp(lambda s: {**GOOD, "_fetch_timestamp": _now()}), sleep=slept.append
    )
    fresh.get("ACME")
    assert len(slept) == 1
    cached = {**GOOD, "_fetch_timestamp": "2026-01-01T00:00:00+00:00"}
    profiles.ProfileFetcher(_mdp(lambda s: cached), sleep=slept.append).get("ACME")
    assert len(slept) == 1


@pytest.fixture(params=WORKERS, ids=["sp", "russell"])
def worker(request, monkeypatch):
    w = request.param
    row = ("A good review written for the current period.", *PERIOD.values())
    monkeypatch.setattr(w, "_open_screener_conn", lambda: NS(close=lambda: None))
    monkeypatch.setattr(w.sql_store, "cached_ai_review", lambda conn, s, u: row)
    monkeypatch.setattr(w, "review_is_current", lambda s, fd: None)
    monkeypatch.setattr(w, "load_ratios", lambda s, mdp: ((None, None, None), {}))
    return w


def test_a_failed_fetch_never_makes_a_review_stale(worker):
    for bad in (None, {}, _failed(), DEAD):
        assert worker.review_status("ACME", bad, "u") == "current"


def test_claude_jobs_skip_failed_fetches(worker):
    changed = {**GOOD, "mostRecentQuarter": 1735603200}
    answers = {"NEW": changed, "FAIL": _failed(), "HPY": DEAD, "SAME": GOOD}
    jobs = worker.collect_claude_jobs(
        _mdp(answers.get), list(answers), "u", write=False
    )
    assert [j.symbol for j in jobs] == ["NEW"]


def test_claude_pass_submits_nothing_when_yahoo_blocks(worker, monkeypatch):
    monkeypatch.setattr(
        worker, "run_claude_batch", lambda *a, **k: pytest.fail("submitted")
    )
    with pytest.raises(profiles.YahooUnavailable):
        worker.run_claude_pass(_mdp(_failed), [("u", ["X"] * 50)])


def test_gemini_pass_skips_failed_fetches_and_stops_when_blocked(worker, monkeypatch):
    monkeypatch.setattr(
        worker, "process_stock", lambda *a, **k: pytest.fail("reviewed")
    )
    assert worker.process_ticker_list(_mdp(_failed), ["X"] * 3, "u") == 0
    with pytest.raises(profiles.YahooUnavailable):
        worker.process_ticker_list(_mdp(_failed), ["X"] * 50, "u")


def test_once_exits_nonzero_when_yahoo_blocks(worker, monkeypatch):
    def blocked(*a, **k):
        raise profiles.YahooUnavailable("blocked")

    monkeypatch.setattr(worker, "get_shared_mdp", lambda: None)
    monkeypatch.setattr(worker, "load_dotenv", lambda **k: None)
    monkeypatch.setattr(worker, "run_claude_pass", blocked)
    with pytest.raises(SystemExit) as e:
        worker.main(
            ["--provider", "anthropic", "--symbols", "X", "--once", "--dry-run"]
        )
    assert e.value.code == 1


def test_batch_review_keeps_the_period_it_was_written_for(monkeypatch):
    """The profile is fetched again when a batch is collected; that can fail."""
    written = []
    monkeypatch.setattr(
        ai_review_batch.claude_reviews,
        "collect_batch",
        lambda *a, **k: [
            NS(symbol="RS", universe="sp400", review={}, usage=None, reason=None)
        ],
    )
    monkeypatch.setattr(
        ai_review_batch, "_write_review", lambda s, u, r, fd, *a: written.append(fd)
    )
    entry = {"model": "m", "universes": {"RS": ["sp400"]}, "periods": {"RS": PERIOD}}
    for fetched in (None, {"shortName": "RS", "mostRecentQuarter": 1735603200}):
        ai_review_batch._collect(
            "b",
            entry,
            fund_data_for=lambda s: fetched,
            save_to_universe=None,
            no_write=False,
            client=None,
        )
    assert written == [PERIOD, {"shortName": "RS", **PERIOD}]


def test_saving_a_review_keeps_the_intrinsic_value(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "get_app_data_dir", lambda: str(tmp_path))
    path = db_utils.get_global_screener_db_path()
    db_utils.initialize_global_database().close()
    review = {"summary": "A new review of ACME.", "scorecard": {"moat": 8}}

    def row():
        with sqlite3.connect(path) as conn:
            return conn.execute(
                "SELECT intrinsic_value, margin_of_safety, ai_summary "
                "FROM screener_cache WHERE symbol = 'ACME'"
            ).fetchall()

    db_utils.update_ai_review_in_cache("ACME", review, info=GOOD, universe="u")
    assert row() == [(None, None, review["summary"])]  # nothing to keep yet
    db_utils.update_intrinsic_value_in_cache(
        "ACME", 123.0, 5.0, *PERIOD.values(), info=GOOD, universe="u"
    )
    db_utils.update_ai_review_in_cache("ACME", review, info=GOOD, universe="u")
    assert row() == [(123.0, 5.0, review["summary"])]
    db_utils.update_ai_review_in_cache(
        "ACME", {**review, "intrinsic_value": 200.0, "margin_of_safety": 9.0}
    )
    assert row() == [(200.0, 9.0, review["summary"])]

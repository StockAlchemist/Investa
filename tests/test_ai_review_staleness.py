"""A review written before a company's latest filing must be rewritten, not
served again from the screener DB.

The bug: the disk cache noticed the new fiscal period, but the DB fallback
behind it returned the same old review, and saving it restamped the row with
the live period, so the stock was never reviewed again. The row's own
fiscal-period columns could not catch it either, because every intrinsic-value
and price refresh restamps them.
"""

import json
import os
import sqlite3
import sys
import time
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

import ai_review_batch  # noqa: E402
import ai_review_worker  # noqa: E402
import ai_review_worker_russell2000  # noqa: E402
import config  # noqa: E402
import db_utils  # noqa: E402
import server.ai_analyzer as aa  # noqa: E402
from server import ai_review_period  # noqa: E402
from server import claude_reviews as cr  # noqa: E402

OLD = {"lastFiscalYearEnd": 1719705600, "mostRecentQuarter": 1727654400}
NEW = {"lastFiscalYearEnd": 1719705600, "mostRecentQuarter": 1735603200}

OLD_SUMMARY = "An old review written before the latest quarterly filing came out."
NEW_REVIEW = {
    "scorecard": {"moat": 8, "financial_strength": 7, "predictability": 6, "growth": 5},
    "analysis": {
        "moat": "Wide.",
        "financial_strength": "Strong.",
        "predictability": "Steady.",
        "growth_perspective": "Moderate.",
    },
    "summary": "A new review written after the latest quarterly filing.",
    "sentiment": 60,
    "catalysts": [],
}


def _db_row(fy):
    return {
        "ai_summary": OLD_SUMMARY,
        "ai_moat": 9,
        "ai_moat_analysis": "Old moat text.",
        "ai_financial_strength_analysis": "Old strength text.",
        "ai_predictability_analysis": "Old predictability text.",
        "ai_growth_perspective_analysis": "Old growth text.",
        "last_fiscal_year_end": fy["lastFiscalYearEnd"],
        "most_recent_quarter": fy["mostRecentQuarter"],
    }


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "get_app_data_dir", lambda: str(tmp_path))
    monkeypatch.setattr(config, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(aa.time, "sleep", lambda s: None)
    db_path = str(tmp_path / "screener.db")
    monkeypatch.setattr(
        db_utils, "open_screener_db_conn", lambda: sqlite3.connect(db_path)
    )
    synced = []
    fail_sync = {"on": False}

    def sync(symbol, review, info=None, universe="manual"):
        if fail_sync["on"]:
            raise RuntimeError("database is locked")
        synced.append((symbol, review.get("summary"), universe))

    monkeypatch.setattr(db_utils, "update_ai_review_in_cache", sync)
    db_rows = {}
    monkeypatch.setattr(aa, "get_cached_screener_results", lambda syms: db_rows)
    # Claude answers with NEW_REVIEW; Gemini is never needed.
    monkeypatch.setenv(cr.PROVIDER_ENV, "anthropic")
    calls = []

    def create(**kw):
        calls.append(kw)
        return NS(
            stop_reason="end_turn",
            model=kw["model"],
            usage=NS(input_tokens=1, output_tokens=1),
            content=[NS(type="text", text=json.dumps(NEW_REVIEW))],
        )

    monkeypatch.setattr(
        cr, "make_client", lambda: NS(beta=NS(messages=NS(create=create)))
    )
    cache_dir = os.path.join(str(tmp_path), config.CACHE_DIR, "ai_analysis_cache")
    return NS(
        db_rows=db_rows,
        calls=calls,
        synced=synced,
        fail_sync=fail_sync,
        cache_dir=cache_dir,
    )


def _disk_review(env, symbol, period):
    os.makedirs(env.cache_dir, exist_ok=True)
    old = {**NEW_REVIEW, "summary": OLD_SUMMARY}
    with open(os.path.join(env.cache_dir, f"{symbol}_analysis.json"), "w") as f:
        json.dump(
            {
                "timestamp": time.time(),
                "analysis": old,
                "model_used": "gemini-3.5-flash-lite",
                "metadata": dict(period),
            },
            f,
        )


# --- on-demand / the Gemini worker path ----------------------------------------


def test_new_quarter_is_reviewed_again_not_served_from_the_db(env):
    """The reported bug, end to end."""
    _disk_review(env, "ACME", OLD)
    env.db_rows["ACME"] = _db_row(NEW)  # restamped by an IV refresh

    out = aa.generate_stock_review("ACME", dict(NEW), {})

    assert out["summary"] == NEW_REVIEW["summary"]
    assert len(env.calls) == 1
    assert ai_review_period.recorded("ACME") == (
        NEW["lastFiscalYearEnd"],
        NEW["mostRecentQuarter"],
    )


def test_recorded_period_outlives_a_cleared_disk_cache(env):
    ai_review_period.record("ACME", OLD, "2026-10-01T10:00:00-04:00", "gemini-4-neon")
    env.db_rows["ACME"] = _db_row(NEW)  # no disk cache file at all
    out = aa.generate_stock_review("ACME", dict(NEW), {})
    assert out["summary"] == NEW_REVIEW["summary"]


def test_current_review_is_still_served_from_the_db(env):
    ai_review_period.record("ACME", NEW, "2026-12-01T10:00:00-05:00", "gemini-4-neon")
    env.db_rows["ACME"] = _db_row(NEW)
    out = aa.generate_stock_review("ACME", dict(NEW), {})
    assert out["summary"] == OLD_SUMMARY
    assert env.calls == []


def test_unknown_period_keeps_the_old_behaviour_unless_known_stale(env):
    env.db_rows["ACME"] = _db_row(NEW)
    out = aa.generate_stock_review("ACME", dict(NEW), {})
    assert out["summary"] == OLD_SUMMARY and env.calls == []

    out = aa.generate_stock_review("ACME", dict(NEW), {}, known_stale=True)
    assert out["summary"] == NEW_REVIEW["summary"] and len(env.calls) == 1


def test_a_failed_db_write_does_not_mark_the_review_current(env):
    env.fail_sync["on"] = True
    aa.generate_stock_review("ACME", dict(NEW), {}, force_refresh=True)
    assert ai_review_period.recorded("ACME") is None


def test_review_is_current_reads_table_then_disk(env):
    assert aa.review_is_current("ACME", NEW) is None
    _disk_review(env, "ACME", OLD)
    assert aa.review_is_current("ACME", NEW) is False
    ai_review_period.record("ACME", NEW, None, None)
    assert aa.review_is_current("ACME", NEW) is True
    assert aa.review_is_current("ACME", {}) is None  # no live period to compare


# --- the workers' own check ----------------------------------------------------


@pytest.fixture
def worker_row(env, monkeypatch):
    row = {"value": None}
    monkeypatch.setattr(
        ai_review_worker, "_open_screener_conn", lambda: NS(close=lambda: None)
    )
    monkeypatch.setattr(
        ai_review_worker.sql_store, "cached_ai_review", lambda conn, s, u: row["value"]
    )
    return row


def _row_tuple(fy):
    return (OLD_SUMMARY, fy["lastFiscalYearEnd"], fy["mostRecentQuarter"])


def test_worker_sees_a_stale_review_behind_a_restamped_row(env, worker_row):
    worker_row["value"] = _row_tuple(NEW)  # IV refresh restamped the row
    ai_review_period.record("ACME", OLD, None, None)
    assert ai_review_worker.review_status("ACME", dict(NEW), "sp500") == "stale"
    assert ai_review_worker.check_if_review_exists("ACME", dict(NEW), "sp500") is False


def test_worker_status_falls_back_to_the_row_when_period_unknown(env, worker_row):
    worker_row["value"] = _row_tuple(OLD)
    assert ai_review_worker.review_status("ACME", dict(NEW), "sp500") == "stale"
    worker_row["value"] = _row_tuple(NEW)
    assert ai_review_worker.review_status("ACME", dict(NEW), "sp500") == "current"
    worker_row["value"] = None
    assert ai_review_worker.review_status("ACME", dict(NEW), "sp500") == "missing"


@pytest.mark.parametrize("worker", [ai_review_worker, ai_review_worker_russell2000])
@pytest.mark.parametrize("write", [True, False])
def test_an_interrupted_pass_does_not_hide_a_stale_review(
    env, monkeypatch, worker, write
):
    """The intrinsic-value refresh restamps the row before the batch is sent. If
    the pass stops there, or the batch returns nothing usable, the next pass must
    still find the review stale (495 stocks were missed on 2026-12-23)."""
    row = {"value": _row_tuple(OLD)}
    monkeypatch.setattr(worker, "_open_screener_conn", lambda: NS(close=lambda: None))
    monkeypatch.setattr(
        worker.sql_store, "cached_ai_review", lambda conn, s, u: row["value"]
    )
    monkeypatch.setattr(worker, "load_ratios", lambda s, mdp: ((None,) * 3, {}))
    monkeypatch.setattr(
        worker,
        "update_intrinsic_value",
        lambda *a: row.update(value=_row_tuple(NEW)),
    )
    monkeypatch.setattr(
        worker, "ProfileFetcher", lambda mdp: NS(get=lambda s: dict(NEW))
    )

    for _ in range(2):  # the first pass is never submitted
        jobs = worker.collect_claude_jobs(None, ["ACME"], "u", write=write)
        assert [(j.symbol, j.known_stale) for j in jobs] == [("ACME", True)]
    if not write:
        assert ai_review_period.recorded("ACME") is None  # a dry run writes nothing

    ai_review_period.record("ACME", NEW, None, None)  # the new review arrives
    row["value"] = _row_tuple(NEW)
    assert worker.collect_claude_jobs(None, ["ACME"], "u", write=write) == []


def test_mark_stale_keeps_a_recorded_period(env):
    ai_review_period.record("ACME", OLD, None, None)
    ai_review_period.mark_stale("ACME")
    assert ai_review_period.recorded("ACME") == tuple(OLD.values())
    ai_review_period.record("NOPE", {}, None, None)  # recorded without a period
    ai_review_period.mark_stale("NOPE")
    assert aa.review_is_current("NOPE", NEW) is False


# --- the Claude batch path -------------------------------------------------------


def test_batch_reviews_a_known_stale_job_instead_of_copying_the_db_row(env):
    env.db_rows["ACME"] = _db_row(NEW)
    submitted = []

    class Batches:
        def create(self, requests):
            submitted.extend(requests)
            return NS(id="msgbatch_1")

        def retrieve(self, batch_id):
            c = NS(processing=0, succeeded=1, errored=0, expired=0, canceled=0)
            return NS(processing_status="ended", request_counts=c)

        def results(self, batch_id):
            msg = NS(
                stop_reason="end_turn",
                model="claude-sonnet-5-6",
                usage=NS(input_tokens=1, output_tokens=1),
                content=[NS(type="text", text=json.dumps(NEW_REVIEW))],
            )
            yield NS(custom_id="sp500-ACME", result=NS(type="succeeded", message=msg))

    saved = []
    job = ai_review_batch.ReviewJob("ACME", "sp500", dict(NEW), {}, known_stale=True)
    written = ai_review_batch.run_claude_batch(
        [job],
        fund_data_for=lambda s: dict(NEW),
        save_to_universe=lambda s, r, fd, u: saved.append(r["summary"]),
        client=NS(messages=NS(batches=Batches())),
        sleep=lambda s: None,
    )
    assert [r["custom_id"] for r in submitted] == ["sp500-ACME"]
    assert written == 1 and saved == [NEW_REVIEW["summary"]]
    assert aa.review_is_current("ACME", NEW) is True

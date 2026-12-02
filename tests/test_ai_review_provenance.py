"""Every stock review says which Gemini model wrote it, whether it searched the
web, and when, so the clients can show it. Covers each way a review is served:
freshly generated, from the disk cache, from the screener DB, and stale."""

import json
import os
import sqlite3
import sys
import time

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

import config  # noqa: E402
import db_utils  # noqa: E402
import server.ai_analyzer as aa  # noqa: E402
from server import ai_review_history  # noqa: E402
from server.gemini_models import model_label  # noqa: E402

REVIEW = {
    "scorecard": {"moat": 8, "financial_strength": 7, "predictability": 6, "growth": 5},
    "analysis": {
        "moat": "Wide.",
        "financial_strength": "Strong.",
        "predictability": "Steady.",
        "growth_perspective": "Moderate.",
    },
    "summary": "A durable franchise with a long runway ahead of it.",
    "sentiment": 60,
    "catalysts": [],
}


class _Resp:
    def __init__(self, searched: bool):
        self.status_code = 200
        self.text = ""
        candidate = {"content": {"parts": [{"text": json.dumps(REVIEW)}]}}
        if searched:
            candidate["groundingMetadata"] = {"webSearchQueries": ["acme earnings"]}
        self._body = {"candidates": [candidate]}

    def raise_for_status(self):
        pass

    def json(self):
        return self._body


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "get_app_data_dir", lambda: str(tmp_path))
    monkeypatch.setattr(config, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(aa.time, "sleep", lambda s: None)
    monkeypatch.setattr(db_utils, "update_ai_review_in_cache", lambda *a, **k: None)
    # The review archive writes to the screener DB: point it at a temp file.
    history_db = str(tmp_path / "screener.db")
    monkeypatch.setattr(
        db_utils, "open_screener_db_conn", lambda: sqlite3.connect(history_db)
    )
    db_rows = {}
    monkeypatch.setattr(aa, "get_cached_screener_results", lambda syms: db_rows)
    calls = []

    def post(url, *a, **k):
        calls.append(url)
        return _Resp(searched="tools" in k["json"])

    monkeypatch.setattr(aa.requests, "post", post)
    cache_dir = os.path.join(str(tmp_path), config.CACHE_DIR, "ai_analysis_cache")
    return {"db_rows": db_rows, "calls": calls, "cache_dir": cache_dir}


def _write_cache(cache_dir, symbol, analysis, age_days, model="gemini-3-flash-preview"):
    os.makedirs(cache_dir, exist_ok=True)
    with open(os.path.join(cache_dir, f"{symbol}_analysis.json"), "w") as f:
        json.dump(
            {
                "timestamp": time.time() - age_days * 86400,
                "analysis": analysis,
                "model_used": model,
                "search_included": False,
            },
            f,
        )


def _db_row(summary):
    return {
        "ai_summary": summary,
        "ai_moat": 9,
        "ai_moat_analysis": "Wide.",
        "ai_financial_strength_analysis": "Strong.",
        "ai_predictability_analysis": "Steady.",
        "ai_growth_perspective_analysis": "Moderate.",
    }


def test_fresh_review_records_its_model_and_real_search(env):
    out = aa.generate_stock_review("ACME", {}, {}, force_refresh=True)
    assert out["model"] == "gemini-4-neon"
    assert out["model_label"] == "Gemini 4 Neon"
    assert out["search_grounded"] is True  # groundingMetadata had queries
    assert out["generated_at"][:4].isdigit()
    # The cache file carries it too, so the next read does not depend on the
    # file's top-level fields.
    with open(os.path.join(env["cache_dir"], "ACME_analysis.json")) as f:
        assert json.load(f)["analysis"]["model"] == "gemini-4-neon"


def test_search_offered_but_not_used_is_not_grounded(env, monkeypatch):
    monkeypatch.setattr(aa.requests, "post", lambda *a, **k: _Resp(searched=False))
    out = aa.generate_stock_review("ACME", {}, {}, force_refresh=True)
    assert out["search_grounded"] is False


def test_old_cache_file_is_labelled_from_its_own_record(env):
    _write_cache(env["cache_dir"], "OLD", REVIEW, age_days=1)
    out = aa.generate_stock_review("OLD", {}, {})
    assert env["calls"] == []
    assert out["model"] == "gemini-3-flash-preview"
    assert out["model_label"] == "Gemini 3 Flash Preview"
    assert out["search_grounded"] is False
    assert out["generated_at"]


def test_db_review_borrows_the_file_record_only_when_it_is_the_same_review(env):
    _write_cache(env["cache_dir"], "SAME", REVIEW, age_days=30)  # expired
    env["db_rows"]["SAME"] = _db_row(REVIEW["summary"])
    out = aa.generate_stock_review("SAME", {}, {})
    assert env["calls"] == []
    assert out["model_label"] == "Gemini 3 Flash Preview"

    _write_cache(env["cache_dir"], "DIFF", REVIEW, age_days=30)
    env["db_rows"]["DIFF"] = _db_row("A different review, written somewhere else.")
    out = aa.generate_stock_review("DIFF", {}, {})
    assert out["model"] is None and out["model_label"] is None


def test_db_review_with_no_record_says_so(env):
    env["db_rows"]["BARE"] = _db_row(REVIEW["summary"])
    out = aa.generate_stock_review("BARE", {}, {})
    assert out["summary"] == REVIEW["summary"]
    assert out["model"] is None and out["model_label"] is None


@pytest.mark.parametrize(
    "model_id, label",
    [
        ("gemini-4-neon", "Gemini 4 Neon"),
        ("gemini-3.5-flash-lite", "Gemini 3.5 Flash-Lite"),
        ("gemini-3.1-flash-lite-preview", "Gemini 3.1 Flash-Lite Preview"),
        ("gemini-2.5-pro", "Gemini 2.5 Pro"),
        (None, None),
        ("", None),
    ],
)
def test_model_label(model_id, label):
    assert model_label(model_id) == label


# --- Earlier reviews are kept when a new one replaces them -------------------


def test_regenerating_keeps_the_replaced_review_with_its_model(env):
    old = dict(REVIEW, summary="The May view: a solid business, fairly priced.")
    _write_cache(
        env["cache_dir"],
        "ACME",
        old,
        age_days=200,
        model="gemini-3.1-flash-lite-preview",
    )
    env["db_rows"]["ACME"] = _db_row(old["summary"])

    new = aa.generate_stock_review("ACME", {}, {}, force_refresh=True)
    history = ai_review_history.list_history("ACME")

    assert new["summary"] == REVIEW["summary"]
    # The cache file and the DB row held the same review: kept once.
    assert len(history) == 1
    kept = history[0]
    assert kept["summary"] == old["summary"]
    assert kept["model"] == "gemini-3.1-flash-lite-preview"
    assert kept["model_label"] == "Gemini 3.1 Flash-Lite Preview"
    assert kept["search_grounded"] is False
    assert kept["scorecard"] == old["scorecard"]
    assert kept["analysis"]["moat"] == "Wide."
    # The new review is current, so it is not in the list of earlier ones.
    assert all(h["summary"] != new["summary"] for h in history)


def test_a_db_review_that_differs_from_the_file_is_kept_too(env):
    _write_cache(
        env["cache_dir"],
        "ACME",
        dict(REVIEW, summary="From the cache file."),
        age_days=30,
    )
    env["db_rows"]["ACME"] = _db_row("Written on the server, never cached here.")
    aa.generate_stock_review("ACME", {}, {}, force_refresh=True)
    kept = {h["summary"]: h for h in ai_review_history.list_history("ACME")}
    assert set(kept) == {
        "From the cache file.",
        "Written on the server, never cached here.",
    }
    assert kept["From the cache file."]["model"] == "gemini-3-flash-preview"
    assert kept["Written on the server, never cached here."]["model"] is None


def test_archiving_the_same_review_twice_keeps_one_copy(env):
    review = dict(
        REVIEW, model="gemini-4-neon", generated_at="2026-12-02T09:00:00-05:00"
    )
    assert ai_review_history.archive("acme", [review]) == 1
    assert ai_review_history.archive("ACME", [review]) == 0
    assert len(ai_review_history.list_history("Acme")) == 1


def test_history_is_newest_first(env):
    ai_review_history.archive(
        "ACME",
        [
            dict(REVIEW, summary="May.", generated_at="2026-05-18T19:11:33"),
            dict(REVIEW, summary="August.", generated_at="2026-08-02T10:00:00-04:00"),
            dict(REVIEW, summary="March.", generated_at="2026-03-01T09:00:00-05:00"),
        ],
    )
    assert [h["summary"] for h in ai_review_history.list_history("ACME")] == [
        "August.",
        "May.",
        "March.",
    ]


def test_a_failing_archive_never_costs_the_new_review(env, monkeypatch):
    _write_cache(env["cache_dir"], "ACME", dict(REVIEW, summary="Old."), age_days=30)

    def broken(*a, **k):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(ai_review_history, "archive", broken)
    out = aa.generate_stock_review("ACME", {}, {}, force_refresh=True)
    assert out["summary"] == REVIEW["summary"]
    assert out["model"] == "gemini-4-neon"


def test_reading_history_of_an_unknown_stock_is_empty(env):
    assert ai_review_history.list_history("NOPE") == []

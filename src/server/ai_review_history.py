"""Earlier AI stock reviews, kept so a new review can be compared with old ones.

A new review overwrites the current one everywhere it is stored (the disk
cache file and every ``screener_cache`` row for the symbol). Just before that
happens, ``ai_analyzer`` hands the review being replaced to ``archive()``.
The archive lives in the global screener DB, beside ``screener_cache``, and not
under ``data/cache``, which the Clear Cache button empties.

One row per distinct review: a review is identified by its summary text, so
archiving the same review twice (once from the cache file, once from the DB
row, or again on a later replacement) keeps one copy.

This table is written from Python, not the Rust core, like the rest of the
Gemini code (see ``server/gemini_models.py``).
"""

from __future__ import annotations

import hashlib
import json
import logging
from contextlib import closing
from typing import Any

import db_utils
from server.gemini_models import model_label
from utils_time import get_est_now

_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS ai_review_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        symbol TEXT NOT NULL,
        summary_sha TEXT NOT NULL,
        model TEXT,
        search_grounded INTEGER,
        generated_at TEXT,
        archived_at TEXT NOT NULL,
        review TEXT NOT NULL,
        UNIQUE (symbol, summary_sha)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_ai_review_history_symbol ON ai_review_history (symbol)",
)

# Keys the clients read from an archived review, besides its provenance.
_REVIEW_KEYS = ("scorecard", "analysis", "summary", "sentiment", "catalysts")


def _connect():
    conn = db_utils.open_screener_db_conn()
    if conn is None:
        raise RuntimeError("could not open the global screener DB")
    for statement in _SCHEMA:
        conn.execute(statement)
    return conn


def _sha(summary: str) -> str:
    return hashlib.sha256(summary.strip().encode()).hexdigest()


def archive(symbol: str, reviews: list[dict[str, Any]]) -> int:
    """Keep ``reviews`` (each with its provenance fields) as earlier reviews of
    ``symbol``. Returns how many were new. A review without a summary is not a
    review and is skipped."""
    rows = []
    now = get_est_now().isoformat()
    for review in reviews:
        summary = review.get("summary")
        if not isinstance(summary, str) or not summary.strip():
            continue
        body = {k: review.get(k) for k in _REVIEW_KEYS}
        searched = review.get("search_grounded")
        rows.append(
            (
                symbol.upper(),
                _sha(summary),
                review.get("model"),
                None if searched is None else int(bool(searched)),
                review.get("generated_at"),
                now,
                json.dumps(body, default=str),
            )
        )
    if not rows:
        return 0
    with closing(_connect()) as conn:
        before = conn.total_changes
        conn.executemany(
            "INSERT OR IGNORE INTO ai_review_history "
            "(symbol, summary_sha, model, search_grounded, generated_at, archived_at, review) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        conn.commit()
        return conn.total_changes - before


def list_history(symbol: str) -> list[dict[str, Any]]:
    """Earlier reviews of ``symbol``, newest first, in the shape the current
    review has (scorecard, analysis, summary, sentiment, catalysts) plus its
    provenance (model, model_label, search_grounded, generated_at)."""
    try:
        with closing(_connect()) as conn:
            rows = conn.execute(
                "SELECT id, summary_sha, model, search_grounded, generated_at, archived_at, review "
                "FROM ai_review_history WHERE symbol = ? "
                "ORDER BY COALESCE(generated_at, archived_at) DESC, id DESC",
                (symbol.upper(),),
            ).fetchall()
    except Exception as e:
        logging.warning(f"AI review history: could not read {symbol}: {e}")
        return []
    out = []
    for rid, _sha_, model, searched, generated_at, archived_at, body in rows:
        try:
            review = json.loads(body)
        except ValueError:
            continue
        review.update(
            id=rid,
            model=model,
            model_label=model_label(model),
            search_grounded=None if searched is None else bool(searched),
            generated_at=generated_at,
            archived_at=archived_at,
        )
        out.append(review)
    return out

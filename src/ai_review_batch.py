"""One Claude Message Batches pass for the bulk AI review workers.

Used by ai_review_worker.py (S&P 500 / 400) and ai_review_worker_russell2000.py
when ``INVESTA_AI_REVIEW_PROVIDER=anthropic``. The worker collects every
ticker that needs a review, then this module:

1. collects any batch an earlier run submitted but did not finish reading
   (recorded in ``data/cache/claude_review_batches.json``), so a crash or a
   restart never pays for the same reviews twice;
2. serves reviews that are still fresh in the disk cache or the screener DB,
   exactly as ``generate_stock_review`` would, without calling Claude;
3. submits one batch for the rest, keyed ``universe-SYMBOL``, polls it, and
   writes each review through ``save_new_review`` (disk cache, history,
   ``update_ai_review_in_cache``) and then into the worker's own universe.

There is no per-ticker sleep on this path: the Batch API queues the work.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Callable

import config
from server import ai_analyzer, claude_reviews
from utils_time import get_est_now

STATE_FILENAME = "claude_review_batches.json"


@dataclass
class ReviewJob:
    symbol: str
    universe: str
    fund_data: dict
    ratios: dict = field(default_factory=dict)
    # The worker found the stored review older than the latest fiscal period.
    known_stale: bool = False


def _state_path() -> str:
    cache_dir = os.path.join(config.get_app_data_dir(), config.CACHE_DIR)
    os.makedirs(cache_dir, exist_ok=True)
    return os.path.join(cache_dir, STATE_FILENAME)


def _load_state() -> dict:
    try:
        with open(_state_path()) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_state(state: dict) -> None:
    path = _state_path()
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, path)


def _write_review(
    symbol: str,
    universes: list[str],
    review: dict,
    fund_data: dict,
    usage: dict | None,
    save_to_universe: Callable[[str, dict, dict, str], None],
) -> None:
    """Keep one batch review, then file it under every universe that asked."""
    review["search_grounded"] = False
    review["generated_at"] = get_est_now().isoformat()
    # force_refresh skips the "still fresh" shortcut and just reads what the
    # new review replaces, for the history.
    _, stale, provenance = ai_analyzer.cached_review(
        symbol, fund_data, force_refresh=True
    )
    ai_analyzer.save_new_review(
        symbol,
        review,
        fund_data,
        model=review["model"],
        search_included=False,
        stale_result=stale,
        cached_provenance=provenance,
        usage=usage,
    )
    out = ai_analyzer._with_provenance(review, None)
    for universe in universes:
        save_to_universe(symbol, out, fund_data, universe)


def _collect(
    batch_id: str,
    entry: dict,
    *,
    fund_data_for: Callable[[str], dict | None],
    save_to_universe: Callable[[str, dict, dict, str], None],
    no_write: bool,
    client,
) -> int:
    """Read an ended batch and write its reviews; returns how many were kept."""
    model = entry["model"]
    no_write = no_write or bool(entry.get("no_write"))
    fan_out: dict[str, list[str]] = entry.get("universes", {})
    kept = 0
    for res in claude_reviews.collect_batch(batch_id, model, client=client):
        if res.review is None:
            logging.warning(
                "Claude batch %s: no review for %s (%s); it will be retried next pass.",
                batch_id,
                res.symbol,
                res.reason,
            )
            continue
        if no_write:
            logging.info(
                "Claude review %s (not written): %s",
                res.symbol,
                json.dumps(res.review, ensure_ascii=False),
            )
            kept += 1
            continue
        # The period the prompt was built from wins over whatever a refetch says
        # now: the refetch can fail, or describe a filing the review never saw.
        fund_data = {
            **(fund_data_for(res.symbol) or {}),
            **entry.get("periods", {}).get(res.symbol, {}),
        }
        universes = fan_out.get(res.symbol) or [res.universe]
        try:
            _write_review(
                res.symbol,
                universes,
                res.review,
                fund_data,
                res.usage,
                save_to_universe,
            )
            kept += 1
        except Exception as e:
            logging.error("Could not save the Claude review of %s: %s", res.symbol, e)
    return kept


def _finish(
    batch_id: str,
    *,
    fund_data_for,
    save_to_universe,
    no_write: bool,
    client,
    sleep,
    poll_seconds: float,
) -> int:
    state = _load_state()
    entry = state.get(batch_id)
    if entry is None:
        return 0
    claude_reviews.wait_for_batch(
        batch_id, client=client, poll_seconds=poll_seconds, sleep=sleep
    )
    kept = _collect(
        batch_id,
        entry,
        fund_data_for=fund_data_for,
        save_to_universe=save_to_universe,
        no_write=no_write,
        client=client,
    )
    state = _load_state()
    state.pop(batch_id, None)
    _save_state(state)
    return kept


def run_claude_batch(
    jobs: list[ReviewJob],
    *,
    fund_data_for: Callable[[str], dict | None],
    save_to_universe: Callable[[str, dict, dict, str], None],
    dry_run: bool = False,
    no_write: bool = False,
    client=None,
    sleep=time.sleep,
    poll_seconds: float = 60.0,
) -> int:
    """Review ``jobs`` through one Claude batch; returns reviews written.

    ``fund_data_for(symbol)`` refetches fundamentals when a batch from an earlier
    run is collected. ``save_to_universe(symbol, review, fund_data, universe)``
    is the worker's own screener write. ``dry_run`` builds the requests and
    submits nothing; ``no_write`` submits and logs the reviews but writes none.
    """
    if dry_run:
        client = None
    else:
        client = client or claude_reviews.make_client()
    written = 0

    # 1. An earlier run's batch that was never read.
    if not dry_run:
        for batch_id in list(_load_state()):
            logging.info("Collecting Claude batch %s left by an earlier run.", batch_id)
            try:
                written += _finish(
                    batch_id,
                    fund_data_for=fund_data_for,
                    save_to_universe=save_to_universe,
                    no_write=no_write,
                    client=client,
                    sleep=sleep,
                    poll_seconds=poll_seconds,
                )
            except Exception as e:
                logging.error("Could not collect Claude batch %s: %s", batch_id, e)
                return written

    # 2. Reviews that need no model call; one request per symbol.
    pending: dict[str, list[ReviewJob]] = {}
    for job in jobs:
        if job.symbol in pending:
            pending[job.symbol].append(job)
            continue
        served, _, _ = ai_analyzer.cached_review(
            job.symbol, job.fund_data, known_stale=job.known_stale
        )
        if served is not None and "error" not in served:
            if not (dry_run or no_write):
                save_to_universe(job.symbol, served, job.fund_data, job.universe)
                written += 1
            continue
        pending[job.symbol] = [job]

    if not pending:
        logging.info("Claude batch: nothing to review.")
        return written

    model = claude_reviews.claude_model("bulk")
    prompts: dict[str, str] = {}
    fan_out: dict[str, list[str]] = {}
    periods: dict[str, dict] = {}
    for symbol, group in pending.items():
        first = group[0]
        prompts[claude_reviews.custom_id(symbol, first.universe)] = (
            ai_analyzer.build_review_prompt(
                symbol, first.fund_data, first.ratios, web_access=False, for_claude=True
            )
        )
        fan_out[symbol] = [j.universe for j in group]
        periods[symbol] = {
            k: first.fund_data.get(k)
            for k in ("lastFiscalYearEnd", "mostRecentQuarter")
        }

    if dry_run:
        logging.info(
            "Claude batch (dry run): would submit %d reviews on %s: %s",
            len(prompts),
            model,
            ", ".join(prompts),
        )
        return written

    # 3. Submit, record, wait, write.
    batch_id = claude_reviews.submit_batch(prompts, model, client=client)
    state = _load_state()
    state[batch_id] = {
        "model": model,
        "submitted_at": get_est_now().isoformat(),
        "universes": fan_out,
        "periods": periods,
        "no_write": no_write,
    }
    _save_state(state)
    written += _finish(
        batch_id,
        fund_data_for=fund_data_for,
        save_to_universe=save_to_universe,
        no_write=no_write,
        client=client,
        sleep=sleep,
        poll_seconds=poll_seconds,
    )
    return written

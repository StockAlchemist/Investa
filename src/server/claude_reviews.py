"""Claude (Anthropic API) as an optional provider for AI stock reviews.

Gemini stays the default. Set ``INVESTA_AI_REVIEW_PROVIDER=anthropic`` (in
.env, or from Settings > API keys on any client) to send stock reviews to
Claude instead. Only the stock review moves; chat, statement reading, the
screener's natural-language query and the portfolio review stay on Gemini.

Which Claude model each route uses lives here, in ``CLAUDE_REVIEW_MODELS``.

How it is paid for (owner's decision, 2026-12-22): from the US$300 a month of
Claude API credits, which do not roll over and do not pay for Claude Code.
Credentials come from ``ANTHROPIC_API_KEY`` when set, else from the local
``ant auth login`` profile, which the SDK reads on its own.

Measured on Investa's own review prompt (AAPL, TMUS, RS, LFUS, KSS;
2026-12-22, effort medium, length cap on): about 1,460 input and 1,600-2,150
output tokens a review. At Batch API prices that is about $0.012 a review on
Sonnet 5.6 and $0.019 on Opus 5.6, so about $39 / $61 for a full ~3,200-ticker
pass. Effort ``low`` saved under 7 %, so the workers keep ``medium``.

Standard prices per 1M tokens, input / output (thinking bills as output);
the Batch API halves both:

* ``claude-opus-5-6``    $4.00 / $20.00
* ``claude-sonnet-5-6``  $2.00 / $10.00
* ``claude-haiku-5-5``   $0.10 / $0.50   (a cheap option; not a default)
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Iterable

# --- Provider switch ---------------------------------------------------------

PROVIDER_ENV = "INVESTA_AI_REVIEW_PROVIDER"
REVIEW_PROVIDERS = ("gemini", "anthropic")
DEFAULT_PROVIDER = "gemini"


def review_provider() -> str:
    """``"gemini"`` (the default) or ``"anthropic"``, read from the environment.

    Read on every call, so a change saved from Settings takes effect without a
    restart. Anything unrecognised reads as the default.
    """
    value = (os.getenv(PROVIDER_ENV) or DEFAULT_PROVIDER).strip().lower()
    return value if value in REVIEW_PROVIDERS else DEFAULT_PROVIDER


# --- Models, one per route ---------------------------------------------------

# "bulk": ai_review_worker*.py, the S&P 500 / 400 and Russell 2000 passes,
# sent through the Message Batches API. "on_demand": a review a user asked for
# (stock detail, screener, watchlist). Change a model here, or override one
# without a code change through the environment variable beside it (for
# example INVESTA_CLAUDE_BULK_MODEL=claude-haiku-5-5).
CLAUDE_REVIEW_MODELS: dict[str, str] = {
    "bulk": "claude-sonnet-5-6",
    "on_demand": "claude-opus-5-6",
}
_MODEL_ENV = {
    "bulk": "INVESTA_CLAUDE_BULK_MODEL",
    "on_demand": "INVESTA_CLAUDE_REVIEW_MODEL",
}
CHEAP_REVIEW_MODEL = "claude-haiku-5-5"


def claude_model(route: str) -> str:
    """The Claude model for ``route`` ("bulk" or "on_demand")."""
    return os.getenv(_MODEL_ENV[route]) or CLAUDE_REVIEW_MODELS[route]


# $ per 1M tokens (input, output) at standard rates. The Batch API is half.
PRICES: dict[str, tuple[float, float]] = {
    "claude-opus-5-6": (4.00, 20.00),
    "claude-sonnet-5-6": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}
# Cache reads bill at a tenth of input, cache writes at 1.25x.
_CACHE_READ_FACTOR = 0.1
_CACHE_WRITE_FACTOR = 1.25

EFFORT = "medium"  # low saved under 7 % in testing
# A review is about 2k output tokens including thinking. Structured output can
# spend tokens it does not return, so leave plenty of room.
MAX_TOKENS = 16000

# Appended to the review prompt for Claude. Halved the review text in testing
# and moved no score by more than 0.5 out of 10.
LENGTH_LINE = (
    "- Keep it tight: about 80 words for each analysis field, at most 40 words "
    "for the summary, and one short line per catalyst.\n"
)

# --- The review's shape ------------------------------------------------------

_SCORE = {"type": "number"}
_TEXT = {"type": "string"}

# The review as the clients read it and Gemini is asked for it. Every
# field is required: a test review without this silently dropped "summary".
REVIEW_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "scorecard": {
            "type": "object",
            "properties": {
                "moat": _SCORE,
                "financial_strength": _SCORE,
                "predictability": _SCORE,
                "growth": _SCORE,
            },
            "required": ["moat", "financial_strength", "predictability", "growth"],
            "additionalProperties": False,
        },
        "analysis": {
            "type": "object",
            "properties": {
                "moat": _TEXT,
                "financial_strength": _TEXT,
                "predictability": _TEXT,
                "growth_perspective": _TEXT,
            },
            "required": [
                "moat",
                "financial_strength",
                "predictability",
                "growth_perspective",
            ],
            "additionalProperties": False,
        },
        "summary": _TEXT,
        "sentiment": _SCORE,
        "catalysts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "event": _TEXT,
                    "date": _TEXT,
                    "impact": {"type": "string", "enum": ["High", "Medium", "Low"]},
                },
                "required": ["event", "date", "impact"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["scorecard", "analysis", "summary", "sentiment", "catalysts"],
    "additionalProperties": False,
}


# Claude is asked for the four analysis texts as top-level fields, and
# parse_review groups them back into REVIEW_SCHEMA's shape. Asked for them inside
# an "analysis" object, Opus 5.6 often ran on and wrote "summary" in there too.
# The schema refuses that, so the answer stopped with schema_enforcement_failed,
# billed and unusable: 279 of 902 reviews on 2026-12-23.
_ANALYSIS_FIELDS = {
    "moat_analysis": "moat",
    "financial_strength_analysis": "financial_strength",
    "predictability_analysis": "predictability",
    "growth_analysis": "growth_perspective",
}


def _request_schema() -> dict[str, Any]:
    """REVIEW_SCHEMA as Claude is sent it, with the analysis texts flattened."""
    props: dict[str, Any] = {}
    for key, node in REVIEW_SCHEMA["properties"].items():
        if key == "analysis":
            props.update({field: _TEXT for field in _ANALYSIS_FIELDS})
        else:
            props[key] = node
    return {
        "type": "object",
        "properties": props,
        "required": list(props),
        "additionalProperties": False,
    }


REQUEST_SCHEMA = _request_schema()

# The example the prompt shows Claude; the same fields as REQUEST_SCHEMA.
RESPONSE_EXAMPLE = """{
  "scorecard": {
    "moat": 0.0,
    "financial_strength": 0.0,
    "predictability": 0.0,
    "growth": 0.0
  },
  "moat_analysis": "...",
  "financial_strength_analysis": "...",
  "predictability_analysis": "...",
  "growth_analysis": "...",
  "summary": "One-or-two-sentence verdict on the business.",
  "sentiment": 50.0,
  "catalysts": [
    {"event": "Event name", "date": "Estimated date", "impact": "High/Medium/Low"}
  ]
}"""


def _group_analysis(review: Any) -> Any:
    """Claude's flat answer in the shape the clients read."""
    if not isinstance(review, dict) or "analysis" in review:
        return review
    out: dict[str, Any] = {}
    for key, value in review.items():
        if key in _ANALYSIS_FIELDS:
            out.setdefault("analysis", {})[_ANALYSIS_FIELDS[key]] = value
        else:
            out[key] = value
    return out


def request_params(prompt: str, model: str) -> dict[str, Any]:
    """The Messages API body for one review.

    Thinking is always on for these models (adaptive), so no ``thinking`` is
    sent; ``effort`` is the control.
    """
    return {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "output_config": {
            "effort": EFFORT,
            "format": {"type": "json_schema", "schema": REQUEST_SCHEMA},
        },
        "messages": [{"role": "user", "content": prompt}],
    }


# --- Reading a response ------------------------------------------------------


def _validate(review: Any) -> str | None:
    """Why ``review`` is not a whole review, or None when it is."""
    if not isinstance(review, dict):
        return "not an object"
    for key in REVIEW_SCHEMA["required"]:
        if key not in review:
            return f"missing {key}"
    for group in ("scorecard", "analysis"):
        sub = review.get(group)
        if not isinstance(sub, dict):
            return f"{group} is not an object"
        for key in REVIEW_SCHEMA["properties"][group]["required"]:
            if key not in sub:
                return f"missing {group}.{key}"
    if not isinstance(review.get("summary"), str) or not review["summary"].strip():
        return "empty summary"
    return None


def parse_review(message: Any) -> tuple[dict | None, str]:
    """The review in a Messages API response, or None and the reason.

    Anything but ``end_turn`` is discarded: ``max_tokens`` cuts the JSON short,
    ``refusal`` may not match the schema, and ``schema_enforcement_failed`` is a
    billed 200 whose content must not be used.
    """
    stop = getattr(message, "stop_reason", None)
    if stop != "end_turn":
        return None, f"stop_reason={stop}"
    texts = [b.text for b in message.content if getattr(b, "type", None) == "text"]
    if not texts:
        return None, "no text block"
    try:
        review = _group_analysis(json.loads(texts[-1]))
    except ValueError as e:
        return None, f"invalid JSON: {e}"
    problem = _validate(review)
    if problem:
        return None, problem
    return review, "ok"


# --- Cost --------------------------------------------------------------------


def usage_dict(usage: Any) -> dict[str, int]:
    """The token counts of a response's ``usage``, as plain ints."""

    def n(name: str) -> int:
        return int(getattr(usage, name, 0) or 0)

    return {
        "input_tokens": n("input_tokens"),
        "output_tokens": n("output_tokens"),
        "cache_read_input_tokens": n("cache_read_input_tokens"),
        "cache_creation_input_tokens": n("cache_creation_input_tokens"),
    }


def cost_usd(usage: dict[str, int], model: str, batch: bool) -> float | None:
    """What ``usage`` cost in dollars, or None for a model with no price here."""
    price = PRICES.get(model)
    if price is None:
        return None
    p_in, p_out = price
    dollars = (
        usage["input_tokens"] * p_in
        + usage["cache_read_input_tokens"] * p_in * _CACHE_READ_FACTOR
        + usage["cache_creation_input_tokens"] * p_in * _CACHE_WRITE_FACTOR
        + usage["output_tokens"] * p_out
    ) / 1e6
    return dollars / 2 if batch else dollars


def log_usage(symbol: str, model: str, usage: Any, batch: bool) -> dict[str, Any]:
    """Log one review's tokens and cost, and return them for the cache record."""
    u = usage_dict(usage)
    cost = cost_usd(u, model, batch)
    record: dict[str, Any] = {
        **u,
        "model": model,
        "batch": batch,
        "cost_usd": None if cost is None else round(cost, 6),
    }
    logging.info(
        "Claude review usage: %s model=%s batch=%s in=%d out=%d cache_read=%d "
        "cache_write=%d cost=%s",
        symbol,
        model,
        batch,
        u["input_tokens"],
        u["output_tokens"],
        u["cache_read_input_tokens"],
        u["cache_creation_input_tokens"],
        "n/a" if cost is None else f"${cost:.4f}",
    )
    return record


# --- Client ------------------------------------------------------------------


def make_client():
    """An Anthropic client for Investa's own calls.

    ``ANTHROPIC_API_KEY`` when set, else the ``ant auth login`` profile. The base
    URL is pinned to the public API (override with ``INVESTA_ANTHROPIC_BASE_URL``)
    so that an ``ANTHROPIC_BASE_URL`` exported for Claude Code in the shell that
    started Investa does not reroute Investa's requests.
    """
    import anthropic

    # A key cleared in Settings is written to .env as an empty string, and an
    # empty ANTHROPIC_API_KEY would shadow the `ant auth login` profile.
    if os.environ.get("ANTHROPIC_API_KEY") == "":
        del os.environ["ANTHROPIC_API_KEY"]
    return anthropic.Anthropic(
        api_key=os.getenv("ANTHROPIC_API_KEY") or None,
        base_url=os.getenv("INVESTA_ANTHROPIC_BASE_URL") or "https://api.anthropic.com",
        max_retries=3,
        timeout=300.0,
    )


# --- One review, now ---------------------------------------------------------


def review_now(
    symbol: str, prompt: str, model: str | None = None, client=None
) -> tuple[dict | None, str, dict | None]:
    """One review through the Messages API: (review, reason, usage record).

    Used for on-demand reviews. Refusals fall back server-side (the API picks
    the fallback model by refusal category); the review then records the model
    that actually answered.
    """
    import anthropic

    model = model or claude_model("on_demand")
    client = client or make_client()
    try:
        message = client.beta.messages.create(
            **request_params(prompt, model),
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
    except anthropic.APIStatusError as e:
        return None, f"API error {e.status_code}: {e.message}", None
    except anthropic.APIConnectionError as e:
        return None, f"connection error: {e}", None
    answered_by = getattr(message, "model", None) or model
    usage = log_usage(symbol, answered_by, message.usage, batch=False)
    review, reason = parse_review(message)
    if review is not None:
        review["model"] = answered_by
    return review, reason, usage


# --- Batches -----------------------------------------------------------------

_SAFE_CHARS = re.compile(r"[A-Za-z0-9-]")


def custom_id(symbol: str, universe: str) -> str:
    """``universe-SYMBOL`` with anything outside [A-Za-z0-9-] escaped as _XX.

    custom_id allows only letters, digits, ``-`` and ``_`` (64 at most), and
    tickers such as BRK.B carry dots. The escape is reversible so a batch can be
    collected by a later run that no longer holds the job list.
    """
    if not re.fullmatch(r"[A-Za-z0-9]+", universe):
        raise ValueError(f"universe must be alphanumeric: {universe!r}")
    enc = "".join(
        ch if _SAFE_CHARS.fullmatch(ch) else f"_{ord(ch):02X}" for ch in symbol
    )
    cid = f"{universe}-{enc}"
    if len(cid) > 64:
        raise ValueError(f"custom_id too long: {cid}")
    return cid


def parse_custom_id(cid: str) -> tuple[str, str]:
    """(symbol, universe) back from :func:`custom_id`."""
    universe, enc = cid.split("-", 1)
    symbol = re.sub(r"_([0-9A-F]{2})", lambda m: chr(int(m.group(1), 16)), enc)
    return symbol, universe


@dataclass
class BatchResult:
    symbol: str
    universe: str
    review: dict | None
    reason: str
    usage: dict | None


def submit_batch(prompts: dict[str, str], model: str, client=None) -> str:
    """Submit one batch of reviews; ``prompts`` maps custom_id -> prompt."""
    client = client or make_client()
    batch = client.messages.batches.create(
        requests=[
            {"custom_id": cid, "params": request_params(prompt, model)}
            for cid, prompt in prompts.items()
        ]
    )
    logging.info(
        "Claude batch %s submitted: %d reviews on %s", batch.id, len(prompts), model
    )
    return batch.id


def wait_for_batch(
    batch_id: str,
    client=None,
    poll_seconds: float = 60.0,
    max_wait_seconds: float = 25 * 3600,
    sleep=time.sleep,
):
    """Poll until the batch has ended (most finish within an hour; at most 24 h)."""
    client = client or make_client()
    waited = 0.0
    while True:
        batch = client.messages.batches.retrieve(batch_id)
        if batch.processing_status == "ended":
            c = batch.request_counts
            logging.info(
                "Claude batch %s ended: %d succeeded, %d errored, %d expired, %d canceled",
                batch_id,
                c.succeeded,
                c.errored,
                c.expired,
                c.canceled,
            )
            return batch
        if waited >= max_wait_seconds:
            raise TimeoutError(
                f"Claude batch {batch_id} still running after {waited:.0f} s"
            )
        logging.info(
            "Claude batch %s: %s, %d still processing",
            batch_id,
            batch.processing_status,
            batch.request_counts.processing,
        )
        sleep(poll_seconds)
        waited += poll_seconds


def collect_batch(batch_id: str, model: str, client=None) -> Iterable[BatchResult]:
    """Yield every result of an ended batch, keyed by custom_id (any order)."""
    client = client or make_client()
    total = 0.0
    n_ok = 0
    for item in client.messages.batches.results(batch_id):
        symbol, universe = parse_custom_id(item.custom_id)
        kind = item.result.type
        if kind != "succeeded":
            detail = kind
            if kind == "errored":
                err = getattr(getattr(item.result, "error", None), "error", None)
                detail = f"errored: {getattr(err, 'type', '?')}: {getattr(err, 'message', '')}"
            yield BatchResult(symbol, universe, None, detail, None)
            continue
        message = item.result.message
        answered_by = getattr(message, "model", None) or model
        usage = log_usage(symbol, answered_by, message.usage, batch=True)
        total += usage["cost_usd"] or 0.0
        review, reason = parse_review(message)
        if review is not None:
            review["model"] = answered_by
            n_ok += 1
        yield BatchResult(symbol, universe, review, reason, usage)
    logging.info(
        "Claude batch %s: %d usable reviews, $%.4f in all%s",
        batch_id,
        n_ok,
        total,
        f" (${total / n_ok:.4f} a review)" if n_ok else "",
    )

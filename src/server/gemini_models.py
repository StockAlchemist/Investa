"""Which Gemini models Investa calls, in one place.

Every AI feature walks a fallback chain: it tries the first model and moves
down the list on a 404, a 429 or a 5xx. Change a model here, not at a call
site.

How this is paid for (owner's decision, 2026-12-02): the key's project
(gen-lang-client-0888312432) is on the paid tier, funded by the US$10 a
month in Google Developer Program credits that come with Google AI Pro. The
credits are spent before the prepaid balance, and the prepaid balance is
only there because a prepay account needs one above zero. Budget: about $10
a month. Nothing here should need more.

Paid-tier prices per 1M tokens, input / output (thinking counts as output),
as of 2026-12-02:

* ``gemini-4-neon``          $3.00 / $15.00  Pro-class, near Carbon at lower
  latency. Google recommends it for analytical reasoning.
* ``gemini-4-hydrogen``      $1.50 / $7.50   Google's general-purpose default.
* ``gemini-3.8-flash``       $0.75 / $3.75   ($1.50 / $7.50 from 1 Jan 2027).
* ``gemini-3.5-flash-lite``  $0.30 / $2.50   about 1 s, minimal thinking.

``gemini-4-carbon`` and ``-argon`` ($4 / $20) are left out: Neon is close to
Carbon, and a review is a judgement call, not a hard proof.

Stock reviews can go to Claude instead (INVESTA_AI_REVIEW_PROVIDER=anthropic);
those models are chosen in server/claude_reviews.py.

Every Gemini 2.x and 1.x model is closed to new users. Previews and
``-latest`` aliases are left out on purpose, because Google repoints or
retires them without a code change.
"""

from __future__ import annotations

import json

# A review the user asked for: one stock (stock detail, screener) or the
# whole portfolio. Low volume, so quality is worth the credits.
REVIEW_MODELS: list[str] = [
    "gemini-4-neon",
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
]

# Bulk stock reviews (ai_review_worker*.py, about 900 and 2,000 stocks). The
# cost scales with the universe, so the cheapest model goes first and nothing
# searches. Even so, one S&P 500 + 400 pass costs about a month of credits:
# run the workers deliberately, not on a loop.
BATCH_REVIEW_MODELS: list[str] = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
]

# Chat with tools. One answer can take several round trips, so latency
# matters more than depth: Hydrogen answers in about 3 s, Neon in about 6 s.
CHAT_MODELS: list[str] = [
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
]

# Reading broker statements (images/PDFs). Hydrogen is Google's pick for
# multimodal work.
VISION_MODELS: list[str] = [
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
]

# Short, latency-bound jobs (natural language -> screener SQL). Flash-Lite
# defaults to minimal thinking and answers in about a second. Hydrogen thinks
# at HIGH by default, which is wasted on a one-line query.
FAST_MODELS: list[str] = [
    "gemini-3.5-flash-lite",
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
]

# Models that get the google_search grounding tool. Billed per search query
# the model runs: 5,000 free a month across all Gemini 3+ models, then $14 per
# 1,000, and capped at 1,500 a day. Gemini 4 keeps JSON mode while searching
# (verified on Neon, 2026-12-02). Only the on-demand review models search, so
# the monthly allowance is never at risk.
SEARCH_GROUNDED_MODELS: frozenset[str] = frozenset(
    {"gemini-4-neon", "gemini-4-hydrogen"}
)


def model_label(model_id: str | None) -> str | None:
    """A model ID as a reader would write it: ``gemini-4-neon`` -> "Gemini 4 Neon".

    Derived from the ID rather than looked up, so reviews written by models
    that have since left the chains (``gemini-3.1-flash-lite-preview``) still
    read properly: "Gemini 3.1 Flash-Lite Preview".

    Claude IDs write their version with hyphens (``claude-opus-5-6``); runs of
    bare numbers are joined back into one: "Claude Opus 5.6".
    """
    if not model_id:
        return None
    words: list[str] = []
    for w in model_id.replace("flash-lite", "flash_lite").split("-"):
        if w.isdigit() and words and words[-1].replace(".", "").isdigit():
            words[-1] += "." + w
        else:
            words.append(w)
    return " ".join(
        "Flash-Lite" if w == "flash_lite" else w if w[:1].isdigit() else w.capitalize()
        for w in words
    )


def is_free_tier_model_quota(response_text: str) -> bool:
    """True when a 429 only means that one model's free-tier allowance is used up.

    Free-tier quotas are counted per model, so the next model in the chain
    still has its own allowance, and trying it cannot cost anything. Any
    other quota error (an empty prepaid balance, a spend cap, a project-wide
    limit) still stops the chain. On a paid key this never matches; it keeps
    the chain working if the key is ever moved back to the free tier.
    """
    try:
        details = json.loads(response_text)["error"].get("details", [])
    except (ValueError, KeyError, TypeError, AttributeError):
        return False
    quota_ids = [
        v.get("quotaId", "")
        for d in details
        if isinstance(d, dict)
        for v in d.get("violations", [])
        if isinstance(v, dict)
    ]
    return bool(quota_ids) and all(
        "FreeTier" in q and "PerModel" in q for q in quota_ids
    )

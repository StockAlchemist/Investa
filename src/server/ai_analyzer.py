import requests
import json
import logging
import os
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import config
from db_utils import get_cached_screener_results
from server import ai_review_history, ai_review_period, claude_reviews
from utils_time import get_est_now, get_est_today
from server.gemini_models import (
    REVIEW_MODELS,
    SEARCH_GROUNDED_MODELS,
    is_free_tier_model_quota,
    model_label,
)

# --- Models and Fallback Configuration ---
# The chain lives in server/gemini_models.py; FALLBACK_MODELS is kept as a name
# because portfolio_ai_analyzer imports it.
FALLBACK_MODELS = REVIEW_MODELS

# Fields that say which model wrote a review, read by the clients' badge.
_PROVENANCE_KEYS = ("model", "search_grounded", "generated_at")


def _cached_provenance(cached_data: dict) -> dict:
    """Which model wrote a disk-cached review, from the cache file's own record.

    Every cache file has recorded ``model_used`` and ``search_included`` at its
    top level since the cache was introduced, so reviews written before the
    model was stamped into the review itself can still be labelled.
    """
    generated = (cached_data.get("metadata") or {}).get("generated_at")
    if not generated and cached_data.get("timestamp"):
        generated = datetime.fromtimestamp(
            cached_data["timestamp"], ZoneInfo("America/New_York")
        ).isoformat()
    return {
        "model": cached_data.get("model_used"),
        "search_grounded": cached_data.get("search_included"),
        "generated_at": generated,
    }


def _with_provenance(review: dict, provenance: dict | None) -> dict:
    """The review plus which model wrote it, whether it searched, and when.

    A review that carries its own fields keeps them; ``provenance`` fills the
    gaps for older ones. Nothing known leaves ``model`` as None, which the
    clients show as "Model not recorded" rather than guessing.
    """
    out = dict(review)
    for key in _PROVENANCE_KEYS:
        if out.get(key) is None:
            out[key] = (provenance or {}).get(key)
    out["model_label"] = model_label(out.get("model"))
    return out


# The JSON Gemini is shown. Claude gets claude_reviews.RESPONSE_EXAMPLE.
_RESPONSE_EXAMPLE = """{
  "scorecard": {
    "moat": 0.0,
    "financial_strength": 0.0,
    "predictability": 0.0,
    "growth": 0.0
  },
  "analysis": {
    "moat": "...",
    "financial_strength": "...",
    "predictability": "...",
    "growth_perspective": "..."
  },
  "summary": "One-or-two-sentence verdict on the business.",
  "sentiment": 50.0,
  "catalysts": [
    {"event": "Event name", "date": "Estimated date", "impact": "High/Medium/Low"}
  ]
}"""


def _build_fund_review_prompt(
    symbol: str, metrics: dict, *, web_access: bool, for_claude: bool
) -> str:
    """The review prompt for a Thai feeder fund, judged by the ETF it holds.

    Same four scores and the same JSON as a stock review, so every client shows
    it unchanged; what each score means is restated for a basket of companies.
    """
    current_date_str = get_est_today().strftime("%B %d, %Y")
    source_line = (
        "Use the data below AND your web access to recent news on the index and its largest companies."
        if web_access
        else "Use the data below AND what you know of the index and its largest companies."
    )
    length_line = claude_reviews.LENGTH_LINE if for_claude else ""
    example = claude_reviews.RESPONSE_EXAMPLE if for_claude else _RESPONSE_EXAMPLE

    return f"""
You are evaluating {symbol}, a Thai feeder mutual fund that puts nearly all its money in one ETF, for a quality-and-value investor in the tradition of Buffett, Munger, and Phil Fisher who holds for a very long time. Judge the fund by the companies inside that ETF — do NOT frame your answer around short-term trading, technicals, momentum, or price targets.

Today is {current_date_str}.

{source_line}

Fund Data:
{json.dumps(metrics, indent=2, ensure_ascii=False)}

Score the following dimensions 1–10, where 10 is "a basket Buffett would be content to own forever":

1. Moat — How durable the competitive advantages of the largest holdings are, weighted by size.
2. Financial Strength — Balance sheets, cash generation and returns on capital across the basket.
3. Predictability — How steady the index's combined earnings are over a cycle. Mark down heavy concentration in a few companies, one sector, or one government's policy.
4. Growth — Sustainable, capital-efficient growth in the index's combined earnings per share.

In addition:
- Market Sentiment (0–100) — Read of current news on the index. Important for context, not a primary signal.
- Upcoming Catalysts — 2–3 concrete events that matter to the index (large holdings' earnings, policy or regulatory decisions, index changes) occurring AFTER {current_date_str}.

In the analysis text:
- Name the ETF and its main holdings; the fund itself has no business to describe.
- Say plainly where the basket is concentrated, and what the currency hedging line means for a holder in Thailand.
- The valuation figures come from a simple earnings model with wide ranges. Do not present them as precise.
- Do not tell the reader to buy, sell or switch funds.
- The summary should be a one-or-two-sentence verdict on what the fund OWNS.
{length_line}
Return STRICT JSON only:
{example}
No markdown, no commentary outside the JSON.
"""


def build_review_prompt(
    symbol: str,
    fund_data: dict,
    ratios_data: dict,
    *,
    web_access: bool = True,
    for_claude: bool = False,
) -> str:
    """The stock-review prompt, shared by every provider.

    ``web_access`` says whether the model can search; a model that cannot is
    asked to draw on what it knows rather than told it has web access.
    ``for_claude`` adds the length line and asks for Claude's flatter JSON (see
    claude_reviews).
    """
    fund_data = fund_data or {}
    ratios_data = ratios_data or {}
    if fund_data.get("fund_review_metrics"):
        return _build_fund_review_prompt(
            symbol,
            fund_data["fund_review_metrics"],
            web_access=web_access,
            for_claude=for_claude,
        )
    # Extract key metrics for the prompt
    metrics = {
        "Market Cap": fund_data.get("marketCap"),
        "Trailing P/E": fund_data.get("trailingPE"),
        "Forward P/E": fund_data.get("forwardPE"),
        "Dividend Yield": fund_data.get("dividendYield"),
        "ROE": ratios_data.get("Return on Equity (ROE) (%)"),
        "Gross Margin": ratios_data.get("Gross Profit Margin (%)"),
        "Net Margin": ratios_data.get("Net Profit Margin (%)"),
        "Debt/Equity": ratios_data.get("Debt-to-Equity Ratio"),
        "Current Ratio": ratios_data.get("Current Ratio"),
        "Beta": fund_data.get("beta"),
        "Summary": fund_data.get("longBusinessSummary", "No summary available")[:1000],
    }

    # Get current date for temporal context (market clock, not server local time)
    current_date_str = get_est_today().strftime("%B %d, %Y")

    source_line = (
        "Use the financial data below AND your web access to recent news, earnings, and disclosures."
        if web_access
        else "Use the financial data below AND what you know of the company's recent news, earnings, and disclosures."
    )
    length_line = claude_reviews.LENGTH_LINE if for_claude else ""
    example = claude_reviews.RESPONSE_EXAMPLE if for_claude else _RESPONSE_EXAMPLE

    prompt = f"""
You are evaluating {symbol} for a quality-and-value investor in the tradition of Buffett, Munger, and Phil Fisher. The investor wants a small number of great businesses bought below intrinsic value and held for a very long time. Analyse this business accordingly — do NOT frame your answer around short-term trading, technicals, momentum, or analyst price-target consensus.

Today is {current_date_str}.

{source_line}

Financial Data:
{json.dumps(metrics, indent=2)}

Score the following dimensions 1–10, where 10 is "this is the kind of business Buffett would own forever":

1. Moat — Durability of competitive advantage. Look for: structural cost advantages, network effects, switching costs, intangible assets (brand, regulation, IP), efficient scale. Penalise commodity-like businesses, narrow or fading advantages.
2. Financial Strength — Balance-sheet quality, debt levels relative to owner earnings, interest coverage, cash conversion. A strong moat means little if the balance sheet is fragile.
3. Predictability — Stability and predictability of revenue and free cash flow over the cycle. Cyclical, project-based, or commodity-exposed businesses score lower regardless of recent results.
4. Growth — Sustainable, capital-efficient growth in owner earnings. High-growth businesses that destroy capital (low ROIC, dilution) score lower than slow-growing businesses that compound capital at high rates of return.

In addition:
- Market Sentiment (0–100) — Read of current news and disclosures. Important for context, not a primary signal.
- Upcoming Catalysts — 2–3 concrete fundamental events (earnings, product/regulatory milestones, capital allocation events) occurring AFTER {current_date_str}.

In the analysis text:
- Cite specific business mechanics, not stock-price commentary.
- If you see signs of fundamental deterioration (margin compression, capital misallocation, governance issues), say so plainly.
- Do not recommend the position based on "technical breakout" or "analyst upgrades".
- The summary should be a one-or-two-sentence verdict on the BUSINESS — not the stock chart.
{length_line}
Return STRICT JSON only:
{example}
No markdown, no commentary outside the JSON.
"""

    return prompt


def _reconstruct_from_db(row: dict) -> dict:
    catalysts_raw = row.get("ai_catalysts")
    if catalysts_raw and isinstance(catalysts_raw, str):
        try:
            catalysts = json.loads(catalysts_raw)
        except json.JSONDecodeError:
            catalysts = []
    else:
        catalysts = catalysts_raw or []

    def _score(v):
        return v if isinstance(v, (int, float)) else 0.0

    def _text(v):
        return v if isinstance(v, str) and v.strip() else "N/A"

    return {
        "scorecard": {
            "moat": _score(row.get("ai_moat")),
            "financial_strength": _score(row.get("ai_financial_strength")),
            "predictability": _score(row.get("ai_predictability")),
            "growth": _score(row.get("ai_growth")),
        },
        "analysis": {
            "moat": _text(row.get("ai_moat_analysis")),
            "financial_strength": _text(row.get("ai_financial_strength_analysis")),
            "predictability": _text(row.get("ai_predictability_analysis")),
            "growth_perspective": _text(row.get("ai_growth_perspective_analysis")),
        },
        "summary": row.get("ai_summary"),
        "sentiment": row.get("ai_sentiment"),
        "catalysts": catalysts,
    }


def _cache_path(symbol: str) -> str:
    cache_dir = os.path.join(
        config.get_app_data_dir(), config.CACHE_DIR, "ai_analysis_cache"
    )
    os.makedirs(cache_dir, exist_ok=True)
    return os.path.join(cache_dir, f"{symbol.upper()}_analysis.json")


def _disk_period(symbol: str) -> tuple | None:
    """The fiscal period the disk-cached review of ``symbol`` was written for."""
    try:
        with open(_cache_path(symbol)) as f:
            meta = json.load(f).get("metadata") or {}
    except (OSError, ValueError, AttributeError):
        return None
    return (meta.get("lastFiscalYearEnd"), meta.get("mostRecentQuarter"))


def review_is_current(symbol: str, fund_data: dict | None) -> bool | None:
    """Whether ``symbol``'s stored review was written for the fiscal period
    ``fund_data`` describes: True, False, or None when that is unknown.

    The period comes from ``ai_review_period`` (recorded with every new review),
    else from the disk cache file. Compared the way the disk cache has always
    compared it: a change in either the fiscal year end or the latest quarter
    makes the review stale.
    """
    fund_data = fund_data or {}
    live = (fund_data.get("lastFiscalYearEnd"), fund_data.get("mostRecentQuarter"))
    if not live[0]:
        return None
    period = ai_review_period.recorded(symbol) or _disk_period(symbol)
    if not period or not period[0]:
        return None
    return tuple(period) == live


def cached_review(
    symbol: str,
    fund_data: dict,
    force_refresh: bool = False,
    known_stale: bool = False,
) -> tuple[dict | None, dict | None, dict | None]:
    """A review that can be served without calling a model, if there is one.

    Returns ``(served, stale_result, cached_provenance)``. ``served`` is the
    disk-cached review while it is fresh (same fiscal period, within the TTL),
    else a usable screener-DB row, else None. ``stale_result`` and its
    provenance are what a new review would replace, kept for the history.

    The DB row is not served when it was written for an earlier fiscal period
    than ``fund_data`` describes (see ``review_is_current``), nor, when that
    period is unknown, if the caller already found it stale
    (``known_stale``: the bulk workers, whose own check saw the row's period
    lag the live one). Serving it there would hand back the very review that
    needs replacing, and the next save would restamp it as current.
    """
    fund_data = fund_data or {}
    # --- Caching Logic ---
    cache_path = _cache_path(symbol)

    stale_result = None
    cached_provenance = None
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r") as f:
                cached_data = json.load(f)
                cache_time = cached_data.get("timestamp", 0)
                stale_result = cached_data.get("analysis", {})
                cached_provenance = _cached_provenance(cached_data)

                # --- SMART CACHE INVALIDATION ---
                # We only invalidate if force_refresh is True OR if we detect a change
                # in the company's financial reporting period.
                is_cache_valid = True

                if not force_refresh:
                    # Check for FY/Quarter change if metadata is available
                    if fund_data and "lastFiscalYearEnd" in fund_data:
                        # We might store the metadata in the cache_data for comparison
                        cached_fy = cached_data.get("metadata", {}).get(
                            "lastFiscalYearEnd"
                        )
                        cached_q = cached_data.get("metadata", {}).get(
                            "mostRecentQuarter"
                        )

                        live_fy = fund_data.get("lastFiscalYearEnd")
                        live_q = fund_data.get("mostRecentQuarter")

                        if (
                            live_fy
                            and cached_fy
                            and (live_fy != cached_fy or live_q != cached_q)
                        ):
                            logging.info(
                                f"AI Cache: New financial report detected (FY: {live_fy}, Q: {live_q}). Invalidating cache for {symbol}."
                            )
                            is_cache_valid = False

                    # Also check TTL (legacy fallback if no metadata found)
                    if is_cache_valid and (
                        time.time() - cache_time > config.AI_REVIEW_CACHE_TTL
                    ):
                        logging.info(
                            f"AI Cache: TTL expired for {symbol}. Attempting refresh."
                        )
                        is_cache_valid = False

                if is_cache_valid and not force_refresh:
                    logging.info(f"Using cached AI analysis for {symbol}")

                    if stale_result and "error" not in stale_result:
                        try:
                            from db_utils import update_ai_review_in_cache

                            update_ai_review_in_cache(
                                symbol, stale_result, info=fund_data
                            )
                        except Exception as e_sync:
                            logging.warning(
                                f"AI Analysis: Failed to sync disk-cache to DB for {symbol}: {e_sync}"
                            )

                    return (
                        _with_provenance(stale_result, cached_provenance),
                        stale_result,
                        cached_provenance,
                    )
        except Exception as e_cache:
            logging.warning(f"Failed to read cache for {symbol}: {e_cache}")

    # --- DB CACHE CHECK (Fallback/Primary for sync with screener) ---
    current = None if force_refresh else review_is_current(symbol, fund_data)
    if current is False or (current is None and known_stale):
        logging.info(
            f"AI Cache: stored review of {symbol} predates the latest fiscal period; not serving it from the DB."
        )
    elif not force_refresh:
        try:
            db_results = get_cached_screener_results([symbol])
            if symbol in db_results:
                row = db_results[symbol]
                if row.get("ai_summary") and len(row["ai_summary"]) > 20:
                    db_result = _reconstruct_from_db(row)
                    # If the row pre-dates the per-dimension text columns, all
                    # four narratives will be "N/A". Treat that as a cache miss
                    # so we regenerate and backfill the DB with real text.
                    analysis = db_result.get("analysis", {})
                    if any(v and v != "N/A" for v in analysis.values()):
                        logging.info(
                            f"AI Cache: Found valid review in DB for {symbol}. Returning."
                        )
                        # The DB row borrows the cache file's provenance only
                        # when it is the same review, word for word.
                        same_review = bool(stale_result) and stale_result.get(
                            "summary"
                        ) == db_result.get("summary")
                        return (
                            _with_provenance(
                                db_result, cached_provenance if same_review else None
                            ),
                            stale_result,
                            cached_provenance,
                        )
                    logging.info(
                        f"AI Cache: DB row for {symbol} lacks per-dimension narratives; regenerating to backfill."
                    )
        except Exception as e_db_cache:
            logging.warning(
                f"AI Cache: Failed to read from DB for {symbol}: {e_db_cache}"
            )

    return None, stale_result, cached_provenance


def save_new_review(
    symbol: str,
    result: dict,
    fund_data: dict,
    *,
    model: str,
    search_included: bool,
    stale_result: dict | None = None,
    cached_provenance: dict | None = None,
    usage: dict | None = None,
) -> None:
    """Keep a freshly written review: archive what it replaces, write the disk
    cache, and sync the screener DB through update_ai_review_in_cache.

    Shared by the Gemini chain, an on-demand Claude review and the Claude batch
    workers. ``usage`` (tokens and cost) is kept in the cache file when known.
    """
    fund_data = fund_data or {}
    cache_path = _cache_path(symbol)
    # Keep the review(s) this one is about to overwrite, so the
    # clients can compare. Never allowed to cost the new review.
    try:
        replaced = []
        if stale_result:
            replaced.append(_with_provenance(stale_result, cached_provenance))
        row = get_cached_screener_results([symbol]).get(symbol.upper())
        if row and row.get("ai_summary"):
            db_review = _reconstruct_from_db(row)
            same = bool(stale_result) and stale_result.get("summary") == db_review.get(
                "summary"
            )
            replaced.append(
                _with_provenance(db_review, cached_provenance if same else None)
            )
        new_summary = (result.get("summary") or "").strip()
        replaced = [
            r for r in replaced if (r.get("summary") or "").strip() != new_summary
        ]
        if replaced:
            kept = ai_review_history.archive(symbol, replaced)
            logging.info(f"AI Analysis: kept {kept} earlier review(s) of {symbol}.")
    except Exception as e_hist:
        logging.warning(
            f"AI Analysis: could not keep the earlier review of {symbol}: {e_hist}"
        )

    # Save to cache
    try:
        metadata = {
            "lastFiscalYearEnd": fund_data.get("lastFiscalYearEnd"),
            "mostRecentQuarter": fund_data.get("mostRecentQuarter"),
            "generated_at": get_est_now().isoformat(),
        }
        with open(cache_path, "w") as f:
            json.dump(
                {
                    "timestamp": time.time(),
                    "analysis": result,
                    "model_used": model,
                    "search_included": search_included,
                    "metadata": metadata,
                    **({"usage": usage} if usage else {}),
                },
                f,
            )

        # Sync to global screener cache
        try:
            from db_utils import update_ai_review_in_cache

            update_ai_review_in_cache(symbol, result, info=fund_data)
            # Only once the DB holds the new review: recorded earlier, a failed
            # write would leave the old review marked current.
            ai_review_period.record(
                symbol, fund_data, result.get("generated_at"), model
            )
        except Exception as e_db:
            logging.warning(
                f"Failed to sync AI review to DB cache for {symbol}: {e_db}"
            )
    except Exception as e_save:
        logging.warning(f"Failed to save cache for {symbol}: {e_save}")


def _claude_review(
    symbol: str,
    fund_data: dict,
    ratios_data: dict,
    stale_result: dict | None,
    cached_provenance: dict | None,
) -> dict | None:
    """An on-demand review from Claude, saved like any other; None on failure."""
    model = claude_reviews.claude_model("on_demand")
    prompt = build_review_prompt(
        symbol, fund_data, ratios_data, web_access=False, for_claude=True
    )
    logging.info(
        f"AI Analysis: Attempting review for {symbol} using Claude '{model}'..."
    )
    try:
        result, reason, usage = claude_reviews.review_now(symbol, prompt, model)
    except Exception as e:  # missing credentials, SDK not installed, ...
        result, reason, usage = None, f"{type(e).__name__}: {e}", None
    if result is None:
        logging.warning(f"AI Analysis: Claude review of {symbol} failed: {reason}")
        return None
    result["search_grounded"] = False
    result["generated_at"] = get_est_now().isoformat()
    save_new_review(
        symbol,
        result,
        fund_data,
        model=result["model"],
        search_included=False,
        stale_result=stale_result,
        cached_provenance=cached_provenance,
        usage=usage,
    )
    return _with_provenance(result, None)


def generate_stock_review(
    symbol: str,
    fund_data: dict,
    ratios_data: dict,
    force_refresh: bool = False,
    use_search: bool = True,
    models: list[str] | None = None,
    known_stale: bool = False,
) -> dict:
    """
    Generates a comprehensive stock review using Gemini/Gemma models.
    Includes file-based caching and a fallback chain to handle rate limits.

    ``models`` overrides the fallback chain. The bulk workers pass
    ``BATCH_REVIEW_MODELS`` so a full-universe run does not bill at Neon rates.

    ``known_stale`` is for the bulk workers: their own check found the stored
    review older than the latest fiscal period (see ``cached_review``).

    With ``INVESTA_AI_REVIEW_PROVIDER=anthropic`` the review goes to Claude
    (server/claude_reviews.py) first, and the Gemini chain is the fallback.

    All screener-cache reads/writes go through the global screener DB.
    """
    logging.info(
        f"AI Analysis: Generating review for {symbol} (force_refresh={force_refresh})"
    )
    fund_data = fund_data or {}
    ratios_data = ratios_data or {}

    served, stale_result, cached_provenance = cached_review(
        symbol, fund_data, force_refresh, known_stale=known_stale
    )
    if served is not None:
        return served

    if claude_reviews.review_provider() == "anthropic":
        claude_result = _claude_review(
            symbol, fund_data, ratios_data, stale_result, cached_provenance
        )
        if claude_result is not None:
            return claude_result
        logging.warning(f"AI Analysis: falling back to Gemini for {symbol}.")

    # --- API Logic ---
    api_key = config.GEMINI_API_KEY
    if not api_key:
        return {"error": "GEMINI_API_KEY not found in environment."}

    prompt = build_review_prompt(symbol, fund_data, ratios_data)

    # Base payload without tools
    base_payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"response_mime_type": "application/json"},
    }

    # --- FALLBACK CHAIN LOGIC ---
    import random

    initial_jitter = random.random() * 5
    time.sleep(initial_jitter)

    quota_exhausted = False

    for model in models or FALLBACK_MODELS:
        base_url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

        # Search grounding only where it is enabled (see SEARCH_GROUNDED_MODELS).
        # If the grounded call fails, the same model is retried without search.
        if use_search and model in SEARCH_GROUNDED_MODELS:
            search_options = [True, False]
        else:
            search_options = [False]

        for current_search_setting in search_options:
            logging.info(
                f"AI Analysis: Attempting review for {symbol} using model '{model}' (Search: {current_search_setting})..."
            )

            # Create a model-specific and search-specific payload
            current_payload = json.loads(json.dumps(base_payload))  # Deep copy

            if current_search_setting:
                current_payload["tools"] = [{"google_search": {}}]

            try:
                response = requests.post(
                    f"{base_url}?key={api_key}",
                    headers={"Content-Type": "application/json"},
                    json=current_payload,
                    # A grounded Neon review measured over 60 s (search plus
                    # about 2k thinking tokens). A timed-out call is still
                    # billed, so wait for it. The clients allow 300 s.
                    timeout=150 if current_search_setting else 90,
                )

                # Check for rate limits or server errors
                if response.status_code == 429 or 500 <= response.status_code < 600:
                    logging.warning(
                        f"AI Analysis: Model '{model}' (Search: {current_search_setting}) failed (status {response.status_code}). Response: {response.text[:200]}..."
                    )
                    if "exceeded your current quota" in response.text and not (
                        is_free_tier_model_quota(response.text)
                    ):
                        logging.warning(
                            f"Hard quota limit reached for {model}. Stopping fallback to prevent charges."
                        )
                        quota_exhausted = True
                        break
                    # If this was with search, the inner loop will try without search.
                    # If this was already without search, we break to the next model.
                    continue

                response.raise_for_status()

                data = response.json()
                content_text = data["candidates"][0]["content"]["parts"][0]["text"]

                # Robust JSON extraction: Find the substring between first '{' and last '}'
                try:
                    start_idx = content_text.find("{")
                    end_idx = content_text.rfind("}")

                    if start_idx != -1 and end_idx != -1 and end_idx >= start_idx:
                        json_str = content_text[start_idx : end_idx + 1]
                        result = json.loads(json_str)
                    else:
                        # Fallback if no braces found
                        result = json.loads(content_text)
                except json.JSONDecodeError as e:
                    logging.warning(
                        f"JSON Parse Error for {model}: {e}. Content preview: {content_text[:100]}..."
                    )
                    continue  # Try next option or next model

                # Record which model wrote this, and whether it actually
                # searched: the tool being offered does not mean it was used.
                grounding = data["candidates"][0].get("groundingMetadata") or {}
                result["model"] = model
                result["search_grounded"] = bool(grounding.get("webSearchQueries"))
                result["generated_at"] = get_est_now().isoformat()

                save_new_review(
                    symbol,
                    result,
                    fund_data,
                    model=model,
                    search_included=current_search_setting,
                    stale_result=stale_result,
                    cached_provenance=cached_provenance,
                )

                return _with_provenance(result, None)

            except Exception as e:
                error_msg = str(e)
                if (
                    isinstance(e, requests.exceptions.HTTPError)
                    and e.response is not None
                ):
                    error_msg += f" | Body: {e.response.text}"
                logging.warning(
                    f"AI Analysis: Model '{model}' (Search: {current_search_setting}) failed completely. Error: {error_msg}"
                )
                continue  # Try next option or next model

        if quota_exhausted:
            break

    logging.error(f"AI Analysis: All models in fallback chain failed for {symbol}.")
    if stale_result:
        logging.info(f"AI Analysis: RETURNING STALE CACHE FOR {symbol} as last resort.")
        return _with_provenance(stale_result, cached_provenance)

    if quota_exhausted:
        return {"error": "QUOTA_EXHAUSTED"}

    return {"error": "AI Generation failed across all fallback models."}

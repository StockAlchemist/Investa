import json

from server.gemini_models import (
    BATCH_REVIEW_MODELS,
    CHAT_MODELS,
    FAST_MODELS,
    REVIEW_MODELS,
    SEARCH_GROUNDED_MODELS,
    VISION_MODELS,
    is_free_tier_model_quota,
)

# Investa's Gemini spend comes out of the US$10 a month of Developer Program
# credits. Pro-class models are for reviews the user asks for, never bulk runs.
CURRENT_MODELS = {
    "gemini-4-neon",
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
}
PRO_CLASS = {"gemini-4-neon", "gemini-4-carbon", "gemini-4-argon"}
CHAINS = (REVIEW_MODELS, BATCH_REVIEW_MODELS, CHAT_MODELS, VISION_MODELS, FAST_MODELS)


def _quota_429(*quota_ids: str) -> str:
    return json.dumps(
        {
            "error": {
                "code": 429,
                "message": "You exceeded your current quota, please check your plan and billing details.",
                "details": [
                    {"@type": "type.googleapis.com/google.rpc.Help"},
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [{"quotaId": q} for q in quota_ids],
                    },
                ],
            }
        }
    )


def test_free_tier_per_model_quota_moves_on():
    # The body Gemini returns for gemini-4-neon on a free key (limit 0).
    body = _quota_429(
        "GenerateContentInputTokensPerModelPerDay-FreeTier",
        "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
        "GenerateRequestsPerMinutePerProjectPerModel-FreeTier",
    )
    assert is_free_tier_model_quota(body)


def test_any_non_free_tier_quota_stops_the_chain():
    assert not is_free_tier_model_quota(
        _quota_429(
            "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
            "GenerateContentPaidTierSpendCap",
        )
    )
    assert not is_free_tier_model_quota(_quota_429())  # no violations listed
    assert not is_free_tier_model_quota("not json")
    assert not is_free_tier_model_quota('{"error": "flat string"}')


def test_chains_use_only_pinned_current_models():
    for chain in CHAINS:
        assert chain, "empty chain"
        assert len(set(chain)) == len(chain)
        assert set(chain) <= CURRENT_MODELS, chain
    assert REVIEW_MODELS[0] == "gemini-4-neon"


def test_bulk_runs_stay_cheap():
    # One S&P 500 + 400 pass is ~900 reviews: on Neon with search that is
    # about $120, a year of credits.
    assert BATCH_REVIEW_MODELS[0] == "gemini-3.5-flash-lite"
    assert not set(BATCH_REVIEW_MODELS) & PRO_CLASS
    assert not set(BATCH_REVIEW_MODELS) & SEARCH_GROUNDED_MODELS
    for chain in (CHAT_MODELS, VISION_MODELS, FAST_MODELS):
        assert not set(chain) & PRO_CLASS, chain


def test_search_only_on_on_demand_review_models():
    assert SEARCH_GROUNDED_MODELS <= set(REVIEW_MODELS)

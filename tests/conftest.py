"""Settings every test starts from."""

import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

import config  # noqa: E402, F401  (loads .env now, so the fixture below wins)


@pytest.fixture(autouse=True)
def _default_ai_review_provider(monkeypatch):
    """Start every test on the default provider, not the one in the developer's
    .env. With Claude chosen in Settings, the Gemini review tests sent their
    prompts to the real Anthropic API, which is billed."""
    monkeypatch.delenv("INVESTA_AI_REVIEW_PROVIDER", raising=False)

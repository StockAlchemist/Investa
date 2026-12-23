"""Claude as a stock-review provider: the review's schema, its provenance, the
batch path the bulk workers take, and the switch that keeps Gemini the default.

No test here calls the Anthropic API: every client is a fake.
"""

import json
import os
import re
import sqlite3
import sys
import time
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

import ai_review_batch  # noqa: E402
import config  # noqa: E402
import db_utils  # noqa: E402
import server.ai_analyzer as aa  # noqa: E402
from server import claude_reviews as cr  # noqa: E402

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
    "catalysts": [{"event": "Q1 earnings", "date": "Jan 2027", "impact": "High"}],
}

USAGE = NS(
    input_tokens=1460,
    output_tokens=1800,
    cache_read_input_tokens=0,
    cache_creation_input_tokens=0,
)


def _message(review=REVIEW, stop="end_turn", model="claude-opus-5-6", text=None):
    body = text if text is not None else json.dumps(review)
    return NS(
        stop_reason=stop,
        model=model,
        usage=USAGE,
        content=[NS(type="thinking", thinking=""), NS(type="text", text=body)],
    )


# --- the review's shape -------------------------------------------------------


def _example_json(prompt: str | None = None) -> dict:
    """The JSON example the prompt shows the model, parsed out of the prompt."""
    prompt = prompt or aa.build_review_prompt("ACME", {}, {})
    block = prompt[prompt.index("Return STRICT JSON only:") :]
    block = block[block.index("{") : block.rindex("}") + 1]
    return json.loads(block)


def _walk(schema, path="$"):
    yield path, schema
    for name, sub in schema.get("properties", {}).items():
        yield from _walk(sub, f"{path}.{name}")
    if "items" in schema:
        yield from _walk(schema["items"], f"{path}[]")


def test_schema_has_every_field_the_prompt_asks_for():
    example = _example_json()
    props = cr.REVIEW_SCHEMA["properties"]
    assert set(props) == set(example)
    assert set(props["scorecard"]["properties"]) == set(example["scorecard"])
    assert set(props["analysis"]["properties"]) == set(example["analysis"])
    catalyst = props["catalysts"]["items"]["properties"]
    assert set(catalyst) == set(example["catalysts"][0])


def test_schema_requires_every_field_and_forbids_extras():
    # A test review without the schema silently dropped "summary".
    for path, node in [*_walk(cr.REVIEW_SCHEMA), *_walk(cr.REQUEST_SCHEMA)]:
        if node.get("type") == "object":
            assert node["additionalProperties"] is False, path
            assert set(node["required"]) == set(node["properties"]), path


def test_schema_uses_only_keywords_structured_outputs_accepts():
    banned = {"minimum", "maximum", "minLength", "maxLength", "nullable", "pattern"}
    for path, node in [*_walk(cr.REVIEW_SCHEMA), *_walk(cr.REQUEST_SCHEMA)]:
        assert not banned & set(node), path


def test_request_sends_schema_and_medium_effort_and_no_thinking():
    params = cr.request_params("prompt", "claude-sonnet-5-6")
    assert "thinking" not in params  # always on for these models
    assert params["output_config"]["effort"] == "medium"
    fmt = params["output_config"]["format"]
    assert fmt == {"type": "json_schema", "schema": cr.REQUEST_SCHEMA}
    assert params["max_tokens"] >= 8000


def test_claude_prompt_and_request_schema_ask_for_the_same_flat_fields():
    # Asked for an "analysis" object, Opus wrote "summary" inside it and the
    # schema cut off 279 of 902 reviews.
    prompt = aa.build_review_prompt("ACME", {}, {}, web_access=False, for_claude=True)
    example = _example_json(prompt)
    schema = cr.request_params(prompt, "m")["output_config"]["format"]["schema"]
    assert list(schema["properties"]) == list(example) == schema["required"]
    assert "analysis" not in example
    assert not any(isinstance(v, str) for v in example["scorecard"].values())


def test_parse_groups_the_flat_analysis_for_the_clients():
    flat = {k: v for k, v in REVIEW.items() if k != "analysis"}
    flat.update(
        moat_analysis="Wide.",
        financial_strength_analysis="Strong.",
        predictability_analysis="Steady.",
        growth_analysis="Moderate.",
    )
    review, reason = cr.parse_review(_message(flat))
    assert reason == "ok" and review == REVIEW
    del flat["growth_analysis"]
    review, reason = cr.parse_review(_message(flat))
    assert review is None and reason == "missing analysis.growth_perspective"


def test_claude_prompt_carries_the_length_line_and_gemini_prompt_does_not():
    claude = aa.build_review_prompt("ACME", {}, {}, web_access=False, for_claude=True)
    gemini = aa.build_review_prompt("ACME", {}, {})
    assert "about 80 words for each analysis field" in claude
    assert "at most 40 words for the summary" in claude
    assert "one short line per catalyst" in claude
    assert cr.LENGTH_LINE not in gemini
    # Gemini's prompt is unchanged; Claude is not told it can search.
    assert "your web access" in gemini
    assert "your web access" not in claude


# --- reading a response -------------------------------------------------------


def test_parse_reads_the_last_text_block():
    review, reason = cr.parse_review(_message())
    assert reason == "ok" and review["summary"] == REVIEW["summary"]


@pytest.mark.parametrize("stop", ["max_tokens", "refusal", "schema_enforcement_failed"])
def test_parse_discards_anything_but_end_turn(stop):
    assert cr.parse_review(_message(stop=stop))[0] is None


def test_parse_rejects_a_review_missing_its_summary():
    broken = {k: v for k, v in REVIEW.items() if k != "summary"}
    review, reason = cr.parse_review(_message(broken))
    assert review is None and "summary" in reason


def test_parse_rejects_invalid_json():
    assert cr.parse_review(_message(text='{"scorecard": '))[0] is None


# --- cost ---------------------------------------------------------------------


def test_cost_matches_the_measured_review():
    u = cr.usage_dict(USAGE)
    # Sonnet 5.6 at batch rates: (1460 * $2 + 1800 * $10) / 1M / 2.
    assert cr.cost_usd(u, "claude-sonnet-5-6", batch=True) == pytest.approx(0.01046)
    assert cr.cost_usd(u, "claude-opus-5-6", batch=False) == pytest.approx(0.04184)
    assert cr.cost_usd(u, "claude-unknown", batch=True) is None


def test_usage_is_logged_per_review(caplog):
    caplog.set_level("INFO")
    record = cr.log_usage("ACME", "claude-sonnet-5-6", USAGE, batch=True)
    assert record["cost_usd"] == pytest.approx(0.01046)
    assert (
        "ACME" in caplog.text and "in=1460" in caplog.text and "$0.0105" in caplog.text
    )


# --- custom ids ---------------------------------------------------------------


@pytest.mark.parametrize("symbol", ["AAPL", "BRK.B", "BF-B", "RDS^A"])
def test_custom_id_round_trips_and_is_legal(symbol):
    cid = cr.custom_id(symbol, "sp500")
    assert re.fullmatch(r"[A-Za-z0-9_-]{1,64}", cid)
    assert cr.parse_custom_id(cid) == (symbol, "sp500")


# --- the provider switch ------------------------------------------------------


def test_gemini_is_the_default(monkeypatch):
    monkeypatch.delenv(cr.PROVIDER_ENV, raising=False)
    assert cr.review_provider() == "gemini"
    monkeypatch.setenv(cr.PROVIDER_ENV, "nonsense")
    assert cr.review_provider() == "gemini"
    monkeypatch.setenv(cr.PROVIDER_ENV, " Anthropic ")
    assert cr.review_provider() == "anthropic"


def test_route_models_and_overrides(monkeypatch):
    monkeypatch.delenv("INVESTA_CLAUDE_BULK_MODEL", raising=False)
    monkeypatch.delenv("INVESTA_CLAUDE_REVIEW_MODEL", raising=False)
    assert cr.claude_model("bulk") == "claude-sonnet-5-6"
    assert cr.claude_model("on_demand") == "claude-opus-5-6"
    monkeypatch.setenv("INVESTA_CLAUDE_BULK_MODEL", cr.CHEAP_REVIEW_MODEL)
    assert cr.claude_model("bulk") == "claude-haiku-5-5"


def test_settings_accept_only_known_providers():
    from pydantic import ValidationError

    from server.routes.settings import SettingsUpdate

    assert (
        SettingsUpdate(ai_review_provider="anthropic").ai_review_provider == "anthropic"
    )
    with pytest.raises(ValidationError):
        SettingsUpdate(ai_review_provider="openai")


# --- on-demand reviews --------------------------------------------------------


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "get_app_data_dir", lambda: str(tmp_path))
    monkeypatch.setattr(config, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(aa.time, "sleep", lambda s: None)
    synced = []
    monkeypatch.setattr(
        db_utils,
        "update_ai_review_in_cache",
        lambda symbol, review, info=None, universe="manual": synced.append(
            (symbol, review, universe)
        ),
    )
    history_db = str(tmp_path / "screener.db")
    monkeypatch.setattr(
        db_utils, "open_screener_db_conn", lambda: sqlite3.connect(history_db)
    )
    monkeypatch.setattr(aa, "get_cached_screener_results", lambda syms: {})
    gemini_calls = []
    monkeypatch.setattr(
        aa.requests, "post", lambda *a, **k: gemini_calls.append(a) or 1 / 0
    )
    cache_dir = os.path.join(str(tmp_path), config.CACHE_DIR, "ai_analysis_cache")
    return {"synced": synced, "gemini_calls": gemini_calls, "cache_dir": cache_dir}


class _FakeMessages:
    def __init__(self, message):
        self.message = message
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.message


def test_claude_review_records_its_model_usage_and_no_search(env, monkeypatch):
    monkeypatch.setenv(cr.PROVIDER_ENV, "anthropic")
    fake = _FakeMessages(_message())
    monkeypatch.setattr(cr, "make_client", lambda: NS(beta=NS(messages=fake)))

    out = aa.generate_stock_review("ACME", {}, {}, force_refresh=True)

    assert out["model"] == "claude-opus-5-6"
    assert out["model_label"] == "Claude Opus 5.6"
    assert out["search_grounded"] is False
    assert out["generated_at"][:4].isdigit()
    assert out["summary"] == REVIEW["summary"]
    assert env["gemini_calls"] == []  # Gemini never asked
    sent = fake.calls[0]
    assert sent["model"] == "claude-opus-5-6"
    assert sent["output_config"]["format"]["schema"] is cr.REQUEST_SCHEMA
    assert "thinking" not in sent
    with open(os.path.join(env["cache_dir"], "ACME_analysis.json")) as f:
        cached = json.load(f)
    assert cached["model_used"] == "claude-opus-5-6"
    assert cached["usage"]["output_tokens"] == 1800
    assert cached["usage"]["cost_usd"] == pytest.approx(0.04184)
    assert env["synced"] and env["synced"][0][0] == "ACME"


def test_claude_failure_falls_back_to_gemini(env, monkeypatch):
    monkeypatch.setenv(cr.PROVIDER_ENV, "anthropic")
    fake = _FakeMessages(_message(stop="schema_enforcement_failed"))
    monkeypatch.setattr(cr, "make_client", lambda: NS(beta=NS(messages=fake)))
    out = aa.generate_stock_review("ACME", {}, {}, force_refresh=True)
    assert env["gemini_calls"]  # the Gemini chain was tried next
    assert "error" in out


def test_gemini_default_never_builds_a_claude_client(env, monkeypatch):
    monkeypatch.delenv(cr.PROVIDER_ENV, raising=False)
    monkeypatch.setattr(cr, "make_client", lambda: pytest.fail("Claude called"))
    aa.generate_stock_review("ACME", {}, {}, force_refresh=True)
    assert env["gemini_calls"]


# --- the bulk batch path ------------------------------------------------------


class _FakeBatches:
    """Batches API stand-in: ends on the second poll, results in any order."""

    def __init__(self, fail_symbols=()):
        self.created = []
        self.polls = 0
        self.fail = set(fail_symbols)

    def create(self, requests):
        self.created.append(list(requests))
        return NS(id=f"msgbatch_{len(self.created)}")

    def retrieve(self, batch_id):
        self.polls += 1
        ended = self.polls % 2 == 0
        counts = NS(
            processing=0 if ended else 2, succeeded=2, errored=0, expired=0, canceled=0
        )
        return NS(
            processing_status="ended" if ended else "in_progress", request_counts=counts
        )

    def results(self, batch_id):
        n = int(batch_id.rsplit("_", 1)[1])
        for req in reversed(self.created[n - 1]):
            symbol, _ = cr.parse_custom_id(req["custom_id"])
            if symbol in self.fail:
                err = NS(error=NS(type="overloaded_error", message="busy"))
                yield NS(
                    custom_id=req["custom_id"], result=NS(type="errored", error=err)
                )
            else:
                msg = _message(model=req["params"]["model"])
                yield NS(
                    custom_id=req["custom_id"], result=NS(type="succeeded", message=msg)
                )


@pytest.fixture
def batch_env(env, monkeypatch):
    saved = []
    sleeps = []
    batches = _FakeBatches(fail_symbols={"FAIL"})
    client = NS(messages=NS(batches=batches))
    monkeypatch.setattr(cr, "make_client", lambda: client)
    monkeypatch.delenv("INVESTA_CLAUDE_BULK_MODEL", raising=False)

    def run(jobs, **kw):
        return ai_review_batch.run_claude_batch(
            jobs,
            fund_data_for=lambda s: {"symbol": s},
            save_to_universe=lambda sym, review, fd, uni: saved.append(
                (sym, uni, review)
            ),
            client=client,
            sleep=sleeps.append,
            **kw,
        )

    return {**env, "saved": saved, "sleeps": sleeps, "batches": batches, "run": run}


def _jobs(*pairs):
    return [ai_review_batch.ReviewJob(s, u, {"symbol": s}, {}) for s, u in pairs]


def test_one_batch_for_every_ticker_written_through_the_cache_path(batch_env):
    written = batch_env["run"](
        _jobs(("BRK.B", "sp500"), ("RS", "sp400"), ("FAIL", "sp400"))
    )

    assert len(batch_env["batches"].created) == 1  # one job for both universes
    reqs = batch_env["batches"].created[0]
    assert {r["custom_id"] for r in reqs} == {"sp500-BRK_2EB", "sp400-RS", "sp400-FAIL"}
    for r in reqs:
        assert r["params"]["model"] == "claude-sonnet-5-6"
        assert r["params"]["output_config"]["format"]["schema"] is cr.REQUEST_SCHEMA
        assert cr.LENGTH_LINE in r["params"]["messages"][0]["content"]

    assert written == 2  # FAIL errored and is left for the next pass
    by_symbol = {s: (u, r) for s, u, r in batch_env["saved"]}
    assert set(by_symbol) == {"BRK.B", "RS"}
    assert by_symbol["BRK.B"][0] == "sp500" and by_symbol["RS"][0] == "sp400"
    review = by_symbol["RS"][1]
    assert review["model"] == "claude-sonnet-5-6"
    assert review["model_label"] == "Claude Sonnet 5.6"
    assert review["search_grounded"] is False
    # update_ai_review_in_cache saw each review, and the disk cache kept usage.
    assert {s for s, _, _ in batch_env["synced"]} == {"BRK.B", "RS"}
    with open(os.path.join(batch_env["cache_dir"], "RS_analysis.json")) as f:
        assert json.load(f)["usage"]["batch"] is True
    # No per-ticker sleeps: only batch polls, at the poll interval.
    assert batch_env["sleeps"] == [60.0]
    assert ai_review_batch._load_state() == {}


def test_a_symbol_in_two_universes_is_reviewed_once(batch_env):
    batch_env["run"](_jobs(("ACME", "sp500"), ("ACME", "russell2000")))
    assert len(batch_env["batches"].created[0]) == 1
    assert sorted(u for _, u, _ in batch_env["saved"]) == ["russell2000", "sp500"]


def test_fresh_cached_review_is_served_without_a_batch(batch_env):
    os.makedirs(batch_env["cache_dir"], exist_ok=True)
    with open(os.path.join(batch_env["cache_dir"], "ACME_analysis.json"), "w") as f:
        json.dump(
            {
                "timestamp": time.time(),
                "analysis": REVIEW,
                "model_used": "gemini-4-neon",
            },
            f,
        )
    written = batch_env["run"](_jobs(("ACME", "sp500")))
    assert written == 1 and batch_env["batches"].created == []
    assert batch_env["saved"][0][2]["model"] == "gemini-4-neon"


def test_a_batch_left_by_a_crashed_run_is_collected_not_resubmitted(batch_env):
    ai_review_batch._save_state(
        {
            "msgbatch_1": {
                "model": "claude-sonnet-5-6",
                "submitted_at": "2026-12-22T10:00:00-05:00",
                "universes": {"RS": ["sp400"]},
            }
        }
    )
    batch_env["batches"].created.append(
        [{"custom_id": "sp400-RS", "params": {"model": "claude-sonnet-5-6"}}]
    )
    written = batch_env["run"]([])
    assert written == 1
    assert len(batch_env["batches"].created) == 1  # nothing new submitted
    assert batch_env["saved"][0][:2] == ("RS", "sp400")
    assert ai_review_batch._load_state() == {}


def test_dry_run_submits_nothing_and_writes_nothing(batch_env):
    written = batch_env["run"](_jobs(("RS", "sp400")), dry_run=True)
    assert written == 0
    assert batch_env["batches"].created == []
    assert batch_env["saved"] == [] and batch_env["synced"] == []


def test_no_write_submits_but_writes_nothing(batch_env):
    written = batch_env["run"](_jobs(("RS", "sp400")), no_write=True)
    assert written == 1
    assert len(batch_env["batches"].created) == 1
    assert batch_env["saved"] == [] and batch_env["synced"] == []

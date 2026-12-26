"""ClaudeBrain through the real Anthropic SDK against a fake HTTP server (no network, no cost)."""

import json

import anthropic
import httpx2
import pytest

from achievement_planner import AchievementPlan
from ai_providers import DEFAULT_PROVIDER, PROVIDERS, ClaudeProviderBrain
from claude_brain import DEFAULT_MODEL, MODELS, PRICING, Decision
from test_providers import DEC

def _brain(text: str, stop_reason: str = "end_turn", model: str = DEFAULT_MODEL):
    sent = {}

    def reply(request):
        sent.update(json.loads(request.content), beta=request.headers.get("anthropic-beta", ""))
        return httpx2.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": model, "stop_reason": stop_reason,
            "stop_sequence": None, "usage": {"input_tokens": 1_000_000, "output_tokens": 100_000},
            "content": [{"type": "thinking", "thinking": "", "signature": "s"}, {"type": "text", "text": text}]})

    brain = ClaudeProviderBrain(model=model, api_key="test")
    brain.client = anthropic.Anthropic(api_key="test", max_retries=0,
                                       http_client=httpx2.Client(transport=httpx2.MockTransport(reply)))
    return brain, sent


def test_decide_sends_the_schema_and_reads_the_answer():
    brain, sent = _brain(Decision(**DEC).model_dump_json())
    res = brain.decide(b"jpg", "obj", "GUIDE", "tele", [])
    assert res.error is None and res.decision.action == "follow_gps"
    assert sent["model"] == "claude-sonnet-5-6" and sent["fallbacks"] == "default"
    assert "server-side-fallback" in sent["beta"] and "thinking" not in sent
    fmt = sent["output_config"]["format"]
    assert sent["output_config"]["effort"] == "low" and fmt["type"] == "json_schema"
    assert "action" in fmt["schema"]["properties"]


@pytest.mark.parametrize("stop, words", [("schema_enforcement_failed", "expected format"),
                                         ("max_tokens", "max_tokens"), ("refusal", "declined"),
                                         ("end_turn", "No parsable")])
def test_a_cut_off_answer_is_an_error_and_still_costs(stop, words):
    brain, _ = _brain('{"observation": "cut o', stop)
    res = brain.decide(b"jpg", "obj", "", "tele", [])
    assert res.decision is None and words in res.error
    assert res.call_cost_usd == pytest.approx(3.0) and brain.usage.cost_usd == pytest.approx(3.0)
    plan = brain.structured("sys", "text", AchievementPlan)
    assert plan.obj is None and words in plan.error and plan.cost == pytest.approx(3.0)


def test_claude_lists_agree():
    info = PROVIDERS[DEFAULT_PROVIDER]
    assert info.default_model == DEFAULT_MODEL and {m.id for m in info.models} == set(MODELS) == set(PRICING)
    assert all(m.price == PRICING[m.id] for m in info.models)
    assert "claude-sonnet-5-5" in MODELS  # a saved choice of the previous model keeps working

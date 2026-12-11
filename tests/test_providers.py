"""AI provider backends against fake SDK clients (no network, no cost)."""

import datetime as dt
from types import SimpleNamespace as NS

import pytest

import ai_providers as ap
import secrets_store
from claude_brain import Decision

DEC = dict(observation="o", reasoning="r", action="follow_gps", button="none", hold_seconds=99, speed=5,
           stick_x=0, stick_y=0, zoom=0, target_x=0.5, target_y=0.5, progress_note="n", target_status="working", pickups_seen=[],
           trophies_seen=[], needs_seen=[], hazards_seen=[])


def test_catalogue_is_consistent():
    for info in ap.PROVIDERS.values():
        if info.models:
            assert info.model(info.default_model) is not None, info.key
            assert len({m.id for m in info.models}) == len(info.models)
            assert info.model(info.default_model).vision
    assert ap.DEFAULT_PROVIDER == "claude"
    label = ap.model_label(ap.PROVIDERS["hetzner"].models[0], "€")
    assert "zai-org/GLM-5.3-Flash" in label and "€0.1 in" in label


def test_dated_price_change():
    m = ap.PROVIDERS["gemini"].model("gemini-3.8-flash")
    assert m.price_on(dt.date(2026, 12, 10))[0] == 0.75
    assert m.price_on(dt.date(2027, 1, 1))[0] == 1.50
    assert ap.estimate("openai", "gpt-6-luna", 1_000_000, 1_000_000) == pytest.approx(0.60)
    assert ap.estimate("custom", "whatever", 10, 10) == 0.0


def test_key_shapes():
    assert secrets_store.looks_like_key("sk-proj-abcdefghijklmnop", "openai")
    assert not secrets_store.looks_like_key("hello world key", "openai")
    assert secrets_store.looks_like_key("AIzaSyA1234567890abcdef", "gemini")
    assert secrets_store.looks_like_key("hz_abcdefghijklmnopqrstu", "hetzner")
    assert not secrets_store.looks_like_key("sk-proj-abcdefghijklmnop", "claude")


# --------------------------------------------------------------------- OpenAI
class FakeResponses:
    def __init__(self, parsed):
        self.parsed = parsed
        self.kwargs = None

    def parse(self, **kw):
        self.kwargs = kw
        usage = NS(input_tokens=1200, output_tokens=100, input_tokens_details=NS(cached_tokens=200))
        return NS(model="gpt-6.2-sol", usage=usage, output_parsed=self.parsed, output=[])


def test_openai_decide_clamps_and_costs():
    fake = FakeResponses(Decision(**DEC))
    brain = ap.OpenAIBrain("gpt-6.2-sol", "low", client=NS(responses=fake))
    res = brain.decide(b"jpg", "obj", "GUIDE", "tele", [])
    assert res.decision.hold_seconds == 15.0 and res.decision.speed == 1.0
    content = fake.kwargs["input"][0]["content"]
    assert content[0]["type"] == "input_image" and content[0]["image_url"].startswith("data:image/jpeg;base64,")
    assert fake.kwargs["reasoning"] == {"effort": "low"} and "GUIDE" in fake.kwargs["instructions"]
    assert res.call_cost_usd == pytest.approx((1000 * 2.0 + 200 * 0.10 + 100 * 10.0) / 1e6)
    assert brain.usage.calls == 1


def test_openai_no_parse_is_an_error():
    brain = ap.OpenAIBrain("gpt-6.2-sol", client=NS(responses=FakeResponses(None)))
    assert brain.decide(b"j", "o", "", "t", []).error


# ---------------------------------------------------------- OpenAI-compatible
class FakeCompletions:
    def __init__(self, reject_schema=False, text=None):
        self.reject_schema = reject_schema
        self.text = text
        self.calls = []

    def _resp(self, parsed=None, content=None):
        usage = NS(prompt_tokens=1000, completion_tokens=50, prompt_tokens_details=NS(cached_tokens=0))
        return NS(usage=usage, choices=[NS(message=NS(parsed=parsed, content=content))])

    def parse(self, **kw):
        self.calls.append(("parse", kw))
        if self.reject_schema:
            import openai
            import httpx2
            req = httpx2.Request("POST", "http://x")
            raise openai.BadRequestError("response_format json_schema not supported",
                                         response=httpx2.Response(400, request=req), body=None)
        return self._resp(parsed=Decision(**DEC))

    def create(self, **kw):
        self.calls.append(("create", kw))
        return self._resp(content=self.text)


def test_hetzner_maps_effort_and_parses():
    comp = FakeCompletions()
    brain = ap.CompatBrain("zai-org/GLM-5.3-Flash", "medium", provider="hetzner",
                           client=NS(chat=NS(completions=comp)))
    res = brain.decide(b"j", "o", "", "t", [])
    assert res.decision is not None and brain.currency == "€"
    assert comp.calls[0][1]["reasoning_effort"] == "high"  # GLM accepts low/high/max
    assert comp.calls[0][1]["messages"][1]["content"][0]["type"] == "image_url"


def test_text_only_model_refuses_to_drive():
    brain = ap.CompatBrain("zai-org/GLM-5.3", provider="hetzner", client=NS(chat=NS(completions=FakeCompletions())))
    assert "cannot see images" in brain.decide(b"j", "o", "", "t", []).error


def test_compat_falls_back_to_json_mode():
    import json
    comp = FakeCompletions(reject_schema=True, text="```json\n" + json.dumps(DEC) + "\n```")
    brain = ap.CompatBrain("local-model", provider="custom", client=NS(chat=NS(completions=comp)))
    res = brain.decide(b"j", "o", "", "t", [])
    assert res.decision is not None and [c[0] for c in comp.calls] == ["parse", "create"]
    assert "reasoning_effort" not in comp.calls[1][1]  # unknown servers get no extra params
    brain.decide(b"j", "o", "", "t", [])
    assert comp.calls[-1][0] == "create"  # remembers the server only does JSON mode


# --------------------------------------------------------------------- Gemini
def test_gemini_decide():
    seen = {}

    def generate_content(model, contents, config):
        seen.update(model=model, contents=contents, config=config)
        usage = NS(prompt_token_count=1000, cached_content_token_count=0, candidates_token_count=40,
                   thoughts_token_count=60)
        return NS(parsed=Decision(**DEC), text="", usage_metadata=usage)

    brain = ap.GeminiBrain("gemini-3.5-flash-lite", "low", client=NS(models=NS(generate_content=generate_content)))
    res = brain.decide(b"jpg", "o", "", "t", [])
    assert res.decision is not None and res.out_tokens == 100  # thinking bills as output
    assert seen["config"].response_schema is Decision
    assert str(seen["config"].thinking_config.thinking_level).endswith("LOW")
    assert seen["contents"][0].inline_data.mime_type == "image/jpeg"


# ---------------------------------------------------------------- search/misc
def test_openai_search_collects_citations():
    def create(**kw):
        assert kw["tools"][0]["filters"]["allowed_domains"] == ["ign.com"]
        return NS(usage=NS(input_tokens=100, output_tokens=10, input_tokens_details=NS(cached_tokens=0)), output=[
            NS(type="web_search_call", action=NS(sources=[NS(url="https://www.ign.com/a")])),
            NS(type="message", content=[NS(type="output_text", text="https://www.ign.com/b | B",
                                           annotations=[NS(type="url_citation", url="https://www.ign.com/b",
                                                           title="B")])])])

    hits, cost, searches, text = ap.openai_search(NS(responses=NS(create=create)), "q", ["ign.com"])
    assert hits[0] == ("https://www.ign.com/b", "B") and searches == 1 and "| B" in text


def test_make_brain_validation():
    with pytest.raises(ValueError):
        ap.make_brain("custom", "m", base_url=None)
    with pytest.raises(ValueError):
        ap.make_brain("nope", "m")
    b = ap.make_brain("hetzner", "zai-org/GLM-5.3-Flash", api_key="hz_test_token_123456")
    assert b.client.base_url.host == "inference.hetzner.com"

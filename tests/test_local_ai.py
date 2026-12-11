"""Local Ollama / LM Studio provider (ported from PR #7) - no server needed, HTTP is mocked."""

import json
from unittest.mock import patch

import pytest

import ai_providers as ap
import local_ai
from achievement_planner import AchievementPlan
from local_ai import (DEFAULT_URLS, LocalBrain, LocalProviderError, list_local_models, normalize_base_url,
                      verify_local_vision)

DECISION = {"observation": "A marked test scene.", "reasoning": "Continue.", "action": "wait", "button": "none",
            "hold_seconds": 1.0, "speed": 0.8, "stick_x": 0.0, "stick_y": 0.0, "zoom": 0.0, "target_x": 0.5, "target_y": 0.5,
            "progress_note": "Test.", "target_status": "working", "pickups_seen": ["Letter Scrap #3"],
            "trophies_seen": [], "needs_seen": [], "hazards_seen": []}


def test_base_url_normalisation_and_loopback_only():
    assert normalize_base_url("http://localhost:11434", "ollama") == DEFAULT_URLS["ollama"]
    assert normalize_base_url("http://localhost:11434/v1", "ollama") == DEFAULT_URLS["ollama"]
    assert normalize_base_url("http://localhost:1234", "lmstudio") == DEFAULT_URLS["lmstudio"]
    assert normalize_base_url("http://127.0.0.1:1234/v1/", "lmstudio") == "http://127.0.0.1:1234/v1"
    assert normalize_base_url("", "ollama") == DEFAULT_URLS["ollama"]
    with pytest.raises(ValueError, match="only connect to this computer"):
        normalize_base_url("https://example.com/v1", "lmstudio")
    with pytest.raises(ValueError, match="cannot contain credentials"):
        normalize_base_url("http://user:pass@localhost:11434", "ollama")


def test_ollama_decide_sends_image_and_full_schema():
    response = {"model": "llava", "message": {"content": json.dumps({**DECISION, "hold_seconds": 99, "speed": 4})},
                "done_reason": "stop", "prompt_eval_count": 30, "eval_count": 12}
    brain = LocalBrain("llava", "ollama", rules="RULES")
    with patch("local_ai._request_json", return_value=response) as req:
        res = brain.decide(b"jpeg", "objective", "GUIDE", "telemetry", [])
    d = res.decision
    assert d.hold_seconds == 15.0 and d.speed == 1.0 and d.pickups_seen == ["Letter Scrap #3"]
    assert (res.in_tokens, res.out_tokens, res.call_cost_usd) == (30, 12, 0.0) and brain.usage.calls == 1
    url, payload = req.call_args.args[:2]
    assert url == "http://localhost:11434/api/chat"
    assert {"target_status", "pickups_seen", "trophies_seen"} <= set(payload["format"]["properties"])
    assert payload["messages"][-1]["images"][0] and "GUIDE" in payload["messages"][0]["content"]


def test_lm_studio_uses_openai_format_with_boolean_strict():
    response = {"model": "qwen-vl", "choices": [{"message": {"content": json.dumps(DECISION)},
                                                 "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 7}}
    brain = LocalBrain("qwen-vl", "lmstudio")
    with patch("local_ai._request_json", return_value=response) as req:
        res = brain.decide(b"jpeg", "o", "", "t", [])
    assert res.decision is not None and (res.in_tokens, res.out_tokens) == (5, 7)
    url, payload = req.call_args.args[:2]
    assert url == "http://localhost:1234/v1/chat/completions"
    assert payload["response_format"]["json_schema"]["strict"] is True  # PR #7 sent the string "true"
    assert payload["messages"][-1]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_errors_and_bad_json_are_reported_not_raised():
    brain = LocalBrain("m", "ollama")
    with patch("local_ai._request_json", side_effect=LocalProviderError("model is not loaded")):
        assert "not loaded" in brain.decide(b"j", "o", "", "t", []).error
    with patch("local_ai._request_json", return_value={"message": {"content": "{\"action\": \"fly\"}"}}):
        assert "did not match" in brain.decide(b"j", "o", "", "t", []).error


def test_model_discovery_per_server():
    with patch("local_ai._request_json", return_value={"models": [{"name": "llava"}, {"name": "llava"}]}) as r:
        assert list_local_models("http://localhost:11434", "ollama") == ["llava"]
    assert r.call_args.args[0] == "http://localhost:11434/api/tags"
    with patch("local_ai._request_json", return_value={"data": [{"id": "qwen-vl"}]}) as r:
        assert list_local_models(DEFAULT_URLS["lmstudio"], "lmstudio") == ["qwen-vl"]
    assert r.call_args.args[0] == "http://localhost:1234/v1/models"


def test_vision_check_passes_only_when_the_image_is_read():
    good = {"message": {"content": json.dumps({"center_shape": "circle", "center_color": "green",
                                               "background_color": "white"})}}
    with (patch("local_ai.list_local_models", return_value=["vision"]),
          patch("local_ai._vision_test_image", return_value=(b"png", "circle", "green", "white")),
          patch("local_ai._chat_request", return_value=good) as chat):
        ok, msg, models, selected = verify_local_vision("http://localhost:11434", "", "ollama")
    assert ok and models == ["vision"] and selected == "vision"
    assert chat.call_args.args[2][-1]["images"][0]
    with (patch("local_ai.list_local_models", return_value=["text-only"]),
          patch("local_ai._vision_test_image", return_value=(b"png", "square", "red", "black")),
          patch("local_ai._chat_request", return_value=good)):
        ok, msg, _, _ = verify_local_vision("http://localhost:11434", "text-only", "ollama")
    assert not ok and "did not read" in msg
    with patch("local_ai.list_local_models", return_value=["a"]):
        ok, msg, _, _ = verify_local_vision("http://localhost:11434", "missing", "ollama")
    assert not ok and "not listed" in msg


def test_random_test_image_is_a_valid_png():
    png, shape, color, bg = local_ai._vision_test_image()
    assert png.startswith(b"\x89PNG") and shape in ("square", "circle")
    import cv2
    import numpy as np
    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape == (96, 96, 3)


def test_local_providers_through_the_shared_factory():
    for key in ("ollama", "lmstudio"):
        info = ap.PROVIDERS[key]
        assert info.local and info.base_url == DEFAULT_URLS[key]
        brain = ap.make_brain(key, "vision-model", rules="R")
        assert isinstance(brain, LocalBrain) and brain.base_url == DEFAULT_URLS[key]
    custom = ap.make_brain("ollama", "m", base_url="http://127.0.0.1:12345")
    assert custom.base_url == "http://127.0.0.1:12345"
    plan = {"achievement": "A", "summary": "s", "autopilot_suitable": True, "caveats": "", "steps": []}
    with patch("local_ai._request_json", return_value={"message": {"content": json.dumps(plan)}}):
        res = ap.make_brain("ollama", "m").structured("sys", "text", AchievementPlan)
    assert res.error is None and res.obj.achievement == "A" and res.cost == 0.0
    with patch("local_ai.list_local_models", return_value=["m1", "m2"]):
        assert ap.verify_key("lmstudio", None)[0] and ap.list_models("lmstudio", None) == ["m1", "m2"]

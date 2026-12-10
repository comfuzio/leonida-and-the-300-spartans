import json
import unittest
from unittest.mock import patch

from local_brain import (
    DEFAULT_LM_STUDIO_BASE_URL,
    LocalProviderError,
    compatible_base_url,
    default_compatible_base_url,
    list_local_models,
    normalize_base_url,
    verify_local_vision,
)


class LocalVisionCheckTests(unittest.TestCase):
    def test_base_urls_normalize_and_reject_non_loopback_hosts(self):
        self.assertEqual(default_compatible_base_url("ollama"), "http://localhost:11434/v1")
        self.assertEqual(default_compatible_base_url("lmstudio"), DEFAULT_LM_STUDIO_BASE_URL)
        self.assertEqual(compatible_base_url("http://localhost:11434", "ollama"),
                         "http://localhost:11434/v1")
        self.assertEqual(compatible_base_url("http://localhost:1234", "lmstudio"),
                         DEFAULT_LM_STUDIO_BASE_URL)
        self.assertEqual(normalize_base_url("http://localhost:11434/v1", "ollama"),
                         "http://localhost:11434")
        self.assertEqual(normalize_base_url("http://127.0.0.1:1234/v1/", "lmstudio"),
                         "http://127.0.0.1:1234/v1")
        with self.assertRaisesRegex(ValueError, "only connects to this computer"):
            normalize_base_url("https://example.com/v1")
        with self.assertRaisesRegex(ValueError, "cannot contain credentials"):
            normalize_base_url("http://user:pass@localhost:11434/v1")

    def test_model_discovery_uses_each_server_api(self):
        with patch("local_brain._request_json", return_value={"models": [{"name": "llama4-vision"}]}) as request:
            self.assertEqual(list_local_models("http://localhost:11434", "ollama"), ["llama4-vision"])
        self.assertEqual(request.call_args.args[0], "http://localhost:11434/api/tags")
        with patch("local_brain._request_json", return_value={"data": [{"id": "qwen-vl-local"}]}) as request:
            self.assertEqual(list_local_models(DEFAULT_LM_STUDIO_BASE_URL, "lmstudio"), ["qwen-vl-local"])
        self.assertEqual(request.call_args.args[0], f"{DEFAULT_LM_STUDIO_BASE_URL}/models")

    def test_ollama_check_verifies_the_openai_compatible_image_and_schema_path(self):
        expected = {"center_shape": "circle", "center_color": "green", "background_color": "white"}
        response = {"choices": [{"message": {"content": json.dumps(expected)}, "finish_reason": "stop"}]}
        with (patch("local_brain.list_local_models", return_value=["vision-model"]),
              patch("local_brain._vision_test_image", return_value=(b"png-bytes", "circle", "green", "white")),
              patch("local_brain._request_json", return_value=response) as request):
            ok, message, models, selected = verify_local_vision("http://localhost:11434/v1", "", "ollama")
        self.assertTrue(ok, message)
        self.assertEqual((models, selected), (["vision-model"], "vision-model"))
        url, payload = request.call_args.args
        self.assertEqual(url, "http://localhost:11434/v1/chat/completions")
        self.assertEqual(payload["response_format"]["type"], "json_schema")
        self.assertEqual(payload["response_format"]["json_schema"]["schema"]["properties"]["center_shape"]["enum"],
                         ["square", "circle"])
        image = payload["messages"][0]["content"][1]["image_url"]["url"]
        self.assertTrue(image.startswith("data:image/png;base64,"))

    def test_lm_studio_check_uses_openai_image_and_json_schema_formats(self):
        expected = {"center_shape": "square", "center_color": "red", "background_color": "black"}
        response = {"choices": [{"message": {"content": json.dumps(expected)}, "finish_reason": "stop"}]}
        with (patch("local_brain.list_local_models", return_value=["vision-model"]),
              patch("local_brain._vision_test_image", return_value=(b"png", "square", "red", "black")),
              patch("local_brain._request_json", return_value=response) as request):
            ok, message, models, selected = verify_local_vision(
                DEFAULT_LM_STUDIO_BASE_URL, "vision-model", "lmstudio")
        self.assertTrue(ok, message)
        self.assertEqual((models, selected), (["vision-model"], "vision-model"))
        url, payload = request.call_args.args
        self.assertEqual(url, f"{DEFAULT_LM_STUDIO_BASE_URL}/chat/completions")
        self.assertEqual(payload["response_format"]["type"], "json_schema")
        image = payload["messages"][0]["content"][1]["image_url"]["url"]
        self.assertTrue(image.startswith("data:image/png;base64,"))

    def test_check_reports_wrong_image_read_and_unlisted_model(self):
        response = {"choices": [{"message": {"content": json.dumps({
            "center_shape": "square", "center_color": "red", "background_color": "black"
        })}, "finish_reason": "stop"}]}
        with (patch("local_brain.list_local_models", return_value=["vision-model"]),
              patch("local_brain._vision_test_image", return_value=(b"png", "circle", "green", "white")),
              patch("local_brain._chat_request", return_value=response)):
            ok, message, models, selected = verify_local_vision(
                "http://localhost:11434", "vision-model", "ollama")
        self.assertFalse(ok)
        self.assertIn("did not identify", message)
        self.assertEqual((models, selected), (["vision-model"], "vision-model"))

        with patch("local_brain.list_local_models", return_value=["vision-model"]):
            ok, message, models, selected = verify_local_vision(
                "http://localhost:11434", "missing-model", "ollama")
        self.assertFalse(ok)
        self.assertIn("not listed", message)
        self.assertEqual((models, selected), (["vision-model"], "missing-model"))

    def test_check_returns_local_server_errors_to_the_ui(self):
        with patch("local_brain.list_local_models", side_effect=LocalProviderError("server is offline")):
            ok, message, models, selected = verify_local_vision("http://localhost:11434", "", "ollama")
        self.assertFalse(ok)
        self.assertIn("server is offline", message)
        self.assertEqual((models, selected), ([], ""))


if __name__ == "__main__":
    unittest.main()

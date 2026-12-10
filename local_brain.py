"""Local Ollama and LM Studio model discovery and vision checks."""

from __future__ import annotations

import base64
import json
import random
import struct
import zlib
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_LM_STUDIO_BASE_URL = "http://localhost:1234/v1"
MAX_RESPONSE_BYTES = 4_000_000

_VISION_TEST_SCHEMA = {
    "type": "object",
    "properties": {
        "center_shape": {"type": "string", "enum": ["square", "circle"]},
        "center_color": {"type": "string", "enum": ["red", "green"]},
        "background_color": {"type": "string", "enum": ["black", "white"]},
    },
    "required": ["center_shape", "center_color", "background_color"],
    "additionalProperties": False,
}


class LocalProviderError(RuntimeError):
    """An endpoint, model, or response error suitable for showing in the UI."""


def default_compatible_base_url(backend: str) -> str:
    if backend == "ollama":
        return DEFAULT_OLLAMA_BASE_URL + "/v1"
    if backend == "lmstudio":
        return DEFAULT_LM_STUDIO_BASE_URL
    raise ValueError("Choose Ollama or LM Studio as the local server type")


def normalize_base_url(base_url: str, backend: str = "ollama") -> str:
    """Normalize a local API root and reject non-loopback hosts."""
    if backend not in {"ollama", "lmstudio"}:
        raise ValueError("Choose Ollama or LM Studio as the local server type")
    parts = urlsplit(base_url.strip().rstrip("/"))
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        raise ValueError("Enter an HTTP server URL, such as http://localhost:11434/v1")
    if parts.username or parts.password or parts.query or parts.fragment:
        raise ValueError("The local server URL cannot contain credentials, a query, or a fragment")
    if parts.hostname is None or parts.hostname.lower() not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("The local provider check only connects to this computer (localhost or a loopback IP)")
    path = parts.path.rstrip("/")
    if backend == "ollama":
        if path in {"", "/", "/v1"}:
            path = ""
        elif path.endswith("/api"):
            path = path[:-4]
    elif not path or path == "/":
        path = "/v1"
    elif not path.endswith("/v1"):
        path += "/v1"
    return urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def compatible_base_url(base_url: str, backend: str = "ollama") -> str:
    """Normalize a loopback URL to the OpenAI-compatible base URL used by the app planner."""
    root = normalize_base_url(base_url, backend)
    return f"{root}/v1" if backend == "ollama" else root


def _request_json(url: str, payload: dict | None = None, timeout: float = 10.0) -> dict:
    body = None if payload is None else json.dumps(payload, separators=(",", ":")).encode("utf-8")
    headers = {"Accept": "application/json", "User-Agent": "Leonida/0.1"}
    if body is not None:
        headers["Content-Type"] = "application/json"
    request = Request(url, data=body, headers=headers, method="GET" if body is None else "POST")
    try:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read(MAX_RESPONSE_BYTES + 1)
    except HTTPError as exc:
        detail = exc.read(2000).decode("utf-8", errors="replace").strip()
        if detail:
            try:
                parsed = json.loads(detail)
                detail = str(parsed.get("error", parsed) if isinstance(parsed, dict) else parsed)[:500]
            except (TypeError, ValueError):
                detail = detail[:500]
        raise LocalProviderError(f"Local server returned HTTP {exc.code}: {detail or exc.reason}") from None
    except (TimeoutError, URLError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        raise LocalProviderError(f"Could not reach the local model server: {reason}") from None
    if len(raw) > MAX_RESPONSE_BYTES:
        raise LocalProviderError("Local server response exceeded the 4 MB safety limit")
    try:
        result = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise LocalProviderError("Local server returned invalid JSON") from None
    if not isinstance(result, dict):
        raise LocalProviderError("Local server response must be a JSON object")
    return result


def list_local_models(base_url: str, backend: str = "ollama", timeout: float = 10.0) -> list[str]:
    """Read models from Ollama's tags API or LM Studio's /v1/models endpoint."""
    root = normalize_base_url(base_url, backend)
    if backend == "ollama":
        data = _request_json(f"{root}/api/tags", timeout=timeout)
        rows, key = data.get("models"), "name"
    else:
        data = _request_json(f"{root}/models", timeout=timeout)
        rows, key = data.get("data"), "id"
    if not isinstance(rows, list):
        raise LocalProviderError("The local server did not return a model list")
    ids = [row.get(key) for row in rows if isinstance(row, dict) and isinstance(row.get(key), str)]
    return list(dict.fromkeys(model for model in ids if model.strip()))


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def _vision_test_image() -> tuple[bytes, str, str, str]:
    """Make a small randomized PNG so the vision check cannot pass from a fixed guess."""
    width = height = 96
    shape, center_color, background_color = random.SystemRandom().choice([
        (shape, color, background)
        for shape in ("square", "circle")
        for color in ("red", "green")
        for background in ("black", "white")
    ])
    colors = {"black": (10, 10, 10), "white": (245, 245, 245),
              "red": (230, 25, 25), "green": (25, 210, 45)}
    foreground, background = colors[center_color], colors[background_color]
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        for x in range(width):
            inside = ((25 <= x < 71 and 25 <= y < 71) if shape == "square"
                      else (x - 48) ** 2 + (y - 48) ** 2 <= 23 ** 2)
            raw.extend(foreground if inside else background)
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", header)
           + _png_chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + _png_chunk(b"IEND", b""))
    return png, shape, center_color, background_color


def _message_content(response: dict) -> str:
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise LocalProviderError("Local server returned no chat completion choices")
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, dict):
        raise LocalProviderError("Local server response has no assistant message")
    if message.get("refusal"):
        raise LocalProviderError(f"Local model declined: {str(message['refusal'])[:300]}")
    if choice.get("finish_reason") == "length":
        raise LocalProviderError("Local model hit its output-token limit")
    content = message.get("content")
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    if not isinstance(content, str) or not content.strip():
        raise LocalProviderError("Local model returned an empty response")
    return content


def _chat_request(root: str, model: str, messages: list[dict], schema: dict, timeout: float,
                  backend: str) -> dict:
    payload = {"model": model, "messages": messages,
               "response_format": {"type": "json_schema", "json_schema": {
                   "name": "leonida_vision_check", "strict": "true", "schema": schema}},
               "temperature": 0, "max_tokens": 1200, "stream": False}
    compat_root = f"{root}/v1" if backend == "ollama" else root
    endpoint = f"{compat_root}/chat/completions"
    return _request_json(endpoint, payload, timeout=timeout)


def verify_local_vision(base_url: str, model: str = "", backend: str = "ollama", timeout: float = 90.0
                        ) -> tuple[bool, str, list[str], str]:
    """Discover models and check one with a randomized image plus JSON Schema response."""
    models: list[str] = []
    selected = model.strip()
    try:
        root = normalize_base_url(base_url, backend)
        models = list_local_models(base_url, backend, timeout=min(timeout, 15.0))
        if not models:
            return False, "No models are available. Load a vision model in Ollama or LM Studio first.", models, ""
        selected = selected or models[0]
        if selected not in models:
            return False, f"Model {selected!r} is not listed by the local server.", models, selected
        image, expected_shape, expected_center, expected_background = _vision_test_image()
        test_text = ("Inspect the attached test image. Return its center shape, center color, and background "
                     "color using the requested JSON schema.")
        encoded = base64.b64encode(image).decode("ascii")
        messages = [{"role": "user", "content": [
            {"type": "text", "text": test_text},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}},
        ]}]
        response = _chat_request(root, selected, messages, _VISION_TEST_SCHEMA, timeout, backend)
        try:
            result = json.loads(_message_content(response))
        except json.JSONDecodeError:
            return False, "The model did not return valid structured JSON.", models, selected
        if not isinstance(result, dict):
            return False, "The model's structured response was not a JSON object.", models, selected
        expected = {"center_shape": expected_shape, "center_color": expected_center,
                    "background_color": expected_background}
        if any(result.get(key) != value for key, value in expected.items()):
            return False, "The model returned JSON but did not identify the randomized image correctly.", models, selected
        return True, f"Vision and structured JSON test passed for {selected}.", models, selected
    except (LocalProviderError, ValueError) as exc:
        return False, str(exc), models, selected

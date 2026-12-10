"""Local vision models: Ollama (native API) and LM Studio (OpenAI-compatible API), on this computer only.

Ported from comfuzio/leonida-and-the-300-spartans#7 onto the provider interface in ``ai_providers``:
the same ``decide`` / ``structured`` calls as the cloud providers, so the agent, the achievement
planner and the footage lab work with local models too. No API key, no fees, nothing leaves the PC.

* Ollama: ``/api/chat`` with ``format`` = JSON Schema (Ollama's structured outputs) and ``images``.
* LM Studio: ``/v1/chat/completions`` with ``response_format`` json_schema and an image_url part.
* Only loopback addresses are accepted, so "local" really means this computer.
* ``verify_local_vision`` sends a small randomized image (shape, colour, background) and checks that
  the model reads it correctly and answers in the requested JSON - a model that cannot see, or that
  ignores the schema, fails instead of silently driving blind.
"""

from __future__ import annotations

import base64
import json
import logging
import random
import struct
import threading
import time
import zlib
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen

from pydantic import BaseModel, ValidationError

from claude_brain import BrainResult, Decision, Usage, build_user_text, clamp_decision, system_rules

log = logging.getLogger(__name__)

DEFAULT_URLS = {"ollama": "http://localhost:11434", "lmstudio": "http://localhost:1234/v1"}
LOCAL_TIMEOUT_S = 120.0
MAX_RESPONSE_BYTES = 4_000_000
MAX_OUTPUT_TOKENS = 2000
_LOOPBACK = {"localhost", "127.0.0.1", "::1"}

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
    """An endpoint, model or response error suitable for showing in the UI."""


def normalize_base_url(base_url: str, backend: str = "ollama") -> str:
    """Ollama API root (``http://localhost:11434``) or LM Studio ``/v1`` root, loopback only."""
    if backend not in DEFAULT_URLS:
        raise ValueError("Choose Ollama or LM Studio as the local server type")
    raw = (base_url or DEFAULT_URLS[backend]).strip().rstrip("/")
    parts = urlsplit(raw)
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        raise ValueError(f"Enter an HTTP server URL, such as {DEFAULT_URLS[backend]}")
    if parts.username or parts.password or parts.query or parts.fragment:
        raise ValueError("The local server URL cannot contain credentials, a query or a fragment")
    if (parts.hostname or "").lower() not in _LOOPBACK:
        raise ValueError("Local models only connect to this computer (localhost or a loopback IP). "
                         "For another machine use 'Other OpenAI-compatible API'.")
    path = parts.path.rstrip("/")
    if backend == "ollama":
        path = "" if path in {"", "/v1"} else path.removesuffix("/api")
    elif not path.endswith("/v1"):
        path += "/v1"
    return urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def _request_json(url: str, payload: dict | None = None, timeout: float = 10.0) -> dict:
    from version import __version__
    body = None if payload is None else json.dumps(payload, separators=(",", ":")).encode("utf-8")
    headers = {"Accept": "application/json", "User-Agent": f"Leonida/{__version__}"}
    if body is not None:
        headers["Content-Type"] = "application/json"
    request = Request(url, data=body, headers=headers, method="GET" if body is None else "POST")
    try:
        with urlopen(request, timeout=timeout) as response:  # noqa: S310 - loopback http(s) only
            raw = response.read(MAX_RESPONSE_BYTES + 1)
    except HTTPError as exc:
        detail = exc.read(2000).decode("utf-8", errors="replace").strip()
        try:
            detail = str(json.loads(detail).get("error", detail))[:500]
        except (TypeError, ValueError, AttributeError):
            detail = detail[:500]
        raise LocalProviderError(f"Local server returned HTTP {exc.code}: {detail or exc.reason}") from None
    except (TimeoutError, URLError, OSError) as exc:
        raise LocalProviderError(f"Could not reach the local model server: {getattr(exc, 'reason', exc)}") from None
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
    """Models from Ollama's ``/api/tags`` or LM Studio's ``/v1/models``."""
    root = normalize_base_url(base_url, backend)
    data = _request_json(f"{root}/api/tags" if backend == "ollama" else f"{root}/models", timeout=timeout)
    rows, key = (data.get("models"), "name") if backend == "ollama" else (data.get("data"), "id")
    if not isinstance(rows, list):
        raise LocalProviderError("The local server did not return a model list")
    ids = [r.get(key) for r in rows if isinstance(r, dict) and isinstance(r.get(key), str)]
    return list(dict.fromkeys(x for x in ids if x.strip()))


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def _vision_test_image() -> tuple[bytes, str, str, str]:
    """A small randomized PNG, so the check cannot pass from a fixed guess."""
    size = 96
    shape, center, background = random.SystemRandom().choice(
        [(s, c, b) for s in ("square", "circle") for c in ("red", "green") for b in ("black", "white")])
    colors = {"black": (10, 10, 10), "white": (245, 245, 245), "red": (230, 25, 25), "green": (25, 210, 45)}
    raw = bytearray()
    for y in range(size):
        raw.append(0)  # PNG filter: none
        for x in range(size):
            inside = (25 <= x < 71 and 25 <= y < 71) if shape == "square" else (x - 48) ** 2 + (y - 48) ** 2 <= 23 ** 2
            raw.extend(colors[center] if inside else colors[background])
    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    png = (b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", header) + _png_chunk(b"IDAT", zlib.compress(bytes(raw), 6))
           + _png_chunk(b"IEND", b""))
    return png, shape, center, background


def _messages(backend: str, system: str, text: str, image_b64: str | None, mime: str = "image/jpeg") -> list[dict]:
    msgs: list[dict] = [{"role": "system", "content": system}] if system else []
    if backend == "ollama":
        user: dict = {"role": "user", "content": text}
        if image_b64:
            user["images"] = [image_b64]
    else:
        content: list[dict] | str = text
        if image_b64:
            content = [{"type": "text", "text": text},
                       {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{image_b64}"}}]
        user = {"role": "user", "content": content}
    return msgs + [user]


def _chat_request(root: str, model: str, messages: list[dict], schema: dict, timeout: float, backend: str) -> dict:
    if backend == "ollama":
        payload = {"model": model, "messages": messages, "format": schema, "stream": False,
                   "options": {"temperature": 0, "num_predict": MAX_OUTPUT_TOKENS}}
        return _request_json(f"{root}/api/chat", payload, timeout=timeout)
    payload = {"model": model, "messages": messages, "temperature": 0, "max_tokens": MAX_OUTPUT_TOKENS,
               "stream": False,
               "response_format": {"type": "json_schema",
                                   "json_schema": {"name": "leonida_response", "strict": True, "schema": schema}}}
    return _request_json(f"{root}/chat/completions", payload, timeout=timeout)


def _message_content(response: dict, backend: str) -> tuple[str, str]:
    """(assistant text, model name) or LocalProviderError."""
    if backend == "ollama":
        message = response.get("message")
        if not isinstance(message, dict):
            raise LocalProviderError("Ollama returned no assistant message")
        if response.get("done_reason") == "length":
            raise LocalProviderError("Ollama hit its output-token limit")
        content = message.get("content")
        model = str(response.get("model") or "")
    else:
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise LocalProviderError("Local server returned no chat completion choices")
        message = choices[0].get("message") or {}
        if message.get("refusal"):
            raise LocalProviderError(f"Local model declined: {str(message['refusal'])[:300]}")
        if choices[0].get("finish_reason") == "length":
            raise LocalProviderError("Local model hit its output-token limit")
        content = message.get("content")
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        model = str(response.get("model") or "")
    if not isinstance(content, str) or not content.strip():
        raise LocalProviderError("Local model returned an empty response")
    return content, model


def _tokens(response: dict, backend: str) -> tuple[int, int]:
    def num(v) -> int:
        try:
            return max(0, int(v or 0))
        except (TypeError, ValueError):
            return 0
    if backend == "ollama":
        return num(response.get("prompt_eval_count")), num(response.get("eval_count"))
    usage = response.get("usage") if isinstance(response.get("usage"), dict) else {}
    return (num(usage.get("prompt_tokens", usage.get("input_tokens"))),
            num(usage.get("completion_tokens", usage.get("output_tokens"))))


class LocalBrain:
    """Planner on a local Ollama or LM Studio server (same interface as the cloud brains)."""

    currency = "$"

    def __init__(self, model: str, backend: str = "ollama", base_url: str | None = None, rules: str | None = None,
                 effort: str = "low", timeout: float = LOCAL_TIMEOUT_S) -> None:
        self.backend = backend
        self.provider = backend
        self.base_url = normalize_base_url(base_url or DEFAULT_URLS[backend], backend)
        self.model = (model or "").strip()
        if not self.model:
            raise ValueError("Choose a local vision model first (press Refresh to list them)")
        self.rules = rules or system_rules("A=Cross, B=Circle, X=Square, Y=Triangle, BACK=Touchpad, START=Options.",
                                           "BACK", "DPAD_DOWN:1.2, START, B:1.2")
        self.effort = effort  # local servers have no effort setting; kept for logs
        self.timeout = timeout
        self.usage = Usage()
        self._lock = threading.Lock()

    def _call(self, system: str, text: str, image_b64: str | None, schema: type[BaseModel]):
        response = _chat_request(self.base_url, self.model, _messages(self.backend, system, text, image_b64),
                                 schema.model_json_schema(), self.timeout, self.backend)
        content, served = _message_content(response, self.backend)
        inp, out = _tokens(response, self.backend)
        with self._lock:
            self.usage.calls += 1
            self.usage.input_tokens += inp
            self.usage.output_tokens += out
        return content, served or self.model, inp, out

    def decide(self, jpeg: bytes, objective: str, guide_excerpt: str, telemetry: str,
               history: list[str]) -> BrainResult:
        t0 = time.monotonic()
        system = self.rules + ("\n\nWALKTHROUGH GUIDE (reference):\n" + guide_excerpt if guide_excerpt else "")
        try:
            content, served, inp, out = self._call(system, build_user_text(objective, telemetry, history),
                                                   base64.b64encode(jpeg).decode("ascii"), Decision)
        except LocalProviderError as exc:
            log.warning("Local planner request failed: %s", exc)
            return BrainResult(None, time.monotonic() - t0, 0.0, 0, 0, self.model, str(exc))
        try:
            decision = Decision.model_validate_json(content)
        except ValidationError as exc:
            return BrainResult(None, time.monotonic() - t0, 0.0, inp, out, served,
                               f"Response did not match the decision schema: {str(exc).splitlines()[0]}")
        return BrainResult(clamp_decision(decision), time.monotonic() - t0, 0.0, inp, out, served)

    def structured(self, system: str, text: str, schema: type[BaseModel], effort: str = "medium"):
        from ai_providers import StructuredResult
        try:
            content, served, _, _ = self._call(system, text, None, schema)
            return StructuredResult(schema.model_validate_json(content), 0.0, served)
        except LocalProviderError as exc:
            return StructuredResult(None, error=str(exc))
        except ValidationError as exc:
            return StructuredResult(None, error=f"Answer did not match the schema: {str(exc).splitlines()[0]}")


def verify_local_vision(base_url: str, model: str = "", backend: str = "ollama",
                        timeout: float = 90.0) -> tuple[bool, str, list[str], str]:
    """Discover models and check one with a randomized image plus a JSON Schema answer.
    Returns (ok, message, models found, model checked)."""
    models: list[str] = []
    selected = (model or "").strip()
    try:
        root = normalize_base_url(base_url, backend)
        models = list_local_models(base_url, backend, timeout=min(timeout, 15.0))
        if not models:
            return False, "No models are available. Load a vision model in Ollama or LM Studio first.", models, ""
        selected = selected or models[0]
        if selected not in models:
            return False, f"Model {selected!r} is not listed by the local server.", models, selected
        image, shape, center, background = _vision_test_image()
        text = ("Inspect the attached test image. Return its center shape, center color and background color "
                "using the requested JSON schema.")
        response = _chat_request(root, selected, _messages(backend, "", text, base64.b64encode(image).decode("ascii"),
                                                           "image/png"),
                                 _VISION_TEST_SCHEMA, timeout, backend)
        content, _ = _message_content(response, backend)
        try:
            result = json.loads(content)
        except json.JSONDecodeError:
            return False, "The model did not return valid structured JSON.", models, selected
        expected = {"center_shape": shape, "center_color": center, "background_color": background}
        if not isinstance(result, dict) or any(result.get(k) != v for k, v in expected.items()):
            return False, "The model answered but did not read the randomized test image correctly.", models, selected
        return True, f"Vision and structured JSON check passed for {selected}.", models, selected
    except (LocalProviderError, ValueError) as exc:
        return False, str(exc), models, selected

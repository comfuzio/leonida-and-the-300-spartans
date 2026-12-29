"""AI providers: Claude (default), OpenAI, Google Gemini, Hetzner Inference and any OpenAI-compatible API.

Every provider exposes the same two calls the app needs:

* ``decide(jpeg, objective, guide_excerpt, telemetry, history) -> BrainResult``: the per-frame
  planner (image + text in, validated ``Decision`` out).
* ``structured(system, text, schema, effort) -> StructuredResult``: a text-only call returning a
  validated Pydantic object (used by the achievement planner).

Model catalogues and prices come from each provider's official pricing page (checked 2026-12-10).
Prices are per 1M tokens: (input, output, cached input). The dropdown labels show the price so
users can pick cheap or strong models; ``list_models`` asks the provider for its live list.
"""

from __future__ import annotations

import base64
import datetime as dt
import json
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from pydantic import BaseModel, ValidationError

from claude_brain import (BrainResult, ClaudeBrain, Decision, Usage, build_user_text, clamp_decision,
                          system_rules)

log = logging.getLogger(__name__)


# ------------------------------------------------------------------ catalogue
@dataclass(frozen=True)
class ModelInfo:
    id: str
    tier: str  # shown in the dropdown: "cheapest", "balanced", "smartest", ...
    price: tuple[float, float, float]  # input, output, cached input per 1M tokens
    vision: bool = True  # False: text only, usable for planning but not for driving
    note: str = ""
    price_from: tuple[str, tuple[float, float, float]] | None = None  # (ISO date, new price)

    def price_on(self, day: dt.date | None = None) -> tuple[float, float, float]:
        if self.price_from and (day or dt.date.today()).isoformat() >= self.price_from[0]:
            return self.price_from[1]
        return self.price


@dataclass(frozen=True)
class ProviderInfo:
    key: str
    name: str
    models: tuple[ModelInfo, ...]
    default_model: str
    env_vars: tuple[str, ...]
    keys_url: str
    key_prefix: str = ""  # sanity check when pasting a key ("" = accept anything sensible)
    currency: str = "$"
    base_url: str | None = None
    can_search: bool = False  # has a web search tool Leonida can use to find guides
    custom_url: bool = False  # user supplies the base URL (OpenAI-compatible servers)
    local: bool = False  # runs on this computer (Ollama / LM Studio): no key, no fees, loopback only

    def model(self, model_id: str) -> ModelInfo | None:
        return next((m for m in self.models if m.id == model_id), None)


PROVIDERS: dict[str, ProviderInfo] = {p.key: p for p in (
    ProviderInfo(
        "claude", "Claude (Anthropic)", (
            ModelInfo("claude-sonnet-5-6", "balanced · recommended", (2.00, 10.00, 0.10)),
            ModelInfo("claude-haiku-5-5", "cheapest · fast", (0.10, 0.50, 0.01)),
            ModelInfo("claude-opus-5-6", "smarter · ~2x Sonnet", (4.00, 20.00, 0.20)),
            ModelInfo("claude-fable-5-2", "most capable · priciest", (8.00, 40.00, 0.20)),
            ModelInfo("claude-sonnet-5-5", "previous Sonnet", (2.00, 10.00, 0.10)),
            ModelInfo("claude-opus-5-5", "previous Opus", (4.00, 20.00, 0.20)),
        ), "claude-sonnet-5-6", ("ANTHROPIC_API_KEY",), "https://platform.claude.com/settings/keys",
        key_prefix="sk-ant-", can_search=True),
    ProviderInfo(
        "openai", "OpenAI (ChatGPT models)", (
            ModelInfo("gpt-6.2-sol", "balanced · recommended", (2.00, 10.00, 0.10)),
            ModelInfo("gpt-6-luna", "cheapest · fast", (0.10, 0.50, 0.01)),
            ModelInfo("gpt-6.1-terra", "cheap · good", (1.00, 5.00, 0.05)),
            ModelInfo("gpt-6.3-astra", "flagship · priciest", (8.00, 40.00, 0.40)),
            ModelInfo("gpt-6.2-astra", "previous flagship", (8.00, 40.00, 0.40)),
            ModelInfo("gpt-6.1-sol", "previous Sol", (2.00, 10.00, 0.10)),
            ModelInfo("gpt-6-sol", "previous Sol", (2.00, 10.00, 0.20)),
            ModelInfo("gpt-6-astra", "older flagship", (10.00, 50.00, 1.00)),
            ModelInfo("gpt-5.6-luna", "older · cheap", (0.20, 1.20, 0.02)),
            ModelInfo("gpt-5.6-terra", "older", (2.00, 12.00, 0.20)),
            ModelInfo("gpt-5.6-sol", "older", (5.00, 30.00, 0.50)),
            ModelInfo("gpt-5.5", "older", (5.00, 30.00, 0.50)),
            ModelInfo("gpt-5.4", "older", (2.50, 15.00, 0.25)),
            ModelInfo("gpt-5.4-mini", "older · cheap", (0.75, 4.50, 0.075)),
            ModelInfo("gpt-5.2", "older", (1.75, 14.00, 0.175)),
        ), "gpt-6.2-sol", ("OPENAI_API_KEY",), "https://platform.openai.com/api-keys",
        key_prefix="sk-", can_search=True),
    ProviderInfo(
        "gemini", "Google Gemini", (
            ModelInfo("gemini-3.5-flash-lite", "cheap · recommended", (0.30, 2.50, 0.03)),
            ModelInfo("gemini-2.5-flash-lite", "cheapest · older projects only", (0.10, 0.40, 0.01)),
            ModelInfo("gemini-3.1-flash-lite", "cheap", (0.25, 1.50, 0.025), note="may shut down from 2027-05-07"),
            ModelInfo("gemini-3.8-flash", "fast · balanced", (0.75, 3.75, 0.075),
                      note="price doubles on 2027-01-01", price_from=("2027-01-01", (1.50, 7.50, 0.15))),
            ModelInfo("gemini-3.6-flash", "fast", (0.75, 3.75, 0.075),
                      note="price doubles on 2027-01-01", price_from=("2027-01-01", (1.50, 7.50, 0.15))),
            ModelInfo("gemini-helium", "newest · fast", (1.50, 7.50, 0.075)),
            ModelInfo("gemini-4-hydrogen", "Gemini 4 · fast", (1.50, 7.50, 0.075)),
            ModelInfo("gemini-4-neon", "Gemini 4", (3.00, 15.00, 0.15)),
            ModelInfo("gemini-4-carbon", "Gemini 4 flagship · priciest", (4.00, 20.00, 0.20)),
            ModelInfo("gemini-3-flash-preview", "preview", (0.50, 3.00, 0.05)),
            ModelInfo("gemini-3.1-pro-preview", "preview · strong", (2.00, 12.00, 0.20)),
        ), "gemini-3.5-flash-lite", ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        "https://aistudio.google.com/apikey", key_prefix="AIza"),
    ProviderInfo(
        "hetzner", "Hetzner Inference (EU)", (
            ModelInfo("zai-org/GLM-5.3-Flash", "cheap · only Hetzner model with vision", (0.10, 0.40, 0.025)),
            ModelInfo("zai-org/GLM-5.3", "text only · planning", (0.63, 2.52, 0.158), vision=False),
            ModelInfo("Aleph-Alpha/Kolibri-1", "text only · cheapest", (0.07, 0.28, 0.018), vision=False),
        ), "zai-org/GLM-5.3-Flash", ("HETZNER_INFERENCE_TOKEN",), "https://console.hetzner.com/",
        currency="€", base_url="https://inference.hetzner.com/v1"),
    ProviderInfo(
        "ollama", "Local model: Ollama", (), "", (), "https://ollama.com/search?c=vision",
        base_url="http://localhost:11434", custom_url=True, local=True),
    ProviderInfo(
        "lmstudio", "Local model: LM Studio", (), "", (), "https://lmstudio.ai/models",
        base_url="http://localhost:1234/v1", custom_url=True, local=True),
    ProviderInfo(
        "custom", "Other OpenAI-compatible API", (), "", ("LEONIDA_CUSTOM_API_KEY",), "",
        custom_url=True),
)}
DEFAULT_PROVIDER = "claude"
EFFORTS = ("low", "medium", "high")
_HETZNER_EFFORT = {"zai-org/GLM-5.3-Flash": {"medium": "high"}, "zai-org/GLM-5.3": {"medium": "high"}}


def model_label(m: ModelInfo, currency: str = "$") -> str:
    p_in, p_out, _ = m.price_on()
    note = f" · {m.note}" if m.note else ""
    return f"{m.id}   ·   {m.tier}   ·   {currency}{p_in:g} in / {currency}{p_out:g} out{note}"


def price_known(provider: str, model: str) -> bool:
    info = PROVIDERS.get(provider)
    return info is not None and info.model(model) is not None


def estimate(provider: str, model: str, input_tokens: int, output_tokens: int, cached: int = 0,
             cache_write: int = 0) -> float:
    """Cost estimate in the provider's currency. ``input_tokens`` excludes ``cached``."""
    info = PROVIDERS.get(provider)
    m = info.model(model) if info else None
    if m is None:
        return 0.0
    p_in, p_out, p_cache = m.price_on()
    return (input_tokens * p_in + cache_write * p_in * 1.25 + cached * p_cache + output_tokens * p_out) / 1e6


@dataclass
class StructuredResult:
    obj: BaseModel | None
    cost: float = 0.0
    model: str = ""
    error: str | None = None


# --------------------------------------------------------------- base brain
class BaseBrain:
    """Shared bookkeeping for the non-Claude providers."""

    provider = "custom"

    def __init__(self, model: str, effort: str = "low", rules: str | None = None) -> None:
        self.model = model
        self.effort = effort
        self.rules = rules or system_rules(
            "A=Cross, B=Circle, X=Square, Y=Triangle, BACK=Touchpad, START=Options.", "BACK",
            "DPAD_DOWN:0.7+START, B:1.5")
        self.usage = Usage()
        self._lock = threading.Lock()

    @property
    def currency(self) -> str:
        info = PROVIDERS.get(self.provider)
        return info.currency if info else "$"

    def _system(self, guide_excerpt: str) -> str:
        return self.rules + ("\n\nWALKTHROUGH GUIDE (reference):\n" + guide_excerpt if guide_excerpt else "")

    def _account(self, model: str, inp: int, out: int, cached: int) -> float:
        cost = estimate(self.provider, model, inp, out, cached)
        with self._lock:
            u = self.usage
            u.calls += 1
            u.input_tokens += inp
            u.output_tokens += out
            u.cache_read += cached
            u.cost_usd += cost
        return cost

    def _fail(self, t0: float, msg: str) -> BrainResult:
        log.error(msg)
        return BrainResult(None, time.monotonic() - t0, 0.0, 0, 0, "", msg)

    def decide(self, jpeg: bytes, objective: str, guide_excerpt: str, telemetry: str,
               history: list[str]) -> BrainResult:  # pragma: no cover - overridden
        raise NotImplementedError

    def structured(self, system: str, text: str, schema: type[BaseModel],
                   effort: str = "medium") -> StructuredResult:  # pragma: no cover - overridden
        raise NotImplementedError


# ------------------------------------------------------------------- OpenAI
def _openai_error(exc: Exception) -> str:
    import openai
    if isinstance(exc, openai.AuthenticationError):
        return "Authentication failed: check the API key"
    if isinstance(exc, openai.PermissionDeniedError):
        return f"Permission denied: {exc.message}"
    if isinstance(exc, openai.NotFoundError):
        return "Model not found (or not available to this key)"
    if isinstance(exc, openai.RateLimitError):
        return "Rate limited or out of credit"
    if isinstance(exc, openai.BadRequestError):
        return f"Bad request: {exc.message}"
    if isinstance(exc, openai.APIStatusError):
        return f"API error {exc.status_code}: {exc.message}"
    if isinstance(exc, openai.APIConnectionError):
        return f"Connection error: {exc}"
    return repr(exc)


OPENAI_MAX_OUT = 16000


class OpenAIBrain(BaseBrain):
    """OpenAI Responses API with Structured Outputs (``responses.parse``)."""

    provider = "openai"

    def __init__(self, model: str, effort: str = "low", api_key: str | None = None, rules: str | None = None,
                 client=None) -> None:
        super().__init__(model, effort, rules)
        if client is None:
            import openai
            client = openai.OpenAI(api_key=api_key, max_retries=1, timeout=60.0)
        self.client = client

    def _parse(self, instructions: str, content: list[dict], schema: type[BaseModel], effort: str):
        return self.client.responses.parse(
            model=self.model, instructions=instructions, text_format=schema, max_output_tokens=OPENAI_MAX_OUT,
            input=[{"role": "user", "content": content}], reasoning={"effort": effort})

    def _cut_off(self) -> float:
        """The answer reached its limit and cannot be read. It was billed, but the library does not say how much."""
        return self._account(self.model, 0, OPENAI_MAX_OUT, 0)

    def _tokens(self, resp) -> tuple[int, int, int]:
        u = resp.usage
        cached = getattr(getattr(u, "input_tokens_details", None), "cached_tokens", 0) or 0
        return u.input_tokens - cached, u.output_tokens, cached

    def decide(self, jpeg: bytes, objective: str, guide_excerpt: str, telemetry: str,
               history: list[str]) -> BrainResult:
        import openai
        content = [{"type": "input_image", "detail": "auto",
                    "image_url": "data:image/jpeg;base64," + base64.standard_b64encode(jpeg).decode("ascii")},
                   {"type": "input_text", "text": build_user_text(objective, telemetry, history)}]
        t0 = time.monotonic()
        try:
            resp = self._parse(self._system(guide_excerpt), content, Decision, self.effort)
        except openai.APIError as exc:
            return self._fail(t0, _openai_error(exc))
        except ValidationError:
            return BrainResult(None, time.monotonic() - t0, self._cut_off(), 0, OPENAI_MAX_OUT, self.model,
                               "The answer was cut off")
        inp, out, cached = self._tokens(resp)
        served = getattr(resp, "model", None) or self.model
        cost = self._account(self.model, inp, out, cached)
        latency = time.monotonic() - t0
        d = resp.output_parsed
        if d is None:
            refusal = next((c.refusal for item in resp.output for c in getattr(item, "content", None) or []
                            if getattr(c, "type", "") == "refusal"), None)
            return BrainResult(None, latency, cost, inp + cached, out, served,
                               f"Model declined: {refusal}" if refusal else "No parsable decision in response")
        return BrainResult(clamp_decision(d), latency, cost, inp + cached, out, served)

    def structured(self, system: str, text: str, schema: type[BaseModel], effort: str = "medium") -> StructuredResult:
        import openai
        try:
            resp = self._parse(system, [{"type": "input_text", "text": text}], schema, effort)
        except openai.APIError as exc:
            return StructuredResult(None, error=_openai_error(exc))
        except ValidationError:
            return StructuredResult(None, self._cut_off(), self.model, "The answer was cut off")
        inp, out, cached = self._tokens(resp)
        cost = self._account(self.model, inp, out, cached)
        obj = resp.output_parsed
        return StructuredResult(obj, cost, self.model, None if obj is not None else "No parsable output")


# ------------------------------------------------- OpenAI-compatible / Hetzner
class CompatBrain(BaseBrain):
    """Chat Completions on any OpenAI-compatible server (Hetzner Inference, local servers, gateways).
    Uses JSON-schema structured output; falls back to JSON mode + schema in the prompt for servers
    that only support ``json_object``."""

    def __init__(self, model: str, effort: str = "low", api_key: str | None = None, rules: str | None = None,
                 base_url: str | None = None, provider: str = "custom", client=None) -> None:
        super().__init__(model, effort, rules)
        self.provider = provider
        if client is None:
            import openai
            client = openai.OpenAI(api_key=api_key or "none", base_url=base_url, max_retries=1, timeout=90.0)
        self.client = client
        self._json_mode_only = False

    def _effort_arg(self, effort: str) -> dict:
        if self.provider != "hetzner":
            return {}  # unknown servers may reject the parameter
        return {"reasoning_effort": _HETZNER_EFFORT.get(self.model, {}).get(effort, effort)}

    def _call(self, system: str, content, schema: type[BaseModel], effort: str):
        """Returns (parsed object or None, response)."""
        messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
        if not self._json_mode_only:
            try:
                resp = self.client.chat.completions.parse(model=self.model, messages=messages,
                                                          response_format=schema, max_tokens=16000,
                                                          **self._effort_arg(effort))
                return resp.choices[0].message.parsed, resp
            except Exception as exc:  # noqa: BLE001
                import openai
                if isinstance(exc, openai.LengthFinishReasonError):  # cut off, but it was billed
                    return None, exc.completion
                if not (isinstance(exc, openai.BadRequestError) and "response_format" in str(exc).lower()
                        or isinstance(exc, openai.UnprocessableEntityError)):
                    raise
                log.warning("Server rejected json_schema; falling back to JSON mode")
                self._json_mode_only = True
        schema_text = json.dumps(schema.model_json_schema())
        messages[0]["content"] = system + "\n\nReply ONLY with a JSON object matching this JSON schema:\n" + schema_text
        resp = self.client.chat.completions.create(model=self.model, messages=messages, max_tokens=16000,
                                                   response_format={"type": "json_object"},
                                                   **self._effort_arg(effort))
        text = resp.choices[0].message.content or ""
        try:
            return schema.model_validate_json(_strip_fences(text)), resp
        except ValidationError:
            return None, resp

    def _tokens(self, resp) -> tuple[int, int, int]:
        u = getattr(resp, "usage", None)
        if u is None:
            return 0, 0, 0
        cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0
        return (u.prompt_tokens or 0) - cached, u.completion_tokens or 0, cached

    def decide(self, jpeg: bytes, objective: str, guide_excerpt: str, telemetry: str,
               history: list[str]) -> BrainResult:
        import openai
        info = PROVIDERS.get(self.provider)
        m = info.model(self.model) if info else None
        t0 = time.monotonic()
        if m is not None and not m.vision:
            return self._fail(t0, f"{self.model} cannot see images - pick a vision model to drive")
        content = [{"type": "image_url", "image_url": {
                        "url": "data:image/jpeg;base64," + base64.standard_b64encode(jpeg).decode("ascii")}},
                   {"type": "text", "text": build_user_text(objective, telemetry, history)}]
        try:
            d, resp = self._call(self._system(guide_excerpt), content, Decision, self.effort)
        except openai.APIError as exc:
            return self._fail(t0, _openai_error(exc))
        inp, out, cached = self._tokens(resp)
        cost = self._account(self.model, inp, out, cached)
        latency = time.monotonic() - t0
        if d is None:
            return BrainResult(None, latency, cost, inp + cached, out, self.model, "No parsable decision in response")
        return BrainResult(clamp_decision(d), latency, cost, inp + cached, out, self.model)

    def structured(self, system: str, text: str, schema: type[BaseModel], effort: str = "medium") -> StructuredResult:
        import openai
        try:
            obj, resp = self._call(system, text, schema, effort)
        except openai.APIError as exc:
            return StructuredResult(None, error=_openai_error(exc))
        inp, out, cached = self._tokens(resp)
        cost = self._account(self.model, inp, out, cached)
        return StructuredResult(obj, cost, self.model, None if obj is not None else "No parsable output")


def _strip_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else ""
        t = t.rsplit("```", 1)[0]
    return t.strip()


# ------------------------------------------------------------------- Gemini
class GeminiBrain(BaseBrain):
    """Google Gen AI SDK: image + JSON response_schema, thinking level from the effort setting."""

    provider = "gemini"

    def __init__(self, model: str, effort: str = "low", api_key: str | None = None, rules: str | None = None,
                 client=None) -> None:
        super().__init__(model, effort, rules)
        if client is None:
            from google import genai
            client = genai.Client(api_key=api_key) if api_key else genai.Client()
        self.client = client
        self._no_thinking_level = False  # older models take thinking_budget instead

    def _generate(self, system: str, parts: list, schema: type[BaseModel], effort: str):
        from google.genai import errors, types
        kwargs = dict(system_instruction=system, response_mime_type="application/json", response_schema=schema,
                      max_output_tokens=16000)
        if not self._no_thinking_level:
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=effort.upper())
        try:
            return self.client.models.generate_content(model=self.model, contents=parts,
                                                       config=types.GenerateContentConfig(**kwargs))
        except errors.ClientError as exc:
            if self._no_thinking_level or "thinking" not in str(exc).lower():
                raise
            self._no_thinking_level = True
            kwargs.pop("thinking_config")
            return self.client.models.generate_content(model=self.model, contents=parts,
                                                       config=types.GenerateContentConfig(**kwargs))

    @staticmethod
    def _tokens(resp) -> tuple[int, int, int]:
        u = getattr(resp, "usage_metadata", None)
        if u is None:
            return 0, 0, 0
        cached = u.cached_content_token_count or 0
        out = (u.candidates_token_count or 0) + (u.thoughts_token_count or 0)  # thinking bills as output
        return (u.prompt_token_count or 0) - cached, out, cached

    @staticmethod
    def _error(exc: Exception) -> str:
        code = getattr(exc, "code", None)
        msg = getattr(exc, "message", None) or str(exc)
        if code in (401, 403):
            return "Authentication failed: check the Gemini API key"
        if code == 404:
            return "Model not found (or not available to this key)"
        if code == 429:
            return "Rate limited or quota exhausted"
        return f"Gemini API error {code}: {msg}"

    @staticmethod
    def _parsed(resp, schema: type[BaseModel]):
        obj = getattr(resp, "parsed", None)
        if isinstance(obj, schema):
            return obj
        try:
            return schema.model_validate_json(_strip_fences(resp.text or ""))
        except (ValidationError, ValueError, TypeError):
            return None

    def decide(self, jpeg: bytes, objective: str, guide_excerpt: str, telemetry: str,
               history: list[str]) -> BrainResult:
        from google.genai import errors, types
        parts = [types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"),
                 build_user_text(objective, telemetry, history)]
        t0 = time.monotonic()
        try:
            resp = self._generate(self._system(guide_excerpt), parts, Decision, self.effort)
        except errors.APIError as exc:
            return self._fail(t0, self._error(exc))
        inp, out, cached = self._tokens(resp)
        cost = self._account(self.model, inp, out, cached)
        latency = time.monotonic() - t0
        d = self._parsed(resp, Decision)
        if d is None:
            reason = getattr(getattr(resp, "prompt_feedback", None), "block_reason", None)
            return BrainResult(None, latency, cost, inp + cached, out, self.model,
                               f"Blocked ({reason})" if reason else "No parsable decision in response")
        return BrainResult(clamp_decision(d), latency, cost, inp + cached, out, self.model)

    def structured(self, system: str, text: str, schema: type[BaseModel], effort: str = "medium") -> StructuredResult:
        from google.genai import errors
        try:
            resp = self._generate(system, [text], schema, effort)
        except errors.APIError as exc:
            return StructuredResult(None, error=self._error(exc))
        inp, out, cached = self._tokens(resp)
        cost = self._account(self.model, inp, out, cached)
        obj = self._parsed(resp, schema)
        return StructuredResult(obj, cost, self.model, None if obj is not None else "No parsable output")


# ------------------------------------------------------------------- Claude
class ClaudeProviderBrain(ClaudeBrain):
    """ClaudeBrain plus the provider interface used by the planner."""

    provider = "claude"
    currency = "$"

    def structured(self, system: str, text: str, schema: type[BaseModel], effort: str = "medium") -> StructuredResult:
        import anthropic
        from claude_brain import estimate_cost, json_format, parse_answer
        try:
            resp = self.client.messages.create(
                model=self.model, max_tokens=16000, system=system, messages=[{"role": "user", "content": text}],
                output_config={"effort": effort, "format": json_format(schema)})
        except anthropic.APIError as exc:
            return StructuredResult(None, error=f"Claude API error: {exc}")
        cost = estimate_cost(resp.model or self.model, resp.usage)
        with self._lock:
            self.usage.calls += 1
            self.usage.cost_usd += cost
        obj, error = parse_answer(resp, schema)
        return StructuredResult(obj, cost, self.model, error)


# ------------------------------------------------------------------ factory
def make_brain(provider: str, model: str, effort: str = "low", api_key: str | None = None,
               rules: str | None = None, base_url: str | None = None):
    info = PROVIDERS.get(provider)
    if info is None:
        raise ValueError(f"Unknown provider {provider!r}")
    if not model:
        raise ValueError("Pick a model first")
    if provider == "claude":
        return ClaudeProviderBrain(model=model, effort=effort, api_key=api_key, rules=rules)
    if provider == "openai":
        return OpenAIBrain(model, effort, api_key, rules)
    if provider == "gemini":
        return GeminiBrain(model, effort, api_key, rules)
    if info.local:
        from local_ai import LocalBrain
        return LocalBrain(model, backend=provider, base_url=base_url or info.base_url, rules=rules, effort=effort)
    url = info.base_url or base_url
    if not url:
        raise ValueError("Enter the server's base URL (e.g. http://localhost:11434/v1)")
    return CompatBrain(model, effort, api_key, rules, base_url=url, provider=provider)


def list_models(provider: str, api_key: str | None, base_url: str | None = None) -> list[str]:
    """Live model IDs from the provider (free calls). Raises on auth/network errors."""
    if PROVIDERS[provider].local:
        from local_ai import list_local_models
        return list_local_models(base_url or PROVIDERS[provider].base_url, provider)
    if provider == "claude":
        import anthropic
        client = anthropic.Anthropic(api_key=api_key, max_retries=0, timeout=15.0) if api_key \
            else anthropic.Anthropic(max_retries=0, timeout=15.0)
        return sorted(m.id for m in client.models.list(limit=100))
    if provider == "gemini":
        from google import genai
        client = genai.Client(api_key=api_key) if api_key else genai.Client()
        out = []
        for m in client.models.list():
            actions = getattr(m, "supported_actions", None) or []
            name = (m.name or "").removeprefix("models/")
            if name.startswith("gemini") and (not actions or "generateContent" in actions):
                out.append(name)
        return sorted(out)
    import openai
    info = PROVIDERS[provider]
    client = openai.OpenAI(api_key=api_key or "none", base_url=info.base_url or base_url or None,
                           max_retries=0, timeout=15.0)
    ids = [m.id for m in client.models.list()]
    if provider == "openai":  # skip audio/image/embedding/moderation models
        ids = [i for i in ids if i.startswith(("gpt-", "o")) and not any(
            x in i for x in ("audio", "realtime", "image", "tts", "transcribe", "search", "embedding"))]
    return sorted(ids)


def verify_key(provider: str, api_key: str | None, base_url: str | None = None) -> tuple[bool, str]:
    try:
        ids = list_models(provider, api_key, base_url)
    except Exception as exc:  # noqa: BLE001 - every SDK has its own error types
        text = str(exc).splitlines()[0][:160] if str(exc) else repr(exc)
        low = text.lower()
        if any(s in low for s in ("401", "403", "auth", "invalid", "api key")):
            return False, "Key rejected (invalid or revoked)"
        return False, text
    info = PROVIDERS[provider]
    if info.local:
        return bool(ids), (f"Server reachable ({len(ids)} models) - use Vision check to test one" if ids
                           else "Server reachable but no models are loaded")
    return True, (f"Key accepted ({len(ids)} models)" + (
        "" if not ids or not info.default_model or info.default_model in ids
        else f"; note: {info.default_model} not listed"))


# --------------------------------------------------------------- guide search
def openai_search(client, query: str, domains: list[str], model: str = "gpt-6-luna",
                  max_hits: int = 5) -> tuple[list[tuple[str, str]], float, int, str]:
    """Web search via the OpenAI Responses API restricted to ``domains``.
    Returns ([(url, title)] best first, est. cost, searches, ranked text)."""
    resp = client.responses.create(
        model=model, input=query, tools=[{"type": "web_search", "filters": {"allowed_domains": domains}}],
        include=["web_search_call.action.sources"], reasoning={"effort": "low"})
    hits: list[tuple[str, str]] = []
    searches = 0
    text = ""
    for item in resp.output:
        if item.type == "web_search_call":
            searches += 1
            for s in getattr(getattr(item, "action", None), "sources", None) or []:
                if getattr(s, "url", None):
                    hits.append((s.url, s.url))
        elif item.type == "message":
            for c in item.content:
                if getattr(c, "type", "") == "output_text":
                    text += c.text + "\n"
                    for a in getattr(c, "annotations", None) or []:
                        if getattr(a, "type", "") == "url_citation":
                            hits.insert(0, (a.url, a.title))
    u = resp.usage
    cached = getattr(getattr(u, "input_tokens_details", None), "cached_tokens", 0) or 0
    cost = estimate("openai", model, u.input_tokens - cached, u.output_tokens, cached) + 0.01 * searches
    return hits, cost, searches, text


@dataclass
class KeyStatus:
    provider: str
    saved: bool
    env: bool

    @property
    def available(self) -> bool:
        return self.saved or self.env


def key_status(provider: str, load: Callable[[str], str | None]) -> KeyStatus:
    import os
    info = PROVIDERS[provider]
    return KeyStatus(provider, load(provider) is not None,
                     any(os.environ.get(v, "").strip() for v in info.env_vars))


__all__ = ["PROVIDERS", "DEFAULT_PROVIDER", "EFFORTS", "ModelInfo", "ProviderInfo", "StructuredResult",
           "make_brain", "list_models", "verify_key", "model_label", "estimate", "openai_search",
           "key_status"]

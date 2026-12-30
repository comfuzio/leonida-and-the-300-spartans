"""API key storage in the OS credential vault (Windows Credential Manager via ``keyring``).

The keys never touch the project folder, settings files or logs, so the repo can be
published safely. One entry per AI provider. Resolution order used by the app:
  1. key saved in the app (Credential Manager)
  2. the provider's environment variable (ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY,
     HETZNER_INFERENCE_TOKEN, ...) / for Claude also an `ant auth login` profile (SDK default)
"""

from __future__ import annotations

import logging
import os

import keyring
from keyring.errors import KeyringError, PasswordDeleteError

log = logging.getLogger(__name__)

SERVICE = "Leonida Autopilot"
ACCOUNT = "anthropic_api_key"  # Claude keeps its original entry so saved keys survive the update
KEYS_URL = "https://platform.claude.com/settings/keys"


def _account(provider: str) -> str:
    return ACCOUNT if provider == "claude" else f"{provider}_api_key"


def load_key(provider: str = "claude") -> str | None:
    try:
        return keyring.get_password(SERVICE, _account(provider)) or None
    except KeyringError as exc:
        log.warning("Could not read the credential vault: %s", exc)
        return None


def save_key(key: str, provider: str = "claude") -> None:
    keyring.set_password(SERVICE, _account(provider), key.strip())


def delete_key(provider: str = "claude") -> None:
    try:
        keyring.delete_password(SERVICE, _account(provider))
    except PasswordDeleteError:  # usually: there was none
        if load_key(provider):
            raise  # it is still there, and the user must know


def looks_like_key(key: str, provider: str = "claude") -> bool:
    from ai_providers import PROVIDERS
    k = key.strip()
    if not k.isascii() or any(c.isspace() for c in k):  # a Greek or Cyrillic letter typed for a Latin one, or text around the key
        return False
    info = PROVIDERS.get(provider)
    prefix = info.key_prefix if info else ""
    if provider == "claude":
        return k.startswith("sk-ant-") and len(k) > 40 and " " not in k
    return k.startswith(prefix) and len(k) >= 16 and " " not in k


def mask(key: str) -> str:
    k = key.strip()
    return f"{k[:7]}…{k[-4:]}" if len(k) > 12 else "…"


def env_key_present(provider: str = "claude") -> bool:
    from ai_providers import PROVIDERS
    info = PROVIDERS.get(provider)
    names = info.env_vars if info else ("ANTHROPIC_API_KEY",)
    return any(os.environ.get(n, "").strip() for n in names)


def resolve_key(provider: str = "claude") -> str | None:
    """Saved key, else the provider's environment variable (None: let the SDK decide)."""
    from ai_providers import PROVIDERS
    saved = load_key(provider)
    if saved:
        return saved
    info = PROVIDERS.get(provider)
    for n in (info.env_vars if info else ()):
        v = os.environ.get(n, "").strip()
        if v:
            return v
    return None

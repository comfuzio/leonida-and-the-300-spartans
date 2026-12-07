"""API key storage in the OS credential vault (Windows Credential Manager via ``keyring``).

The key never touches the project folder, settings files or logs, so the repo can be
published safely. Resolution order used by the app:
  1. key saved in the app (Credential Manager)
  2. ANTHROPIC_API_KEY environment variable / `ant auth login` profile (SDK default)
"""

from __future__ import annotations

import logging
import os

import keyring
from keyring.errors import KeyringError, PasswordDeleteError

log = logging.getLogger(__name__)

SERVICE = "Leonida Autopilot"
ACCOUNT = "anthropic_api_key"
KEYS_URL = "https://platform.claude.com/settings/keys"


def load_key() -> str | None:
    try:
        return keyring.get_password(SERVICE, ACCOUNT) or None
    except KeyringError as exc:
        log.warning("Could not read the credential vault: %s", exc)
        return None


def save_key(key: str) -> None:
    keyring.set_password(SERVICE, ACCOUNT, key.strip())


def delete_key() -> None:
    try:
        keyring.delete_password(SERVICE, ACCOUNT)
    except PasswordDeleteError:
        pass


def looks_like_key(key: str) -> bool:
    k = key.strip()
    return k.startswith("sk-ant-") and len(k) > 40 and " " not in k


def mask(key: str) -> str:
    k = key.strip()
    return f"{k[:7]}…{k[-4:]}" if len(k) > 12 else "…"


def env_key_present() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY", "").strip())

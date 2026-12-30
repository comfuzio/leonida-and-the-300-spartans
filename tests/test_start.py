"""The start of the program: what is slow to load waits until it is needed."""

import subprocess
import sys
import threading
from pathlib import Path

import window_ai
from test_first_use import window  # noqa: F401 - a fixture

SLOW = ("anthropic", "openai", "google.genai")


def test_the_window_does_not_wait_for_the_ai_libraries():
    code = f"import sys, app; print([m for m in {SLOW} if m in sys.modules])"
    out = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).parents[1], capture_output=True, text=True, timeout=300)
    assert out.stdout.strip() == "[]", out.stdout + out.stderr


def _warm(w, monkeypatch, provider, key):
    loaded = []
    monkeypatch.setattr(window_ai.importlib, "import_module", loaded.append)
    monkeypatch.setattr(window_ai.secrets_store, "load_key", lambda p: key)
    monkeypatch.setattr(window_ai.secrets_store, "env_key_present", lambda p: False)
    monkeypatch.setattr(w, "_prov", lambda: provider)
    w.warm_up()
    for t in threading.enumerate():
        if t.name == "LoadAI":
            t.join(10)
    return loaded


def test_with_a_key_the_library_is_loaded_in_the_background(window, monkeypatch):  # noqa: F811
    w = window()
    for provider, library in (("claude", "anthropic"), ("openai", "openai"), ("gemini", "google.genai"), ("ollama", "openai")):
        assert _warm(w, monkeypatch, provider, "k") == [library]


def test_without_a_key_nothing_is_loaded(window, monkeypatch):  # noqa: F811
    assert _warm(window(), monkeypatch, "claude", None) == []

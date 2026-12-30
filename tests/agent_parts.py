"""The agent's methods are in several files. What a test replaces has to be replaced in each of them, above all the clock:
otherwise a part would quietly go on with the real one."""

import sys

from agent import Agent

MODULES = [sys.modules[c.__module__] for c in Agent.__mro__ if c is not object]


def replace(monkeypatch, name, value):
    """Replace ``name`` in every file of the agent that uses it."""
    found = [m for m in MODULES if hasattr(m, name)]
    assert found, f"no part of the agent uses {name}"
    for m in found:
        monkeypatch.setattr(m, name, value)

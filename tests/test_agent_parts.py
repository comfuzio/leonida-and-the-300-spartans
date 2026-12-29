"""The agent's methods are in several files (agent_*.py). They have to work together like one class."""

import ast
from pathlib import Path

import pytest

import agent
import agent_parts

ROOT = Path(__file__).resolve().parent.parent
FILES = ("agent.py", *sorted(p.name for p in ROOT.glob("agent_*.py")))


def test_no_part_hides_a_method_of_another():
    seen = {}
    for name in FILES:
        for c in ast.parse((ROOT / name).read_text(encoding="utf-8")).body:
            if isinstance(c, ast.ClassDef) and (c.name.endswith("Part") or c.name == "Agent"):
                for f in c.body:
                    if isinstance(f, ast.FunctionDef):
                        assert f.name not in seen, f"{f.name} is in {name} and in {seen[f.name]}"
                        seen[f.name] = name
    assert len(seen) > 60


def test_every_part_belongs_to_the_agent():
    used = {Path(m.__file__).name for m in agent_parts.MODULES}
    assert used == set(FILES) - {"agent_base.py"}


def test_a_pretended_clock_reaches_every_part(monkeypatch):
    clock = object()
    agent_parts.replace(monkeypatch, "time", clock)
    assert all(m.time is clock for m in agent_parts.MODULES)
    with pytest.raises(AssertionError):
        agent_parts.replace(monkeypatch, "no such name", 1)


def test_the_parts_write_to_one_log():
    assert {m.log.name for m in agent_parts.MODULES if hasattr(m, "log")} == {agent.log.name} == {"agent"}

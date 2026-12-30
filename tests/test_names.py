"""Every global name that a function uses has to exist. A method that was moved to another file may have left an import
behind, which otherwise shows only when somebody presses that button."""

import builtins
import dis
import importlib
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def names(code):
    for i in dis.get_instructions(code):
        if i.opname in ("LOAD_GLOBAL", "LOAD_NAME"):
            yield i.argval, i.positions.lineno
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            yield from names(c)


@pytest.mark.parametrize("name", sorted(p.stem for p in ROOT.glob("*.py") if p.stem != "conftest"))
def test_every_name_is_there(name):
    if name == "capture_win" and sys.platform != "win32":
        pytest.skip("needs Windows")
    module = importlib.import_module(name)
    code = compile((ROOT / f"{name}.py").read_text(encoding="utf-8"), f"{name}.py", "exec")
    inside = [c for c in code.co_consts if isinstance(c, types.CodeType)]
    known = set(vars(module)) | set(dir(builtins)) | {"__class__", "__qualname__", "__module__", "__annotations__", "__conditional_annotations__"}
    missing = []
    for c in inside:
        local = set(c.co_names) if c.co_flags & 0x2 == 0 else set()  # the body of a class has names of its own
        missing += [(n, line) for n, line in names(c) if n not in known and n not in local]
    assert not missing

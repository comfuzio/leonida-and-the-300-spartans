"""The list of goals through every planned trouble, once each and short. The whole eight hours: python tools/long_list.py"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

from long_list import KINDS, STOPS, grown, part  # noqa: E402


@pytest.mark.parametrize("kind", KINDS)
def test_no_trouble_leaves_a_button_pressed(tmp_path, kind):
    r = part(tmp_path, 0.035, 1, rows=2, kinds=(kind,), first=6.0)
    assert r["trouble"][kind] >= 1 and r["calls"] == 0
    assert not r["wrong"], r["wrong"]
    if kind in STOPS:
        assert r["not"] >= 1, r["why"]
    else:
        assert r["done"] + r["not"] >= 1


def test_growing_is_noticed():
    row = {"names": ["a"], "threads": 3, "handles": 200, "MB": 500.0, "objects": 100_000, "sizes": {"a": 1}}
    assert grown([row] * 8) == []
    more = {**row, "threads": 4, "sizes": {"a": 500}}
    assert grown([row] * 7 + [more]) == ["a 1 -> 500"]  # one more thread in one look is only at work just then
    assert grown([row] * 6 + [more] * 2) == ["threads 3 -> 4 ['a']", "a 1 -> 500"]
    assert grown([row]) == ["it ended too early"]

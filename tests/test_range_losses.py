"""Where the points of a round went (range_losses.py)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from range_losses import REASONS, Round, Shot, Target, best, losses, main, table  # noqa: E402
from shooting_range import Score  # noqa: E402


def shots(n, *kinds, at=1.0):
    return [(at + 0.4 * i, n, k) for i, k in enumerate(kinds)]


def played(targets, fired, reloads=()):
    s, out = Score(), []
    for t, n, k in fired:
        if k == "miss":
            s.miss()
        out.append(Shot(t, n, k == "head", 0 if k == "miss" else s.hit(k == "head")))
    return Round("r", s.points, targets, out, list(reloads))


def test_the_best_there_is():
    assert best(1) == 150 and best(18) == 11125  # "Alien Beginner"


def test_reasons_add_up():
    ts = [Target(i, 5.0 * i, 5.0 * i + 4, 5.0 * i + 1 if i != 2 else None, 5.0 * i + 1, 3.0 if i == 4 else 0.0) for i in range(6)]
    r = played(ts, shots(0, "body", "body", "head") + shots(1, "head", at=6) + shots(3, "body", "miss", at=16) + shots(5, "body", "body", "body", at=26),
               [(20.0, 23.0)])
    lost = losses(r)
    assert set(lost) == set(REASONS) and sum(lost.values()) + r.score == best(6)
    assert all(lost[k] > 0 for k in ("never seen", "missed", "too slow", "no bullseye", "reloading"))


@pytest.mark.parametrize("off, seen, why", [(3.0, None, "wrong place"), (0.0, None, "never seen"), (0.0, 1.0, "too slow"), (3.0, 1.0, "wrong place")])
def test_one_reason(off, seen, why):
    assert losses(Round(targets=[Target(0, 0, 5, seen, None, off)])) == {k: 150 * (k == why) for k in REASONS}


def test_the_file_and_the_table(tmp_path, capsys, monkeypatch):
    r = played([Target(0, 0, 4, 0.5, 0.9)], shots(0, "body", "miss", "head"), [(3.0, 4.6)])
    assert Round.read(r.text()) == r
    assert Round.read(r.text() + 'broken {\n[1]\n{"shot": "x"}\n') == r  # broken off
    f = tmp_path / "a.jsonl"
    f.write_text(r.text(), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["x", str(f)])
    assert main() == 0 and "125" in capsys.readouterr().out
    r.score = 100
    assert "the game showed 100" in table([r])

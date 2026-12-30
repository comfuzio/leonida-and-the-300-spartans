"""tools/range_replay.py: the aiming loop in a picture held still. Drawn pictures only, no controller."""

import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path[:0] = [str(p) for p in (Path(__file__).resolve().parent.parent, Path(__file__).resolve().parent.parent / "tools")]

import range_replay as replay  # noqa: E402
from range_drawings import alien, police, robber, robot, with_sky, zombie  # noqa: E402
from range_place import moved  # noqa: E402

FIGURES = [("aliens", alien, 20), ("zombies", zombie, 10), ("robbers", robber, 8), ("robots", robot, 5)]


def test_turning_in_a_picture_is_turning():
    still = replay.Still(with_sky(3))
    a, b = still.picture(0, 0), still.picture(3, 1.5)
    assert np.array_equal(a, still.frame)
    assert moved(a, b, replay.AIM_FOCAL) == pytest.approx((3, 1.5), abs=0.15)
    x, y = still.at(3, 1.5)
    assert x == pytest.approx(replay.W / 2 + replay.F * math.tan(math.radians(3)), abs=0.5) and y < replay.H / 2 - 30


def test_the_display_does_not_turn_along():
    f = with_sky(3)
    cv2.rectangle(f, (900, 430), (1000, 500), (255, 255, 255), -1)
    turned = replay.Still(f).picture(5, 0)
    assert (turned[440:490, 910:990] == 255).all() and not (turned[440:490, 760:850] == 255).all()


@pytest.mark.parametrize("kind, draw, size", FIGURES)
def test_two_shots_at_the_body_and_one_at_the_head(kind, draw, size):
    r = replay.try_out(draw(with_sky(1), 560, 230, size), kind, seed=2)
    assert [s.head for s in r.shots] == [False, False, True]
    assert not any(replay.missed(s, kind) for s in r.shots), r.shots
    head = r.shots[-1]
    assert math.hypot(head.x - 560, head.y - 230) < size


def test_no_shot_at_an_officer_or_right_beside_one():
    f = robber(police(with_sky(1), 444, 222, 7), 420, 230, 8)
    assert not replay.try_out(f, "robbers", seconds=2.0).shots
    assert not replay.try_out(police(with_sky(1), 444, 222, 7), "robbers", seconds=2.0).shots


def test_what_counts_as_beside():
    assert replay.missed(replay.Shot(1.0, 0, 0, True, (0.0, -1.2)), "robots")
    assert not replay.missed(replay.Shot(1.0, 0, 0, True, (0.3, -0.5)), "robots")
    assert replay.missed(replay.Shot(1.0, 0, 0, False, (-3.0, 0.0)), "robbers")


def test_files_and_sheets(tmp_path, capsys, monkeypatch):
    folder = tmp_path / "Bilder ä"
    folder.mkdir()
    cv2.imencode(".jpg", zombie(with_sky(1), 560, 230, 10))[1].tofile(folder / "a.jpg")
    (folder / "b.jpg").write_bytes(b"no picture")
    monkeypatch.setattr(sys, "argv", ["x", str(folder), "--kind", "zombies", "--out", str(tmp_path / "out"), "--jobs", "1"])
    assert replay.main() == 0
    assert "1 pictures, 1 with a sure target, fired in 1, 3 shots, 1 at heads" in capsys.readouterr().out
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["zombies_00.jpg"]

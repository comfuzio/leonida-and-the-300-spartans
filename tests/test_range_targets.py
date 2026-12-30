"""The targets of Rodgers Ranch (range_targets.py), drawn here by hand from their description and not with the reader's own pattern.
How it does with real pictures was measured with private ones and is in docs/shooting-range.md."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path[:0] = [str(p) for p in (Path(__file__).resolve().parent.parent, Path(__file__).resolve().parent.parent / "tools")]

from range_drawings import alien, animal, ground as scene  # noqa: E402
from range_targets import H, W, aliens, animals  # noqa: E402

@pytest.mark.parametrize("light", [1.0, 0.7, 0.45])
@pytest.mark.parametrize("size", [16, 22, 32])
def test_an_alien_in_every_light(size, light):
    f = (alien(scene(size), 520, 250, size) * light).astype(np.uint8)
    got = aliens(f)
    assert got and got[0].sure and np.hypot(got[0].x - 520, got[0].y - 250) < 0.45 * size
    assert got[0].size == pytest.approx(size, rel=0.35)


def test_three_aliens():
    f = scene(4)
    for x in (200, 480, 760):
        alien(f, x, 240, 22)
    assert sorted(round(a.x / 40) for a in aliens(f) if a.sure) == [5, 12, 19]


def test_no_alien_without_eyes_and_in_another_colour():
    assert not [a for a in aliens(alien(scene(5), 500, 250, 24, eyes=False)) if a.sure]
    assert not [a for a in aliens(alien(scene(6), 500, 250, 24, skin=(110, 140, 215))) if a.sure]  # a face


def test_nothing_in_an_empty_scene():
    for seed in range(6):
        assert not [a for a in aliens(scene(seed)) if a.sure] and not [s for s in animals(scene(seed)) if s.sure]


@pytest.mark.parametrize("light", [1.0, 0.7])
@pytest.mark.parametrize("size", [7, 11, 16])
def test_the_red_spot_on_a_black_animal(size, light):
    got = [s for s in animals((animal(scene(size), 480, 260, size) * light).astype(np.uint8)) if s.sure]
    assert len(got) == 1 and np.hypot(got[0].x - 480, got[0].y - 260) < 0.4 * size


def test_red_on_something_else_is_no_spot():
    assert not [s for s in animals(animal(scene(1), 480, 260, 12, spot=None)) if s.sure]
    assert not [s for s in animals(animal(scene(2), 480, 260, 12, fur=(120, 160, 180))) if s.sure]  # a sign
    assert not [s for s in animals(animal(scene(3), 480, 260, 12, spot=(25, 60, 125))) if s.sure]  # the end of a log

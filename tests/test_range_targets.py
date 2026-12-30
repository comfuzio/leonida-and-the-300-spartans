"""The targets of Rodgers Ranch (range_targets.py), drawn here by hand from their description and not with the reader's own pattern.
How it does with real pictures was measured with private ones and is in docs/shooting-range.md."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from range_targets import H, W, aliens, animals  # noqa: E402

K = 8  # drawn so much larger, then made small


def scene(seed=0, back=(70, 110, 140)) -> np.ndarray:
    """Straw, boards and sand: large soft patches with some grain."""
    r = np.random.default_rng(seed)
    f = np.full((H, W, 3), back, np.float32)
    f += cv2.resize(r.normal(0, 22, (18, 32)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)[..., None]
    return np.clip(f + r.normal(0, 4, (H, W, 1)), 0, 255).astype(np.uint8)


def paste(f, draw, x, y, size):
    a = int(5 * size)
    page = cv2.resize(f[y - a:y + a, x - a:x + a], None, fx=K, fy=K, interpolation=cv2.INTER_NEAREST)
    draw(page, np.array([a * K, a * K]), size * K)
    f[y - a:y + a, x - a:x + a] = cv2.resize(page, (2 * a, 2 * a), interpolation=cv2.INTER_AREA)
    return f


def alien(f, x, y, size, eyes=True, skin=(65, 175, 120)):
    """``size``: half the width of the whole head."""
    def draw(p, c, s):
        def pt(dx, dy):
            return tuple(int(v) for v in np.round(c + np.array([dx, dy]) * s))
        cv2.ellipse(p, pt(0, 3.1), (int(1.3 * s), int(1.7 * s)), 0, 0, 360, (225, 225, 220), -1)
        cv2.ellipse(p, pt(0, 3.1), (int(1.15 * s), int(1.55 * s)), 0, 0, 360, (190, 160, 110), -1)
        for grow, colour in ((1.0, (230, 235, 230)), (0.86, tuple(int(0.45 * v) for v in skin)), (0.78, skin)):
            a = np.linspace(0, 2 * np.pi, 80)
            px, py = np.sin(a), -np.cos(a)
            px = px * (1 - 0.40 * np.maximum(py, 0) ** 1.3)
            py = np.where(py > 0, py * 1.25, py)
            cv2.fillPoly(p, [np.round(c + np.stack([px, py], 1) * grow * s * 0.95 + (0, -0.05 * s)).astype(np.int32)], colour)
        for side in (-1, 1) if eyes else ():
            cv2.ellipse(p, pt(side * 0.33, 0.32), (int(0.37 * s), int(0.16 * s)), -side * 60, 0, 360, (12, 14, 12), -1)
    return paste(f, draw, x, y, size)


def animal(f, x, y, size, spot=(30, 28, 125), fur=(38, 36, 36)):
    """``size``: half the width of the red spot."""
    def draw(p, c, s):
        s = int(s)
        cv2.ellipse(p, tuple(int(v) for v in c - (0, s)), (int(2.7 * s), int(3.6 * s)), 0, 0, 360, (190, 190, 185), -1)
        cv2.ellipse(p, tuple(int(v) for v in c - (0, s)), (int(2.4 * s), int(3.3 * s)), 0, 0, 360, fur, -1)
        if spot:
            cv2.circle(p, tuple(int(v) for v in c), s, spot, -1)
    return paste(f, draw, x, y, size)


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

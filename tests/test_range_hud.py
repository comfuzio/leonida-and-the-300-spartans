"""The game's own counting, read from the picture (range_hud.py). The display is drawn here with narrow digits; that the reader also
reads the real one was measured with private pictures from a PS5 and cannot be repeated here."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path[:0] = [str(p) for p in (Path(__file__).resolve().parent.parent, Path(__file__).resolve().parent.parent / "tools")]

from range_drawings import blocks, write  # noqa: E402
from range_hud import SHIFTS, H, Hud, W, change, plausible, read  # noqa: E402

def display(points=2350, clock="00:41.270", factor=3, bar=0.4, eyes=7, bullets=28, shift=0, back=40) -> np.ndarray:
    f = np.random.default_rng(1).integers(back - 15, back + 15, (H, W, 3), np.uint8)
    write(f, str(points), 1000, 480 + shift, 21)
    write(f, clock, 1000, 513 + shift, 14)
    write(f, str(eyes), 998, 418 + shift, 11)
    write(f, str(factor), 1002, 446 + shift, 12)
    blocks(f, bullets, 983, 17)
    f[464 + shift:468 + shift, 893:893 + round(110 * bar)] = (170, 90, 240)
    return f


@pytest.mark.parametrize("shift", SHIFTS)
def test_everything_is_read(shift):
    h = read(display(shift=shift))
    assert (h.points, h.clock, h.factor, h.bullseyes, h.bullets) == (2350, 41.2, 3, 7, 28) and h.bar == pytest.approx(0.4, abs=0.02)


@pytest.mark.parametrize("points", [0, 25, 175, 975, 4200, 7525, 11125])
def test_points(points):
    assert read(display(points=points)).points == points


def test_bullets():
    """The digits are drawn with the reader's own shapes: this shows that they are kept apart, not that the game's look like this."""
    for n in range(100):
        assert read(display(bullets=n)).bullets == n
    f = cv2.GaussianBlur(display(bullets=16), (0, 0), 0.6)
    assert read(f).bullets == 16


def test_a_number_without_its_last_digit_is_not_read():
    f = display(bullets=16)
    f[:40, 975:990] = 40
    assert read(f).bullets is None


def test_bullets_in_front_of_a_bright_sky():
    for n in (0, 4, 6, 16, 28, 33):
        f = display(bullets=n)
        sky = np.random.default_rng(n).integers(205, 222, (60, 200, 3), np.uint8)
        f[:60, 824:] = np.where(f[:60, 824:] > 240, f[:60, 824:], sky)
        assert read(f).bullets == n


def test_all_digits_at_full_hd():
    for clock, s in (("01:09.356", 69.3), ("00:58.462", 58.4), ("00:07.218", 7.2)):
        assert read(cv2.resize(display(clock=clock), (1920, 1080), interpolation=cv2.INTER_CUBIC)).clock == pytest.approx(s)


def test_nothing_is_better_than_something_wrong():
    assert read(np.full((H, W, 3), 60, np.uint8)) is None
    assert read(np.random.default_rng(3).integers(0, 255, (H, W, 3), np.uint8)) is None
    assert read(display(points=2351)) is None  # the game only gives 25s
    assert read(display(back=235)) is None  # white on white


def hud(points, factor, bar, clock=30.0):
    return Hud(points, clock, factor, bar)


@pytest.mark.parametrize("a, b, hits, lost", (
    (hud(100, 1, .2), hud(200, 1, .4, 29), 1, False), (hud(400, 1, .8), hud(500, 2, 0.0, 29), 1, False),
    (hud(500, 2, .4), hud(500, 2, .4, 29), 0, False), (hud(4000, 4, .6), hud(4000, 3, 0.0, 29), None, True)))
def test_what_happened(a, b, hits, lost):
    c = change(a, b)
    assert (c.won, c.hits, c.lost_row) == (b.points - a.points, hits, lost)


def test_a_wrong_reading_is_noticed():
    a = hud(500, 2, .4)
    assert plausible(None, a) and plausible(a, hud(500, 2, .4, 29.9)) and plausible(a, Hud(0, 70.0, 1, 0.0))
    assert not plausible(a, hud(400, 2, .4, 29)) and not plausible(a, hud(600, 2, .4, 35)) and not plausible(a, None)

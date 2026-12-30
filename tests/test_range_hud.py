"""The game's own counting, read from the picture (range_hud.py). The display is drawn here with narrow digits; that the reader also
reads the real one was measured with private pictures from a PS5 and cannot be repeated here."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from range_hud import SHIFTS, H, Hud, W, change, plausible, read  # noqa: E402

FONT = ImageFont.load_default(80)


def glyph(d: str, h: int) -> np.ndarray:
    img = Image.new("L", (160, 160))
    ImageDraw.Draw(img).text((40, 30), d, fill=255, font=FONT, stroke_width=4)
    a = np.array(img)
    ys, xs = np.nonzero(a > 127)
    w = max(2, round(h * (0.26 if d == "1" else 0.56)))
    return cv2.resize(a[ys.min():ys.max() + 1, xs.min():xs.max() + 1], (w, h), interpolation=cv2.INTER_AREA)


def write(f: np.ndarray, text: str, right: int, top: int, h: int) -> None:
    x = right
    for c in reversed(text):
        if c in ":.":
            x -= 3
            f[top + h - 2:top + h, x:x + 2] = 250
        else:
            a = glyph(c, h)
            x -= a.shape[1]
            f[top:top + h, x:x + a.shape[1]] = np.maximum(f[top:top + h, x:x + a.shape[1]], a[..., None])
        x -= 2


def display(points=2350, clock="00:41.270", factor=3, bar=0.4, eyes=7, bullets=28, shift=0, back=40) -> np.ndarray:
    f = np.random.default_rng(1).integers(back - 15, back + 15, (H, W, 3), np.uint8)
    write(f, str(points), 1000, 480 + shift, 21)
    write(f, clock, 1000, 513 + shift, 14)
    write(f, str(eyes), 998, 418 + shift, 11)
    write(f, str(factor), 1002, 446 + shift, 12)
    write(f, str(bullets), 985, 14, 10)
    f[464 + shift:468 + shift, 893:893 + round(110 * bar)] = (170, 90, 240)
    return f


@pytest.mark.parametrize("shift", SHIFTS)
def test_everything_is_read(shift):
    h = read(display(shift=shift))
    assert (h.points, h.clock, h.factor, h.bullseyes, h.bullets) == (2350, 41.2, 3, 7, 28) and h.bar == pytest.approx(0.4, abs=0.02)


@pytest.mark.parametrize("points", [0, 25, 175, 975, 4200, 7525, 11125])
def test_points(points):
    assert read(display(points=points)).points == points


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

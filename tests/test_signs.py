"""Finding button signs and symbols. The pictures here are drawn in another way than the ones signs.py compares with
(another font, another size, blurred, noisy, over scenery): that is no proof for the real game, which nobody has a
picture of yet."""

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw

import signs
from defence import _icon

BIG = 8
STROKES = {"L": [[(0, 0), (0, 7), (3.6, 7)]], "1": [[(0.4, 1.4), (2, 0), (2, 7)]],
           "2": [[(0, 1.6), (0.8, 0.2), (2.8, 0.2), (3.6, 1.6), (3.2, 3), (0, 7), (3.8, 7)]],
           "R": [[(0, 7), (0, 0), (2.6, 0), (3.6, 1), (3.6, 2.6), (2.6, 3.6), (0, 3.6)], [(1.8, 3.6), (3.7, 7)]]}


def scenery(seed=1, light=0.45):
    """A picture of 1920 x 1080."""
    noise = np.random.default_rng(seed).integers(20, 230, (18, 32, 3), np.uint8)
    return (cv2.resize(noise, (1920, 1080), interpolation=cv2.INTER_CUBIC) * light).astype(np.uint8)


def sign(name, k=1.0):
    """A sign as a small grey picture, drawn with Pillow. ``k``: its size."""
    plate = name in ("LB", "RB", "LT", "RT")
    w, h = (20, 15) if plate else (18, 18)
    im = Image.new("L", (w * BIG, h * BIG), 22)
    d = ImageDraw.Draw(im)
    cx, cy = w * BIG / 2, h * BIG / 2

    def r(a):
        return (cx - a * BIG, cy - a * BIG, cx + a * BIG, cy + a * BIG)
    if plate:
        d.rounded_rectangle((2 * BIG, 2 * BIG, (w - 2) * BIG, (h - 2) * BIG), 3 * BIG, fill=245)
    elif name in "ABXY":
        d.ellipse(r(7.3), fill=245)
        if name == "A":
            for s in (1, -1):
                d.line((cx - 3.3 * BIG, cy - s * 3.3 * BIG, cx + 3.3 * BIG, cy + s * 3.3 * BIG), fill=30, width=int(1.5 * BIG))
        elif name == "B":
            d.ellipse(r(4.6), outline=30, width=int(1.5 * BIG))
        elif name == "X":
            d.rectangle(r(4.5), outline=30, width=int(1.6 * BIG))
        else:
            d.regular_polygon((cx, cy + 0.4 * BIG, 5.4 * BIG), 3, outline=30, width=int(1.5 * BIG))
    elif name == "heart":
        d.ellipse((2 * BIG, 3 * BIG, 9.6 * BIG, 10.6 * BIG), fill=235)
        d.ellipse((8.4 * BIG, 3 * BIG, 16 * BIG, 10.6 * BIG), fill=235)
        d.polygon([(2.6 * BIG, 9 * BIG), (15.4 * BIG, 9 * BIG), (9 * BIG, 16.4 * BIG)], fill=235)
    else:  # lock
        d.arc((5 * BIG, 2 * BIG, 13 * BIG, 13 * BIG), 180, 360, fill=235, width=int(1.8 * BIG))
        d.rectangle((3.5 * BIG, 7.5 * BIG, 14.5 * BIG, 16 * BIG), fill=235)
    im = np.array(im)
    if plate:
        for left, glyph in ((cx - 5.6 * BIG, name[0]), (cx + 0.9 * BIG, "12"[name[1] == "T"])):
            for line in STROKES[glyph]:  # in a box 4 wide and 7 high
                pts = np.array([(left + (x + 0.4) * BIG, cy + (y - 3.5) * BIG) for x, y in line], np.int32)
                cv2.polylines(im, [pts], False, 30, int(1.3 * BIG))
    return cv2.resize(im, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)


def paste(f, name, x, y, k=1.0):
    """x, y: as in a picture 1024 wide."""
    s, x, y = sign(name, 1.875 * k), round(1.875 * x), round(1.875 * y)
    f[y - s.shape[0] // 2:, x - s.shape[1] // 2:][:s.shape[0], :s.shape[1]] = s[..., None]


def seen_through_the_stream(f, seed=2, noise=5):
    """Blurred, noisy and JPEG-compressed."""
    f = cv2.GaussianBlur(f, (3, 3), 0.5) + np.random.default_rng(seed).normal(0, noise, f.shape)
    return cv2.imdecode(cv2.imencode(".jpg", np.clip(f, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 85])[1], 1)


def look(f):
    return signs.look(signs.fit(f))


BUTTONS = ("A", "B", "X", "Y", "LB", "RB", "LT", "RT")


@pytest.mark.parametrize("k", (0.9, 1.0, 1.15))
@pytest.mark.parametrize("name", BUTTONS)
def test_each_button_is_told_from_the_others(name, k):
    for seed in range(2):
        f = scenery(seed)
        paste(f, name, 700 + 3 * seed, 400, k)
        assert set(look(seen_through_the_stream(f)).at) == {name}


def test_the_measured_square_with_its_ring_counts_too():
    f = scenery()
    icon = _icon(1.875)
    f[600:600 + len(icon), 900:900 + len(icon)] = icon[..., None]
    assert set(look(f).at) == {"X"}


def test_scenery_and_blank_shapes_are_no_buttons():
    for seed in range(5):
        f = scenery(seed, light=1.0)
        cv2.circle(f, (900, 500), 13, (255, 255, 255), -1)
        cv2.rectangle(f, (1100, 500), (1128, 519), (255, 255, 255), -1)
        assert not look(f).at


@pytest.mark.parametrize("k", (0.7, 1.0))
def test_heart_and_padlock_beside_a_button(k):
    for name, other in (("heart", "lock"), ("lock", "heart")):
        f = scenery(light=0.15)
        paste(f, "Y", 700, 400)
        paste(f, name, 820, 402, k)
        paste(f, other, 820, 480, k)  # belongs to another line
        f = signs.fit(seen_through_the_stream(f, noise=3))
        spot = signs.look(f).at["Y"]
        assert set(signs.beside(f, spot).at) == {name}


def test_a_button_alone_has_neither():
    f = scenery(light=0.15)
    for x, name in ((700, "Y"), (760, "X"), (640, "A")):
        paste(f, name, x, 400)
    f = signs.fit(f)
    assert not signs.beside(f, signs.look(f).at["Y"]).at


def test_other_picture_sizes():
    f = scenery()
    paste(f, "Y", 700, 400)
    for size in ((1280, 720), (2560, 1440), (3840, 2160)):
        assert set(look(cv2.resize(f, size, interpolation=cv2.INTER_AREA)).at) == {"Y"}

"""The figures of the shooting ranges and the display, drawn by hand from their description and not with the readers' own patterns.
For the tests and for tools/range_world.py; no picture of the game is in it."""

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import range_hud  # noqa: E402
from range_targets import H, W  # noqa: E402

K = 8  # drawn so much larger, then made small


def ground(seed=0, back=(70, 110, 140)) -> np.ndarray:
    """Straw, boards and sand: large soft patches with some grain."""
    r = np.random.default_rng(seed)
    f = np.full((H, W, 3), back, np.float32)
    f += cv2.resize(r.normal(0, 22, (18, 32)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)[..., None]
    return np.clip(f + r.normal(0, 4, (H, W, 1)), 0, 255).astype(np.uint8)


def paste(f, draw, x, y, size, room=5.0):
    a = int(room * size)
    page = cv2.resize(f[y - a:y + a, x - a:x + a], None, fx=K, fy=K, interpolation=cv2.INTER_NEAREST)
    draw(page, np.array([a * K, a * K]), size * K)
    f[y - a:y + a, x - a:x + a] = cv2.resize(page, (2 * a, 2 * a), interpolation=cv2.INTER_AREA)
    return f


def alien(f, x, y, size, eyes=True, skin=(65, 175, 120)):
    """``size``: half the width of the whole head."""
    def draw(p, c, s):
        def pt(dx, dy):
            return tuple(int(v) for v in np.round(c + np.array([dx, dy]) * s))
        cv2.ellipse(p, pt(0, 2.6), (int(1.3 * s), int(1.8 * s)), 0, 0, 360, (225, 225, 220), -1)
        cv2.ellipse(p, pt(0, 2.6), (int(1.15 * s), int(1.65 * s)), 0, 0, 360, (190, 160, 110), -1)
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


def with_sky(seed=0, back=(70, 110, 140)):
    f = ground(seed, back)
    f[60:110] = (235, 225, 215)  # sky: the reader measures colours against the brightest parts
    return f


EDGE = (215, 220, 222)


def pen(p, c, s):
    """Helpers that draw in units of half a head's width, from the middle of the head."""
    def pt(dx, dy):
        return tuple(int(v) for v in np.round(c + np.array([dx, dy]) * s))

    def shape(points, colour, grow=0.0):
        m = np.zeros(p.shape[:2], np.uint8)
        cv2.fillPoly(m, [np.array([pt(*q) for q in points], np.int32)], 255)
        if grow:
            r = max(1, int(grow * s))
            m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        p[m > 0] = colour

    def disc(x, y, a, b, colour):
        cv2.ellipse(p, pt(x, y), (int(a * s), int(b * s)), 0, 0, 360, colour, -1)
    return shape, disc


def zombie(f, x, y, size, skin=(110, 215, 210), edge=EDGE, hat=(45, 75, 70)):
    body = [(-1.4, 1.4), (1.4, 1.4), (2.1, 2.6), (1.6, 4.8), (-1.6, 4.8), (-2.1, 2.6)]

    def draw(p, c, s):
        shape, disc = pen(p, c, s)
        shape(body, edge, 0.28)
        disc(0, -0.2, 1.2, 1.45, edge)
        shape(body, (50, 80, 75))
        disc(0, -0.2, 0.95, 1.2, hat)
        disc(0, 0.1, 0.72, 0.85, skin)
        for side in (-1, 1):
            disc(side * 1.7, 3.2, 0.42, 0.9, skin)
    return paste(f, draw, x, y, size, 8.5)


def robber(f, x, y, size, light=(200, 205, 205), dark=(30, 28, 28), edge=EDGE, hands=False):
    """The striped shirt starts 1.3 heads below the middle of the head. ``hands``: raised beside the chest, as all real ones have them."""
    body = [(-1.45, 1.9), (1.45, 1.9), (1.45, 7.4), (-1.45, 7.4)]

    def draw(p, c, s):
        shape, disc = pen(p, c, s)
        shape(body, edge, 0.25)
        disc(0, 0, 1.15, 1.35, edge)
        for side in (-1, 1) if hands else ():
            arm = [(side * u, v) for u, v in ((1.2, 2.2), (1.9, 0.9), (2.5, 0.9), (3.1, 2.4), (3.2, 3.6), (2.2, 4.7), (1.2, 4.9))]
            shape(arm, edge, 0.2)
            shape(arm, dark)
            disc(side * 2.3, 3.0, 0.6, 0.8, (90, 130, 180))
        shape(body, dark)
        shape([(-1.7, 0.9), (1.7, 0.9), (1.7, 2.2), (-1.7, 2.2)], dark)  # shoulders and arms, without a line across
        disc(0, 0, 0.9, 1.1, dark)
        disc(0, 0, 0.6, 0.25, (90, 130, 180))
        for i in range(5):
            top = 2.25 + i * 1.0
            shape([(-1.45, top + 0.1), (0, top), (1.45, top + 0.1), (1.45, top + 0.6), (0, top + 0.5), (-1.45, top + 0.6)], light)
    return paste(f, draw, x, y, size, 8.5)


def police(f, x, y, size, edge=(165, 175, 180), cloth=(42, 38, 38)):
    body = [(-0.8, 1.1), (0.8, 1.1), (2.0, 1.6), (2.7, 2.9), (3.1, 4.5), (2.1, 5.9), (2.0, 7.2), (-2.0, 7.2), (-2.1, 5.9), (-3.1, 4.5), (-2.7, 2.9), (-2.0, 1.6)]

    def draw(p, c, s):
        shape, disc = pen(p, c, s)
        shape(body, edge, 0.2)
        disc(0, 0, 1.15, 1.2, edge)
        shape(body, cloth)
        disc(0, 0, 0.9, 0.95, cloth)
        disc(0, 0.5, 0.6, 0.5, (95, 120, 165))
        for side in (-1, 1):
            disc(side * 1.1, 6.1, 0.48, 0.48, (100, 135, 185))
    return paste(f, draw, x, y, size, 8.5)


def robot(f, x, y, size, jacket=(110, 75, 50), scarf=(25, 28, 105)):
    coat = [(-1.6, 1.8), (1.6, 1.8), (3.0, 3.2), (3.0, 5.0), (-3.0, 5.0), (-3.0, 3.2)]

    def draw(p, c, s):
        shape, disc = pen(p, c, s)
        shape(coat, EDGE, 0.12)
        shape(coat, jacket)
        disc(0, -0.8, 2.0, 0.4, (40, 60, 85))
        disc(0, 0, 0.9, 1.0, (135, 130, 120))
        disc(0, 1.65, 0.85, 0.75, scarf)
    return paste(f, draw, x, y, size, 8.5)


FONT = ImageFont.load_default(80)


def glyph(d: str, h: int) -> np.ndarray:
    img = Image.new("L", (160, 160))
    ImageDraw.Draw(img).text((40, 30), d, fill=255, font=FONT, stroke_width=4)
    a = np.array(img)
    ys, xs = np.nonzero(a > 127)
    w = max(2, round(h * (0.26 if d == "1" else 0.56)))
    return cv2.resize(a[ys.min():ys.max() + 1, xs.min():xs.max() + 1], (w, h), interpolation=cv2.INTER_AREA)


def blocks(f: np.ndarray, number: int, right: int, top: int) -> None:
    """The bullets, in the blocky digits the reader knows (range_hud). Whether the real ones look like this, no drawing can tell."""
    for i, c in enumerate(reversed(str(number))):
        a = np.full((110, 80), 255, np.uint8)
        for x0, y0, x1, y1 in range_hud._CUTS[c]:
            a[round(10 * y0):round(10 * y1), round(10 * x0):round(10 * x1)] = 0
        x = right - 9 * i
        f[top:top + 11, x - 8:x] = np.maximum(f[top:top + 11, x - 8:x], cv2.resize(a, (8, 11), interpolation=cv2.INTER_AREA)[..., None])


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

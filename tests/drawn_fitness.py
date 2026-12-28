"""Draws the phone's Fitness app for the tests: tilted, blurred, noisy and JPEG-compressed, in front of a made-up scene.

Nobody has compared this with the game: rows, colours, rings and marks are assumptions (see fitness.py).
Run it to measure how often the reading is right, wrong or "unknown":  python tests/drawn_fitness.py 100 0 [font.ttf ...]
(how many, the first seed, fonts to use instead of Pillow's own)
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SW, SH = 600, 1240  # the screen as it is drawn, before it is tilted
EDGE = 26  # the phone's frame round it
NAMES = ("Strength", "Cardio", "Focus")
FILLS = ((235, 80, 90), (60, 200, 235), (170, 110, 245))  # RGB
THEMES = {  # background, card behind a row, empty part of rings and bars, text
    "dark": ((18, 18, 24), (18, 18, 24), (62, 62, 72), (240, 240, 240)),
    "cards": ((20, 20, 28), (40, 40, 50), (84, 84, 96), (240, 240, 240)),
    "light": ((240, 240, 244), (240, 240, 244), (196, 196, 204), (25, 25, 30)),
}


@dataclass
class Row:
    level: tuple[int, int] = (1, 4)
    ring: float = 0.4
    goal: float | None = 0.75
    window: float | None = 0.6  # how full the bar is; None: no bar


@dataclass
class Look:
    rows: tuple[Row, Row, Row] = field(default_factory=lambda: (
        Row(), Row((2, 4), 0.8, 0.6, 0.3), Row((3, 4), 0.2, 0.5, None)))
    size: tuple[int, int] = (1920, 1080)
    height: float = 0.8  # of the picture
    yaw: float = 0.0  # degrees
    pitch: float = 0.0
    roll: float = 0.0
    x: float = 0.6  # middle of the phone
    theme: str = "dark"
    font: str = ""  # a font file; empty: the one that comes with Pillow
    blur: float = 0.6  # in pixels of a 1080p picture
    noise: float = 3.0
    jpeg: int = 80
    seed: int = 0


def _font(path: str, size: int):
    return ImageFont.truetype(path, size) if path else ImageFont.load_default(size)


def screen(look: Look) -> np.ndarray:
    """The app's screen seen from the front, RGB."""
    back, card, empty, text = THEMES[look.theme]
    im = Image.new("RGB", (SW, SH), back)
    d = ImageDraw.Draw(im)
    d.text((40, 24), "9:41", text, _font(look.font, 26))
    d.text((40, 80), "Jason", text, _font(look.font, 52))
    d.text((40, 145), "Healthy", (120, 200, 120), _font(look.font, 32))
    for k, (row, name, fill) in enumerate(zip(look.rows, NAMES, FILLS)):
        top = 215 + k * 235
        d.rounded_rectangle((20, top, SW - 20, top + 215), 24, card)
        cx, cy, r, w = 118, top + 107, 72, 17
        d.ellipse((cx - r, cy - r, cx + r, cy + r), empty)
        if row.ring > 0:
            d.pieslice((cx - r, cy - r, cx + r, cy + r), -90, -90 + 360 * row.ring, fill)
        d.ellipse((cx - r + w, cy - r + w, cx + r - w, cy + r - w), card)
        d.polygon([(cx - 22, cy - 8), (cx, cy + 26), (cx + 22, cy - 8), (cx, cy - 20)], fill)  # some icon
        if row.goal is not None:
            a = 2 * math.pi * row.goal
            s, c = math.sin(a), -math.cos(a)
            d.line((cx + (r - w - 4) * s, cy + (r - w - 4) * c, cx + (r + 5) * s, cy + (r + 5) * c), text, 9)
        d.text((225, top + 18), f"{name} Workout", text, _font(look.font, 34))
        d.text((225, top + 66), f"Level {row.level[0]}/{row.level[1]}", text, _font(look.font, 44))
        if row.window is not None:
            d.text((225, top + 128), "Workout window", text, _font(look.font, 24))
            x0, x1, y = 225, SW - 50, top + 172
            d.rectangle((x0, y, x1, y + 16), empty)
            if row.window > 0:
                d.rectangle((x0, y, x0 + (x1 - x0) * row.window, y + 16), fill)
    d.text((40, 940), "Body & Nutrition", text, _font(look.font, 40))
    d.text((40, 1010), "Ripped", text, _font(look.font, 32))
    d.text((40, 1070), "Calorie Balance", text, _font(look.font, 32))
    return np.asarray(im)


def _scene(w: int, h: int, rng) -> np.ndarray:
    small = rng.integers(20, 210, (9, 16, 3), np.uint8)
    im = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    for _ in range(14):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        colour = tuple(int(c) for c in rng.integers(10, 240, 3))
        if rng.random() < 0.6:
            cv2.rectangle(im, (x, y), (x + int(rng.integers(20, w // 4)), y + int(rng.integers(20, h // 3))), colour, -1)
        else:
            cv2.circle(im, (x, y), int(rng.integers(8, h // 8)), colour, int(rng.choice([-1, 4])))
    return im


def picture(look: Look) -> np.ndarray:
    """A whole game picture (BGR) with the phone in it."""
    rng = np.random.default_rng(look.seed)
    w, h = look.size
    big = 2 if h <= 1080 else 1  # drawn larger, then made small, so that nothing has jagged edges
    im = _scene(w * big, h * big, rng)
    bw, bh = SW + 2 * EDGE, SH + 2 * EDGE
    phone = np.full((bh, bw, 3), (12, 12, 14), np.uint8)
    phone[EDGE:-EDGE, EDGE:-EDGE] = screen(look)[..., ::-1]
    whole, glass = (Image.new("L", (bw, bh)) for _ in range(2))
    ImageDraw.Draw(whole).rounded_rectangle((0, 0, bw - 1, bh - 1), 80, 255)
    ImageDraw.Draw(glass).rounded_rectangle((EDGE, EDGE, bw - EDGE - 1, bh - EDGE - 1), 58, 255)
    phone[np.asarray(glass) < 128] = (12, 12, 14)

    a, b, c = (math.radians(v) for v in (look.pitch, look.yaw, look.roll))
    turn = (np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
            @ np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
            @ np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]]))
    scale, away = look.height * h * big / bh, 2.6 * bh
    corners = np.float32([(0, 0), (bw, 0), (bw, bh), (0, bh)])
    p = np.column_stack([corners - (bw / 2, bh / 2), np.zeros(4)]) @ turn.T
    quad = p[:, :2] * (away / (away + p[:, 2:])) * scale + (look.x * w * big, h * big / 2)
    m = cv2.getPerspectiveTransform(corners, np.float32(quad))
    if scale < 0.9:  # make it small in two steps, or the text would lose pixels
        k = max(scale * 1.3, 0.3)
        phone = cv2.resize(phone, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        whole = whole.resize((phone.shape[1], phone.shape[0]))
        m = m @ np.diag([bw / phone.shape[1], bh / phone.shape[0], 1.0])
    on = cv2.warpPerspective(phone, m, (w * big, h * big), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.asarray(whole), m, (w * big, h * big))[..., None] / 255.0
    im = np.uint8(im * (1 - mask) + on * mask)
    if big > 1:
        im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
    if look.blur:
        im = cv2.GaussianBlur(im, (0, 0), look.blur * h / 1080)
    im = np.clip(im + rng.normal(0, look.noise, im.shape), 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, look.jpeg])[1], cv2.IMREAD_COLOR)


def random_look(seed: int, size: tuple[int, int], fonts=("",)) -> Look:
    rng = np.random.default_rng(seed)

    def row(k: int) -> Row:
        top = int(rng.choice([4, 4, 5]))
        some = lambda: float(rng.choice([0.0, 1.0, rng.uniform(0.03, 0.97)], p=[0.1, 0.1, 0.8]))
        level, ring = (int(rng.integers(0, top + 1)), top), some()
        goal = None if rng.random() < 0.1 else float(rng.uniform(0.05, 0.95))
        return Row(level, ring, goal, None if k == 2 else some())
    return Look(tuple(row(k) for k in range(3)), size, float(rng.uniform(0.6, 0.92)), float(rng.uniform(-32, 32)),
                float(rng.uniform(-25, 25)), float(rng.uniform(-22, 22)), float(rng.uniform(0.3, 0.75)),
                str(rng.choice(list(THEMES))), str(rng.choice(list(fonts))), float(rng.uniform(0.3, 1.3)),
                float(rng.uniform(0, 7)), int(rng.integers(55, 96)), seed)


NEAR = 0.05  # a ring, mark or bar read this close to what was drawn counts as right


def judge(look: Look, seen, counts: dict) -> list[str]:
    """Counts right / wrong / unknown for each kind of value; returns what was wrong."""
    wrong = []
    for name, want in zip(NAMES, look.rows):
        got = getattr(seen, name.lower())
        for what, a, b in (("level", want.level, got.level), ("ring", want.ring, got.ring), ("goal", want.goal, got.goal),
                           ("window", want.window, got.window)):
            if b is None:
                how = "right" if a is None else "unknown"
            elif a is None:
                how = "wrong"
            elif what == "level":
                how = "right" if a == b else "wrong"
            else:
                how = "right" if abs(a - b) <= NEAR else "wrong"
            tally = counts.setdefault(what, {"right": 0, "unknown": 0, "wrong": 0})
            tally[how] += 1
            if how == "wrong":
                wrong.append(f"seed {look.seed} {look.theme} {name} {what}: drawn {a}, read {b}")
    return wrong


def measure(n: int, size: tuple[int, int], fonts=("",), start: int = 0) -> tuple[dict, list[str], list[float]]:
    from fitness import read
    counts, wrong, ms = {}, [], []
    for seed in range(start, start + n):
        look = random_look(seed, size, fonts)
        im = picture(look)
        t = time.perf_counter()
        seen = read(im)
        ms.append((time.perf_counter() - t) * 1000)
        wrong += judge(look, seen, counts)
    return counts, wrong, ms


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    number, first = (int(v) for v in (sys.argv[1:3] + ["100", "0"][len(sys.argv[1:3]):]))
    for picture_size in ((1280, 720), (1920, 1080)):
        result, mistakes, took = measure(number, picture_size, sys.argv[3:] or ("",), first)
        print(picture_size, f"{number} screens, median {np.median(took):.0f} ms, slowest {max(took):.0f} ms")
        for value, tally in result.items():
            print(f"  {value:7}", tally)
        print("\n".join("    " + m for m in mistakes[:25]), flush=True)

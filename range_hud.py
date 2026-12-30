"""Shooting range: the game's own counting, read from the picture: points, multiplier with its bar, bullseyes, clock and bullets.
Digits are drawn here (no font file, no game picture), and what does not make sense is not read at all.

The points tell within one shot whether it was a hit, how many it brought, and whether the row was lost.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1024, 576  # all places below are for this size
SHIFTS = (0, -31)  # with a line of button signs below, everything stands higher
RIGHT = 1004
GLYPH = (12, 20)
WHITE = (205, 180, 155)  # how bright the letters are at least; the first level that can be read counts
BRIGHT = (230, 240)  # and for the bullets, which stand in front of the sky
SURE, APART = 0.55, 0.03  # how alike a digit has to be, and how much more than the next one


@dataclass(frozen=True)
class Hud:
    points: int
    clock: float  # s
    factor: int | None = None
    bar: float | None = None  # how full the bar under the multiplier is, 0 to 1
    bullseyes: int | None = None
    bullets: int | None = None


def _norm(a: np.ndarray) -> np.ndarray:
    a = cv2.resize(a, GLYPH, interpolation=cv2.INTER_AREA).astype(np.float32)
    a = cv2.GaussianBlur(a, (0, 0), 0.8)
    a -= a.mean()
    return (a / max(float(np.sqrt((a * a).sum())), 1e-6)).ravel()


@lru_cache(maxsize=1)
def _digits() -> tuple[np.ndarray, list[str]]:
    """The game's digits are narrow; ordinary ones pressed together come close enough. In several weights."""
    font, out, names = ImageFont.load_default(90), [], []
    for d in "0123456789":
        for bold in (2, 5, 8):
            img = Image.new("L", (160, 160))
            ImageDraw.Draw(img).text((40, 30), d, fill=255, font=font, stroke_width=bold)
            a = np.array(img)
            ys, xs = np.nonzero(a > 127)
            out.append(_norm(a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]))
            names.append(d)
        for weight in (400, 600, 800):
            page = np.zeros((160, 160), np.uint8)
            cv2.putText(page, d, (40, 120), 255, cv2.FontFace("sans"), 90, weight)
            x, y, w, h = cv2.boundingRect(page)
            out.append(_norm(page[y:y + h, x:x + w]))
            names.append(d)
    return np.array(out), names


# The bullets are written in another, blocky kind of digits: a full block, 8 wide and 11 high, with these parts cut out.
_CUTS = {
    "0": [(3.5, 2.5, 4.8, 8.7)],
    "1": [(0, 2.8, 2.2, 9), (5.7, 0, 8, 8.8)],
    "2": [(0, 3, 4.8, 4.5), (3.5, 7, 8, 8.5)],
    "3": [(0, 3, 4.6, 4.5), (0, 7, 4.6, 8.5)],
    "4": [(3.4, 0, 4.7, 4.2), (0, 7.2, 4.7, 11)],
    "5": [(3.4, 3, 8, 4.5), (0, 7, 4.8, 8.5)],
    "6": [(3.4, 3, 8, 4.5), (3.5, 7, 4.8, 8.7)],
    "7": [(0, 2.8, 4.3, 5), (0, 5, 3.4, 7), (0, 7, 2.4, 9), (0, 9, 1.3, 11), (7.3, 4, 8, 11), (6.3, 6, 8, 11), (5.2, 8, 8, 11)],
    "8": [(3.5, 2.5, 4.8, 4.2), (3.5, 7, 4.8, 8.7)],
    "9": [(3.5, 2.5, 4.8, 4.2), (0, 7, 4.8, 8.5)],
}


@lru_cache(maxsize=1)
def _blocks() -> tuple[np.ndarray, list[str]]:
    out = []
    for cuts in _CUTS.values():
        a = np.full((110, 80), 255, np.uint8)
        for x0, y0, x1, y1 in cuts:
            a[round(10 * y0):round(10 * y1), round(10 * x0):round(10 * x1)] = 0
        out.append(_norm(a))
    return np.array(out), list(_CUTS)


def _digit(a: np.ndarray, blocks: bool = False) -> str:
    h, w = a.shape
    if w < 0.36 * h:
        return "1"
    drawn, names = _blocks() if blocks else _digits()
    like = drawn @ _norm(a)
    best: dict[str, float] = {}
    for n, v in zip(names, like):
        best[n] = max(v, best.get(n, -1.0))
    a_, b_ = sorted(best, key=best.get, reverse=True)[:2]
    return a_ if best[a_] >= SURE and best[a_] - best[b_] >= APART else "?"


def _line(g: np.ndarray, high: tuple[int, int], level: int, blocks: bool = False) -> list[tuple[int, int, str]]:
    """The digits in a strip of the picture, from the left: from, to, which."""
    n, _, stats, _ = cv2.connectedComponentsWithStats((g > level).astype(np.uint8), connectivity=8)
    out = []
    for x, y, w, h, area in stats[1:]:
        if high[0] <= h <= high[1] and 0.1 * h < w < 0.8 * h and area > 0.2 * w * h:
            part = np.where(g[y:y + h, x:x + w] > level - 60, g[y:y + h, x:x + w], 0)
            out.append((int(x), int(x + w), _digit(part, blocks)))
    return sorted(out)


def _number(g: np.ndarray, high: tuple[int, int], most: int, end: int | None = None, blocks: bool = False) -> str | None:
    """A number that ends at ``end``; the digits have to stand close together."""
    for level in (*WHITE, *BRIGHT) if blocks else WHITE:
        got: list[tuple[int, int, str]] = []
        for d in reversed(_line(g, high, level, blocks)):
            if got and got[0][0] - d[1] > 0.45 * high[1]:
                break
            if not got and end is not None and abs(d[1] - end) > 6:
                continue
            got.insert(0, d)
        text = "".join(d[2] for d in got)
        if text and len(text) <= most and "?" not in text:
            return text
    return None


def _clock(g: np.ndarray) -> float | None:
    for level in WHITE:
        d = _line(g, (12, 18), level)[-7:]
        text = "".join(c for *_, c in d)
        if len(text) == 7 and "?" not in text[:5] and d[-1][1] - d[0][0] < 85 and text[0] == "0" and int(text[2:4]) < 60:  # no round takes 10 minutes
            return int(text[:2]) * 60 + int(text[2:4]) + int(text[4]) / 10
    return None


def _bar(f: np.ndarray, y: int) -> float | None:
    """The pink part of the bar."""
    b, g, r = (f[y + 464:y + 468, 893:1003, i].astype(np.int32).mean(0) for i in range(3))
    pink = (r - g > 45) & (b - g > 15) & (r > 150)
    n = int(pink.sum())
    return n / 110 if n == 0 or pink[:n].mean() > 0.9 else None


def read(frame: np.ndarray) -> Hud | None:
    """None: no display of a range, or it cannot be read."""
    f = frame if frame.shape[:2] == (H, W) else cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA if frame.shape[1] > W else cv2.INTER_LINEAR)
    g = f.min(2)
    for s in SHIFTS:
        clock = _clock(g[508 + s:532 + s, 915:RIGHT])
        if clock is None:
            continue
        points = _number(g[474 + s:507 + s, 915:RIGHT], (18, 25), 5, end=RIGHT - 915 - 4)
        if points is None or int(points) % 25:
            continue
        eyes = _number(g[412 + s:436 + s, 978:1000], (8, 14), 2)
        times = _number(g[443 + s:461 + s, 992:RIGHT], (9, 15), 1)
        shots = _number(g[8:32, 955:988], (7, 13), 2, end=28, blocks=True)  # a number without its last digit is none
        return Hud(int(points), clock, int(times) if times and 1 <= int(times) <= 5 else None, _bar(f, s),
                   int(eyes) if eyes else None, int(shots) if shots else None)
    return None


@dataclass(frozen=True)
class Change:
    """What the display says happened since the last look."""

    won: int  # points
    hits: int | None  # how many hits that were; None: several ways would fit
    lost_row: bool


def change(a: Hud, b: Hud) -> Change:
    won = b.points - a.points
    steps = None
    if a.factor and b.factor and a.bar is not None and b.bar is not None:
        steps = (b.factor * 5 + round(b.bar * 5)) - (a.factor * 5 + round(a.bar * 5))
    lost = steps is not None and steps < 0 and a.clock > b.clock
    hits = None if lost or steps is None else steps
    if won > 0 and not hits and a.factor == 5 == b.factor:  # the bar is full already
        hits = None
    return Change(won, hits if not won or hits else None, lost)


def plausible(old: Hud | None, new: Hud | None) -> bool:
    """Points never fall and the clock never goes back, except when a new round begins."""
    return new is not None and (old is None or (new.points >= old.points and new.clock <= old.clock + 0.05) or (new.points == 0 and math.isclose(new.factor or 1, 1)))

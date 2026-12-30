"""Shooting range, third part: find the targets in the picture, from noon to night and in slow motion. Groundwork: the app does
not use it yet.

Fixed colour limits break in the evening and in slow motion, where every colour is another one. So this looks for the pattern
instead: a figure with a light ring on its chest and a light spot on its head, whatever the brightness and the tint. Each
candidate is then checked again from close up: the pattern has to fit, the board has to be even, and it has to stand out from
what is round it. Only what passes everything counts as a target. What looks a little like one is reported as "cannot tell",
and ``shooting_range.py`` never fires at or near those; the same goes for people.

How the game's targets look exactly is not known here: ``figure`` draws them from a description, and has to be corrected with
real pictures before anybody relies on it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from shooting_range import Seen
from traffic import FOCAL

W = 1024  # the picture is looked at this wide
COARSE = 2  # the first look is so many times smaller
SIZES = (12, 15, 19, 24, 30, 38)  # half the width of a target in pixels
HEAD_UP, HEAD_R = 1.6, 0.45  # where the head is and how big, as parts of half the width
MAYBE, SURE = 0.68, 0.80  # how well the pattern fits: worth a closer look; a target
FIRST, MOST = 0.55, 24  # the same for the first look, and so many are looked at closely
EVEN = 0.45  # how much the board's own brightness may vary, as a part of the step between board and ring
SOFT = 0.09  # blur, as a part of half the width
STEP = 9.0  # grey levels between board and ring at least: below that it is noise
PEOPLE_M = 1.15  # people are taken for so much wider than their box


@dataclass(frozen=True)
class Found:
    """In pixels of a picture ``W`` wide: the middle of the chest, and half the width."""

    x: float
    y: float
    size: float
    fit: float
    sure: bool


@lru_cache(maxsize=512)
def figure(size: float, narrow: float = 1.0) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """-> the pattern (board dark, ring and head spot light), what of it belongs to the figure, and where the chest is.
    ``narrow``: seen a little from the side."""
    k = 8
    w, up, down = round(1.12 * narrow * size), round((HEAD_UP + HEAD_R + 0.12) * size), round(1.75 * size)
    grey, mask = (np.zeros(((up + down + 1) * k, (2 * w + 1) * k), np.uint8) for _ in range(2))
    c = (round((w + 0.5) * k), round((up + 0.5) * k))
    s = size * k

    def ellipse(img, dy, rx, ry, colour, thick=-1):
        cv2.ellipse(img, (c[0], round(c[1] + dy * s)), (round(rx * narrow * s), round(ry * s)), 0, 0, 360, colour, thick)
    for img, colour in ((mask, 255), (grey, 60)):
        cv2.rectangle(img, (round(c[0] - narrow * s), round(c[1] - 0.45 * s)), (round(c[0] + narrow * s), round(c[1] + 1.6 * s)), colour, -1)
        ellipse(img, -0.45, 1.0, 0.6, colour)  # shoulders
        ellipse(img, -HEAD_UP, HEAD_R, HEAD_R, colour)
    ellipse(grey, 0.0, 0.55, 0.55, 230, max(1, round(0.2 * s)))
    ellipse(grey, 0.0, 0.16, 0.16, 230)
    ellipse(grey, -HEAD_UP, 0.22, 0.22, 230)
    n = (2 * w + 1, up + down + 1)
    return cv2.resize(grey, n, interpolation=cv2.INTER_AREA), cv2.resize(mask, n, interpolation=cv2.INTER_AREA), (w, up)


def _chest(size: float) -> tuple[np.ndarray, tuple[int, int]]:
    """Only the part round the ring that lies wholly on the board: it needs no mask, which makes the first look quick."""
    grey, _, (cx, cy) = figure(size)
    a, up, down = round(0.86 * size), round(0.72 * size), round(1.2 * size)
    return grey[cy - up:cy + down + 1, cx - a:cx + a + 1], (a, up)


_COARSE = [(s, *_chest(s / COARSE)) for s in SIZES]


def _fit(part: np.ndarray, grey: np.ndarray, mask: np.ndarray) -> np.ndarray:
    m = (mask > 127).astype(np.float32)
    out = cv2.matchTemplate(part.astype(np.float32), grey.astype(np.float32), cv2.TM_CCOEFF_NORMED, mask=m)
    return np.where(np.isfinite(out) & (np.abs(out) <= 1.001), out, -1.0)


def find(frame: np.ndarray) -> list[Found]:
    """All figures in the picture, the surest first."""
    k = W / frame.shape[1]
    f = frame if frame.shape[1] == W else cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    g = f if f.ndim == 2 else f.min(2)  # the darkest channel: white has much in all three, in every light, a coloured board does not
    small = cv2.resize(g, (g.shape[1] // COARSE, g.shape[0] // COARSE), interpolation=cv2.INTER_AREA)
    maybe = []
    for size, chest, (cx, cy) in _COARSE:
        fit = cv2.matchTemplate(small, chest, cv2.TM_CCOEFF_NORMED)
        ys, xs = np.nonzero((fit > FIRST) & (fit >= cv2.dilate(fit, np.ones((9, 9), np.uint8))))
        maybe += [(float(fit[y, x]), (x + cx) * COARSE, (y + cy) * COARSE, size) for y, x in zip(ys, xs)]
    out: list[Found] = []
    for _, x, y, size in sorted(maybe, reverse=True)[:MOST]:
        if any(math.hypot(o.x - x, o.y - y) < 0.9 * o.size for o in out):
            continue
        best = _closer(g, x, y, size)
        if best is not None and not any(math.hypot(o.x - best.x, o.y - best.y) < 0.9 * max(o.size, best.size) for o in out):
            out.append(best)
    return sorted(out, key=lambda o: -o.fit)


def _closer(g: np.ndarray, x: float, y: float, size: float) -> Found | None:
    best = None
    tries = [(k, 0.93) for k in (1.0, 0.93, 0.86, 1.08, 1.16)]
    while tries:
        k, narrow = tries.pop(0)
        s = round(k * size, 2)
        grey, mask, (cx, cy) = figure(s, narrow)
        h, w = grey.shape
        x0, y0 = round(x) - cx - 4, round(y) - cy - 4
        part = g[max(0, y0):y0 + h + 8, max(0, x0):x0 + w + 8]
        if y0 < 0 or x0 < 0 or part.shape[0] < h + 8 or part.shape[1] < w + 8:
            continue  # half outside the picture: nobody aims there
        soft = (0, 0), SOFT * s  # both a little blurred: a leaning board still fits
        fit = _fit(cv2.GaussianBlur(part, *soft), cv2.GaussianBlur(grey, *soft), mask)
        _, top, _, (mx, my) = cv2.minMaxLoc(fit)
        if best is None or top > best[0]:
            best = float(top), x0 + mx + cx, y0 + my + cy, s, part[my:my + h, mx:mx + w], grey, mask, (cx, cy), narrow
        if len(tries) == 2 and best[0] < MAYBE - 0.15:
            return None  # far from it: no need to look closer
        if not tries and narrow == 0.93:
            tries = [(best[3] / size, 1.0), (best[3] / size, 0.86)]
    if best is None or best[0] < MAYBE:
        return None
    fit, bx, by, s, seen, grey, mask, at, narrow = best
    return Found(bx, by, s, fit, fit >= SURE and _complete(seen, grey, mask, at, s, narrow))


def _complete(seen: np.ndarray, grey: np.ndarray, mask: np.ndarray, at: tuple[int, int], size: float, narrow: float) -> bool:
    """Is every part there? A pattern that fits on the whole may still be a round sign, or a shirt with a print."""
    inside = cv2.erode(mask, np.ones((3, 3), np.uint8)) > 200
    y, x = np.indices(grey.shape)
    x, y = (x - at[0]) / (size * narrow), (y - at[1]) / size
    r, head = np.hypot(x, y), np.hypot(x, y + HEAD_UP)
    dark, light = inside & (grey < 80), grey > 190

    def middle(where) -> float | None:
        return float(np.median(seen[where])) if np.count_nonzero(where) >= 3 else None
    board = middle(dark & (r > 0.75) & (y > -0.8))
    eighth = np.floor((np.arctan2(y, x) + math.pi) / (math.pi / 4)).astype(int) % 8
    ring = [v for i in range(8) if (v := middle(light & (abs(r - 0.55) < 0.13) & (eighth == i))) is not None]
    spots = [middle(r < 0.14), middle(head < 0.18)]
    darks = [middle((abs(r - 0.32) < 0.08)), middle(inside & (head > 0.30) & (head < 0.42))]
    if board is None or len(ring) < 6:
        return False
    step = float(np.percentile(ring, 80)) - board  # some of it may be covered
    part = seen[dark & (r > 0.75) & (y > -0.8)]
    spread = float(np.percentile(part, 84) - np.percentile(part, 16)) / 2
    return (step >= STEP and spread < EVEN * step and min(ring) > board + 0.6 * step
            and all(v is None or v > board + 0.45 * step for v in spots) and all(v is None or v < board + 0.6 * step for v in darks))


def look(frame: np.ndarray, people: list[tuple[float, float, float, float]] = (), focal: float = FOCAL) -> list[Seen]:
    """For ``Shooter.update``. ``people``: boxes of people as parts of the picture (traffic.Detector); a board that was taken
    for one is not counted twice. ``focal``: of the camera, in picture widths; another one while aiming."""
    h = W * frame.shape[0] / frame.shape[1]

    def degrees(x: float, y: float) -> tuple[float, float]:
        return math.degrees(math.atan((x - W / 2) / (focal * W))), math.degrees(math.atan((h / 2 - y) / (focal * W)))
    out, found = [], find(frame)
    sure = [f for f in found if f.sure]
    for f in found:
        x, y = degrees(f.x, f.y)
        size = math.degrees(math.atan(f.size / (focal * W)))
        out.append(Seen(x, y, size, True if f.sure else None, HEAD_UP * size))
    for x0, y0, x1, y1 in people:
        x0, y0, x1, y1 = x0 * W, y0 * h, x1 * W, y1 * h
        wide, cx = (x1 - x0) / 2, (x0 + x1) / 2
        same = [f for f in sure if abs(f.x - cx) < 0.35 * f.size and 0.6 < wide / f.size < 1.5 and y0 < f.y < y1]
        if same:
            continue
        x, y = degrees(cx, (y0 + y1) / 2)
        size = PEOPLE_M * math.degrees(math.atan(max(wide, (y1 - y0) / 2) / (focal * W)))
        out.append(Seen(x, y, size, False))
    return out

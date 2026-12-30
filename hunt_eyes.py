"""Hunting: the red spots that focus shows on an animal. Not used by the app yet, and tried only with drawn pictures.

How the spots really look is not known here: no picture was there. So this does not rely on one colour or shape alone. What tells
a spot from red plants, signs and blood is that it was **not there before focus began**: those are red with and without focus.
So the reader wants one picture from just before, finds the same place in it again, and compares. Besides, a spot is roundish,
even, and stays for several pictures. Whatever does not fit is "cannot tell", and then nobody shoots.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

W, H = 1024, 576
RED = 1.42  # so many times more red than green and blue
MORE = 1.25  # and so much redder than what is round it
ROUND, AREA = 1.3, 121  # in warm light everything is reddish: so much redder than the average of so many pixels
LEAST = 26  # darker than this has no colour
SIZES = (3, 45)  # pixels: half its width
SEARCH = 70  # pixels: how far the view may have moved since the picture before focus
FOUND = 0.55  # how alike the surroundings have to be to say it is the same place
STAYS = 3  # pictures
MANY = 4  # more new red things than this are no spots but something else that changed
HUD = ((0, 420, 245, 576), (820, 405, 1024, 576), (0, 0, 245, 60), (820, 0, 1024, 90))


@dataclass(frozen=True)
class Red:
    x: float
    y: float
    size: float  # half its width, in pixels
    sure: bool
    why: str = ""  # what speaks against it


def _small(frame: np.ndarray) -> np.ndarray:
    if frame.shape[:2] == (H, W):
        return frame
    return cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA if frame.shape[1] > W else cv2.INTER_LINEAR)


def redness(f: np.ndarray) -> np.ndarray:
    """How many times more red than green or blue. It stays about the same when the light gets weaker."""
    a = cv2.GaussianBlur(f, (3, 3), 0).astype(np.float32)
    return np.where(a[..., 2] >= LEAST, (a[..., 2] + 4) / (np.maximum(a[..., 0], a[..., 1]) + 4), 0.0)


class Spots:
    """``before(frame)`` with a picture from before focus, then ``look(frame)`` with every picture in focus."""

    def __init__(self) -> None:
        self._before: tuple[np.ndarray, np.ndarray] | None = None
        self._last: list[tuple[float, float, float, int]] = []  # x, y, size, in how many pictures

    def before(self, frame: np.ndarray) -> None:
        f = _small(frame)
        self._before, self._last = (cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), redness(f)), []

    def _was_red(self, g: np.ndarray, x: float, y: float, size: float) -> float | None:
        """How red this place was before focus; None: the place cannot be found again."""
        old, red = self._before
        r = round(3.5 * size) + 10
        x0, y0, x1, y1 = max(0, round(x) - r), max(0, round(y) - r), min(W, round(x) + r + 1), min(H, round(y) + r + 1)
        part = g[y0:y1, x0:x1].astype(np.float32)
        mask = np.ones(part.shape, np.float32)
        cv2.circle(mask, (round(x) - x0, round(y) - y0), round(1.5 * size) + 2, 0, -1)  # the spot itself is what is new
        a0, b0 = max(0, x0 - SEARCH), max(0, y0 - SEARCH)
        there = old[b0:min(H, y1 + SEARCH), a0:min(W, x1 + SEARCH)].astype(np.float32)
        fit = cv2.matchTemplate(there, part, cv2.TM_CCOEFF_NORMED, mask=mask)
        fit = np.where(np.isfinite(fit) & (np.abs(fit) <= 1.001), fit, -1.0)
        _, top, _, (mx, my) = cv2.minMaxLoc(fit)
        if top < FOUND:
            return None
        cx, cy, q = round(a0 + mx + x - x0), round(b0 + my + y - y0), max(1, round(0.7 * size))
        return float(np.percentile(red[max(0, cy - q):cy + q + 1, max(0, cx - q):cx + q + 1], 80))

    def look(self, frame: np.ndarray) -> list[Red]:
        """The red spots, the sure ones first. An empty list: nothing red. Without a sure one: do not shoot."""
        f = _small(frame)
        red, g = redness(f), cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        marks = cv2.morphologyEx((red >= np.maximum(RED, ROUND * cv2.blur(red, (AREA, AREA)))).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, label, stats, middle = cv2.connectedComponentsWithStats(marks, connectivity=8)
        found: list[tuple[float, float, float, str]] = []
        for i in range(1, n):
            x, y, w, h, area = (int(v) for v in stats[i])
            size, (cx, cy) = max(w, h) / 2, middle[i]
            if not SIZES[0] <= size <= SIZES[1] or any(a <= cx < c and b <= cy < d for a, b, c, d in HUD):
                continue
            found.append((float(cx), float(cy), size, self._against(red, g, label == i, x, y, w, h, area, cx, cy, size)))
        if sum(not why for *_, why in found) > MANY:
            found = [(*o[:3], o[3] or "too many at once") for o in found]
        out, now = [], []
        for x, y, size, why in found:
            times = 0
            if not why:
                near = min(self._last, key=lambda o: math.hypot(o[0] - x, o[1] - y), default=None)
                times = 1 + (near[3] if near and math.hypot(near[0] - x, near[1] - y) < 25 + size and 0.5 < near[2] / size < 2 else 0)
                now.append((x, y, size, times))
                why = "" if times >= STAYS else "just appeared"
            out.append(Red(x, y, size, not why, why))
        self._last = now
        return sorted(out, key=lambda o: (not o.sure, -o.size))

    def _against(self, red, g, own, x, y, w, h, area, cx, cy, size) -> str:
        if not 0.55 < w / h < 1.8 or area < 0.6 * w * h:
            return "not round"
        q = round(0.8 * size) + 3
        cut = slice(max(0, y - q), y + h + q), slice(max(0, x - q), x + w + q)
        ring = cv2.dilate(own[cut].astype(np.uint8), np.ones((5, 5), np.uint8)) == 0
        inside = float(np.median(red[own]))
        if ring.sum() < 12 or inside < MORE * float(np.median(red[cut][ring])):
            return "all of it is red"
        if g[own].max() > 2.2 * float(np.median(g[own])) + 25:
            return "something white in it"  # writing on a sign
        if self._before is None:
            return "no picture from before focus"
        was = self._was_red(g, cx, cy, size)
        if was is None:
            return "the place before focus was not found"
        return "it was red before" if was > 1 + 0.45 * (inside - 1) else ""

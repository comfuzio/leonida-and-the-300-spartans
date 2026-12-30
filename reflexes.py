"""Three things that cannot wait for the planner (issue 82, numbers 6, 2 and 7): thrown off the bike, the "get up" prompt,
and "Wasted" or "Busted".

One rule for all of them: it has to be seen in several pictures over at least 0.1 s, then comes one short move, and then the
planner is asked. What is not sure counts as not seen. How these look in GTA VI is only known from descriptions, so
"get up" and "Wasted" are off until real pictures have shown that they are recognised. Square is never pressed here: on
foot it is a punch.
"""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np

import signs
from couple import _line as words_beside
from menutext import fits
from savegame import over
from traffic import Box

SURE_S, SURE_N = 0.1, 3  # seen for so long, and in so many pictures
AGAIN_S = 5.0  # not seen for so long: the next time is a new one
GAP_S = 0.6  # pictures further apart do not belong together

GET_UP, WORD = ("GET UP", "STAND UP"), 0.85
BUTTONS = ("A", "B", "Y")

RODE_S = 1.0  # so long somebody has to have ridden before
LOST_S = 1.2  # and so short a time ago
LIES = 1.2  # a lying person is so much wider than high, in pixels
BIKES = ("motorcycle", "bicycle")


class Sure:
    """Turns "seen in this picture" into "that is certain", once each time."""

    def __init__(self, again_s: float = AGAIN_S) -> None:
        self.again_s = again_s
        self._seen: deque[float] = deque(maxlen=20)
        self._last, self._told = float("-inf"), False

    def add(self, seen: bool, now: float) -> bool:
        if now - self._last > self.again_s:
            self._told = False
        if not seen:
            self._seen.clear()  # every picture in between has to show it
            return False
        if self._seen and now - self._seen[-1] > GAP_S:
            self._seen.clear()
        self._seen.append(now)
        self._last = now
        if self._told or len(self._seen) < SURE_N or now - self._seen[0] < SURE_S:
            return False
        self._told = True
        return True


class Thrown:
    """Was the rider thrown off? Fed with what the car recognition sees (traffic.py)."""

    def __init__(self) -> None:
        self._sure = Sure()
        self.reset()

    def reset(self) -> None:
        self._since: float | None = None
        self._rode: tuple[float, Box] | None = None  # when it was last seen riding, and where

    def see(self, boxes: list[Box], now: float, aspect: float = 16 / 9) -> bool:
        rider = next((p for p in boxes if p.kind == "person" and any(_rides(p, b) for b in boxes if b.kind in BIKES)), None)
        if rider is not None:
            if self._rode is None or now - self._rode[0] > GAP_S:
                self._since = now
            self._rode = now, rider
            return self._sure.add(False, now)
        if self._rode is None or now - self._rode[0] > LOST_S or self._rode[0] - self._since < RODE_S:
            return self._sure.add(False, now)
        was = self._rode[1]
        here = [p for p in boxes if p.kind == "person" and abs(p.cx - was.cx) < 0.3 and p.y1 > was.y0]
        upright = any(abs(p.cx - was.cx) < 0.08 and abs(p.y0 - was.y0) < 0.12 and not _lies(p, aspect) for p in here)
        return self._sure.add(not upright and any(_lies(p, aspect) for p in here), now)


def _lies(p: Box, aspect: float) -> bool:
    return (p.x1 - p.x0) * aspect > LIES * (p.y1 - p.y0)


def _rides(p: Box, bike: Box) -> bool:
    """The own bike is low in the middle, and its rider sits on it."""
    return (0.3 < bike.cx < 0.7 and bike.y1 > 0.6 and abs(p.cx - bike.cx) < 0.06 and p.y0 < bike.y0 + 0.02
            and bike.y0 < p.y1 < bike.y1 + 0.05)


def get_up_button(frame: np.ndarray) -> str:
    """The button of a "get up" prompt, or "". The words beside the sign have to say so; Square never counts."""
    f = signs.fit(frame)
    found = {name for name, x, y, _ in signs.look(f).buttons()
             if any(fits(text, w) >= WORD for side in ("left", "right") for text, _ in words_beside(f, x, y, side) for w in GET_UP)}
    return found.pop() if len(found) == 1 and found <= set(BUTTONS) else ""


class GetUp:
    EVERY_S = 0.06

    def __init__(self) -> None:
        self._sure, self._t, self._button = {b: Sure() for b in BUTTONS}, float("-inf"), ""

    def see(self, frame: np.ndarray, now: float) -> str:
        """-> the button to press once, or ""."""
        if now - self._t < self.EVERY_S:
            return ""
        self._t, seen = now, get_up_button(frame)
        sure = [b for b, s in self._sure.items() if s.add(b == seen, now)]  # all of them are told, also what was not seen
        return sure[0] if sure else ""


class Over:
    """"Wasted" or "Busted" in the middle of the picture."""

    EVERY_S, SOON_S = 0.4, 0.06  # reading takes a while; when it was there once, it is read again at once

    def __init__(self) -> None:
        self._sure, self._t, self._there = Sure(), float("-inf"), False

    def see(self, frame: np.ndarray, now: float) -> bool:
        if now - self._t < (self.SOON_S if self._there else self.EVERY_S):
            return False
        self._t, self._there = now, over(frame if frame.shape[1] <= 1280 else cv2.resize(
            frame, (1280, round(1280 * frame.shape[0] / frame.shape[1])), interpolation=cv2.INTER_AREA))
        return self._sure.add(self._there, now)
